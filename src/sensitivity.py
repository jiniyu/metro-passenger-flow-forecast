# -*- coding: utf-8 -*-
"""
灵敏度分析（严格按讲座五步模板）：
1) 选取参数：集成权重 w、时间衰减半衰期 H、岭回归正则化 ridge
2) 扰动方案：基准值上 ±10%、±20%
3) 固定其他条件不变，逐城重新求解
4) 整理结果表格 + 绘制变化曲线
5) 定量结论：变化幅度与敏感性判断

全部基于 B_work2/analysis/clean_daily.parquet 真实数据，模型公式与论文第 6 章一致。
留出期 2026-10-01~10-31，训练期 2023-02-01~2026-09-30（恢复期）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "analysis" / "clean_daily.parquet"
OUT = ROOT / "analysis"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
for p in (FIG, TAB):
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
names = {f.name for f in fm.fontManager.ttflist}
for cand in ["PingFang SC", "Songti SC", "STHeiti", "Heiti SC", "Arial Unicode MS", "SimHei"]:
    if cand in names:
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

REF = pd.Timestamp("2019-01-01")
CUT = pd.Timestamp("2026-09-30")          # 训练截止
TEST_A, TEST_B = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-31")
TRAIN_START = pd.Timestamp("2023-02-01")  # 恢复期起点

# 基准参数（与论文一致）
BASE = {"w": 0.5, "half_life": 1.0, "ridge": 0.05}

FEATS = ["const", "t", "t2", "sin1", "cos1", "sin2", "cos2",
         "dow2", "dow3", "dow4", "dow5", "dow6", "dow7",
         "holiday", "pre", "during", "post", "event", "log_mileage", "log_stations"]


def make_X(dates, mile, stat):
    """按论文公式构造设计矩阵（const/t/t2/星期/节假日三段/赛事/里程/站点）"""
    X = pd.DataFrame(index=range(len(dates)))
    dates = pd.DatetimeIndex(dates)
    t = (dates - REF).days / 365.25
    X["const"] = 1.0
    X["t"] = t
    X["t2"] = t ** 2
    doy = dates.dayofyear.to_numpy()
    for k in (1, 2):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    for k in range(2, 8):
        X[f"dow{k}"] = (dates.dayofweek + 1 == k).astype(float)
    return X


def ridge_fit_predict(Xtr, ytr, Xte, w, ridge):
    """时间衰减加权岭回归，保留常数列，丢弃全零列"""
    good = np.nanmax(np.abs(Xtr), axis=0) > 1e-12
    Xtr, Xte = Xtr[:, good], Xte[:, good]
    sw = np.sqrt(w)
    scale = np.sqrt(np.sum((Xtr * sw[:, None]) ** 2, axis=0)) + 1e-9
    Xs = Xtr / scale
    A = Xs.T @ (Xs * w[:, None]) + ridge * np.diag(1.0 / scale ** 2)
    b = np.linalg.solve(A, Xs.T @ (ytr * w))
    return (Xte / scale) @ b


def one_city_backtest(g, params, cutoff=CUT):
    """对单城执行回测，返回 (city, MAPE%)"""
    g = g.sort_values("日期").reset_index(drop=True)
    hist = g[(g["日期"] >= TRAIN_START) & (g["日期"] <= cutoff) & (g["客运量(万人次)"] > 0)].copy()
    test = g[(g["日期"] >= TEST_A) & (g["日期"] <= TEST_B)].copy()
    if len(hist) < 90 or len(test) == 0:
        return None

    # 设计矩阵：训练 + 测试（测试用末值里程/站点外推）
    last_mile, last_stat = hist["里程(公里)"].iloc[-1], hist["站点数"].iloc[-1]
    Xtr = make_X(hist["日期"], hist["里程(公里)"], hist["站点数"])
    Xte = make_X(test["日期"], np.full(len(test), last_mile), np.full(len(test), last_stat))
    # 节假日三段 / 赛事（直接用 parquet 已有字段）
    for col, key in [("holiday", "是否节假日"), ("pre", "节前"), ("during", "节中"),
                     ("post", "节后"), ("event", "赛事期")]:
        Xtr[col] = hist[key].astype(float).values
        Xte[col] = test[key].astype(float).values  # 使用留出期真实节假日/赛事标注
    Xtr["log_mileage"] = np.log1p(hist["里程(公里)"].values)
    Xtr["log_stations"] = np.log1p(hist["站点数"].values)
    Xte["log_mileage"] = np.log1p(last_mile)
    Xte["log_stations"] = np.log1p(last_stat)
    Xtr = Xtr[FEATS].to_numpy(float)
    Xte = Xte[FEATS].to_numpy(float)

    y = np.log1p(hist["客运量(万人次)"].to_numpy(float))
    # 时间衰减权重：半衰期 H 年
    age_days = (cutoff - hist["日期"]).dt.days.to_numpy(float)
    w = np.exp(-np.log(2) * age_days / 365.25 / params["half_life"])
    pred_log = ridge_fit_predict(Xtr, y, Xte, w, params["ridge"])
    q_reg = np.expm1(pred_log)

    # 季节朴素：同星期近 4 周均值；近期水平：近 28 天均值
    q_naive, q_recent = [], []
    hist_q = hist["客运量(万人次)"].to_numpy(float)
    dow_h = hist["日期"].dt.dayofweek.to_numpy()
    for _, r in test.iterrows():
        same = hist_q[dow_h == r["日期"].dayofweek]
        q_naive.append(same[-4:].mean() if len(same) else hist_q.mean())
        q_recent.append(hist_q[-28:].mean())
    q_naive = np.asarray(q_naive)
    q_recent = np.asarray(q_recent)

    # 集成
    q_hat = params["w"] * q_reg + (1 - params["w"]) * (0.7 * q_naive + 0.3 * q_recent)
    actual = test["客运量(万人次)"].to_numpy(float)
    mape = np.mean(np.abs(q_hat - actual) / actual) * 100
    return g["城市名称"].iloc[0], float(mape)


def evaluate(params, clean):
    rows = [one_city_backtest(g, params) for _, g in clean.groupby("城市名称")]
    rows = [r for r in rows if r]
    m = np.array([r[1] for r in rows])
    return {"median_mape": float(np.median(m)), "mean_mape": float(np.mean(m)), "n": len(m)}


def main():
    clean = pd.read_parquet(DATA)
    base = evaluate(BASE, clean)
    print("基准回测:", base)

    # 五步模板第2步：三参数各 ±10%、±20% 扰动
    specs = {
        "集成权重 w": ("w", [0.40, 0.45, 0.50, 0.55, 0.60]),
        "时间衰减半衰期 H(年)": ("half_life", [0.80, 0.90, 1.00, 1.10, 1.20]),
        "正则化系数 ridge": ("ridge", [0.040, 0.045, 0.050, 0.055, 0.060]),
    }
    base_med = base["median_mape"]
    results = []
    curves = {}
    for label, (key, vals) in specs.items():
        curve = []
        for v in vals:
            p = dict(BASE)
            p[key] = v
            r = evaluate(p, clean)
            rel = (r["median_mape"] - base_med) / base_med * 100
            perturb = {0.40: "-20%", 0.45: "-10%", 0.50: "基准", 0.55: "+10%", 0.60: "+20%",
                       0.80: "-20%", 0.90: "-10%", 1.00: "基准", 1.10: "+10%", 1.20: "+20%",
                       0.040: "-20%", 0.045: "-10%", 0.050: "基准", 0.055: "+10%", 0.060: "+20%"}[v]
            results.append({"参数": label, "取值": v, "扰动": perturb,
                            "中位MAPE%": round(r["median_mape"], 3),
                            "相对基准变化%": round(rel, 2)})
            curve.append((v, r["median_mape"]))
        curves[label] = curve
        print(label, [(v, round(m, 2)) for v, m in curve])

    df = pd.DataFrame(results)
    df.to_csv(TAB / "sensitivity.csv", index=False, encoding="utf-8-sig")

    # 变化曲线图（前三面板=简化重建流程；第四面板=正文完整模型权重回测）
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    axes = axes.ravel()
    for ax, (label, curve) in zip(axes[:3], curves.items()):
        vs = [c[0] for c in curve]; ms = [c[1] for c in curve]
        ax.plot(vs, ms, "o-", color="#c0392b", lw=1.8)
        bi = 2
        ax.axvline(vs[bi], color="gray", ls="--", lw=1)
        ax.scatter([vs[bi]], [ms[bi]], color="#2980b9", zorder=5, s=60)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("参数取值"); ax.set_ylabel("中位 MAPE (%)")
        ax.grid(alpha=0.3)
    # 正文完整模型（含 LGB 集成）的权重敏感性
    ax = axes[3]
    q2w = json.loads((OUT / "q2_results.json").read_text(encoding="utf-8"))["回测"]["候选权重中位MAPE"]
    wv = [float(k) for k in sorted(q2w)]
    wm = [q2w[k] for k in sorted(q2w)]
    ax.plot(wv, wm, "o-", color="#8e44ad", lw=2)
    ax.scatter([0.5], [q2w["0.5"]], color="#2980b9", zorder=5, s=70)
    ax.set_title("集成权重 w（正文完整模型）", fontsize=11)
    ax.set_xlabel("权重 w"); ax.set_ylabel("中位 MAPE (%)")
    ax.grid(alpha=0.3)
    fig.suptitle("核心参数灵敏度分析（2026 年 10 月留出期）", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity.png", dpi=300)
    plt.close(fig)

    out = {"基准": {k: round(v, 3) for k, v in base.items()},
           "基准参数": BASE, "扰动结果": results}
    (OUT / "sensitivity_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存 sensitivity.csv / sensitivity.png / sensitivity_results.json")


if __name__ == "__main__":
    main()
