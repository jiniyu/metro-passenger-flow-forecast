# -*- coding: utf-8 -*-
"""
补强2+3：多起点滚动回测确定集成权重 + MAE/RMSE/MAPE/WAPE 多指标评价（问题2，日度）
- 滚动回测：以 2026-05 ~ 2026-10 六个月分别作留出期，训练截至各留出期前一月末，
  对候选集成权重 w∈{0.3,0.5,0.7,0.9} 逐城回测，用多期中位 MAPE 的均值择优，
  降低单一留出期定权重 risks。
- 多指标：在最优 w 下逐城计算 MAE/RMSE/MAPE，并按城市汇总计算 WAPE，
  说明 WAPE 对城市规模差异的稳健性。
复用 sensitivity.py 的 make_X / ridge_fit_predict 设计矩阵与岭回归实现，口径完全一致。
数据来自 clean_daily.parquet。
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ANA = ROOT / "analysis"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
for p in (FIG, TAB):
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

# ---------- 与 sensitivity.py 完全一致的设计矩阵与求解 ----------
REF = pd.Timestamp("2019-01-01")
TRAIN_START = pd.Timestamp("2023-02-01")
HALF_LIFE, RIDGE = 1.0, 0.05
FEATS = ["const", "t", "t2", "sin1", "cos1", "sin2", "cos2",
         "dow2", "dow3", "dow4", "dow5", "dow6", "dow7",
         "holiday", "pre", "during", "post", "event", "log_mileage", "log_stations"]


def make_X(dates):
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
    good = np.nanmax(np.abs(Xtr), axis=0) > 1e-12
    Xtr, Xte = Xtr[:, good], Xte[:, good]
    sw = np.sqrt(w)
    scale = np.sqrt(np.sum((Xtr * sw[:, None]) ** 2, axis=0)) + 1e-9
    Xs = Xtr / scale
    A = Xs.T @ (Xs * w[:, None]) + ridge * np.diag(1.0 / scale ** 2)
    b = np.linalg.solve(A, Xs.T @ (ytr * w))
    return (Xte / scale) @ b


def city_backtest(g, w_ens, test_start, test_end, cutoff):
    """单城回测：训练 TRAIN_START~cutoff，预测 test_start~test_end。返回逐点预测与真实。"""
    g = g.sort_values("日期").reset_index(drop=True)
    hist = g[(g["日期"] >= TRAIN_START) & (g["日期"] <= cutoff) & (g["客运量(万人次)"] > 0)].copy()
    test = g[(g["日期"] >= test_start) & (g["日期"] <= test_end) & (g["客运量(万人次)"] > 0)].copy()
    if len(hist) < 90 or len(test) == 0:
        return None

    last_mile, last_stat = hist["里程(公里)"].iloc[-1], hist["站点数"].iloc[-1]
    Xtr = make_X(hist["日期"])
    Xte = make_X(test["日期"])
    for col, key in [("holiday", "是否节假日"), ("pre", "节前"), ("during", "节中"),
                     ("post", "节后"), ("event", "赛事期")]:
        Xtr[col] = hist[key].astype(float).values
        Xte[col] = test[key].astype(float).values
    Xtr["log_mileage"] = np.log1p(hist["里程(公里)"].values)
    Xtr["log_stations"] = np.log1p(hist["站点数"].values)
    Xte["log_mileage"] = np.log1p(last_mile)
    Xte["log_stations"] = np.log1p(last_stat)
    Xtr = Xtr[FEATS].to_numpy(float)
    Xte = Xte[FEATS].to_numpy(float)

    y = np.log1p(hist["客运量(万人次)"].to_numpy(float))
    age_days = (cutoff - hist["日期"]).dt.days.to_numpy(float)
    w = np.exp(-np.log(2) * age_days / 365.25 / HALF_LIFE)
    q_reg = np.expm1(ridge_fit_predict(Xtr, y, Xte, w, RIDGE))

    hist_q = hist["客运量(万人次)"].to_numpy(float)
    dow_h = hist["日期"].dt.dayofweek.to_numpy()
    q_naive, q_recent = [], []
    for dt in test["日期"]:
        same = hist_q[dow_h == dt.dayofweek]
        q_naive.append(same[-4:].mean() if len(same) else hist_q.mean())
        q_recent.append(hist_q[-28:].mean())
    q_hat = w_ens * q_reg + (1 - w_ens) * (0.7 * np.asarray(q_naive) + 0.3 * np.asarray(q_recent))
    return {"城市": g["城市名称"].iloc[0], "actual": test["客运量(万人次)"].to_numpy(float),
            "pred": q_hat}


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    mape = np.mean(np.abs(err / actual)) * 100
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    return mape, mae, rmse


def evaluate_period(clean, w_ens, test_start, test_end, cutoff):
    rows = [city_backtest(g, w_ens, test_start, test_end, cutoff) for _, g in clean.groupby("城市名称")]
    rows = [r for r in rows if r]
    city_metrics = []
    all_a, all_p = [], []
    for r in rows:
        mape, mae, rmse = metrics(r["actual"], r["pred"])
        city_metrics.append({"城市": r["城市"], "MAPE%": mape, "MAE": mae, "RMSE": rmse})
        all_a.extend(r["actual"]); all_p.extend(r["pred"])
    all_a, all_p = np.asarray(all_a), np.asarray(all_p)
    wape = np.sum(np.abs(all_p - all_a)) / np.sum(all_a) * 100
    city_wape = [np.sum(np.abs(r["pred"] - r["actual"])) / np.sum(r["actual"]) * 100 for r in rows]
    return {
        "城市MAPE中位%": float(np.median([c["MAPE%"] for c in city_metrics])),
        "城市MAPE均值%": float(np.mean([c["MAPE%"] for c in city_metrics])),
        "城市MAE中位": float(np.median([c["MAE"] for c in city_metrics])),
        "城市RMSE中位": float(np.median([c["RMSE"] for c in city_metrics])),
        "WAPE_全样本%": float(wape),
        "WAPE_逐城中位%": float(np.median(city_wape)),
        "n": len(rows),
        "city_metrics": city_metrics,
    }


def main():
    clean = pd.read_parquet(ANA / "clean_daily.parquet")
    # 6 个滚动留出期：每月一整月
    periods = []
    for month in range(5, 11):
        ts = pd.Timestamp(2026, month, 1)
        te = ts + pd.offsets.MonthEnd(0)
        cutoff = ts - pd.Timedelta(days=1)
        periods.append((f"2026-{month:02d}", ts, te, cutoff))

    W = [0.3, 0.5, 0.7, 0.9]
    print("=== 多起点滚动回测（各期中位MAPE%，括号为WAPE全样本%）===")
    roll = []  # 每行：留出期 x 权重
    for label, ts, te, cutoff in periods:
        for w in W:
            r = evaluate_period(clean, w, ts, te, cutoff)
            roll.append({"留出期": label, "权重w": w,
                         "中位MAPE%": round(r["城市MAPE中位%"], 3),
                         "WAPE全样本%": round(r["WAPE_全样本%"], 3)})
            print(f"  {label} w={w}: MAPE中位={r['城市MAPE中位%']:.2f}%  WAPE={r['WAPE_全样本%']:.2f}%")

    roll_df = pd.DataFrame(roll)
    roll_df.to_csv(TAB / "rolling_backtest.csv", index=False, encoding="utf-8-sig")

    # 按权重汇总：多期平均中位MAPE 与 多期中位MAPE
    summary = []
    for w in W:
        sub = roll_df[roll_df["权重w"] == w]
        summary.append({
            "权重w": w,
            "6期中位MAPE均值%": round(sub["中位MAPE%"].mean(), 3),
            "6期中位MAPE的中位%": round(sub["中位MAPE%"].median(), 3),
            "6期WAPE均值%": round(sub["WAPE全样本%"].mean(), 3),
            "最差期MAPE%": round(sub["中位MAPE%"].max(), 3),
        })
    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(TAB / "rolling_summary.csv", index=False, encoding="utf-8-sig")
    best_w = float(sum_df.loc[sum_df["6期中位MAPE均值%"].idxmin(), "权重w"])
    print("\n=== 按权重汇总 ===")
    print(sum_df.to_string(index=False))
    print("多起点滚动择优 w =", best_w)

    # 单留出期(2026-10)口径，与正文对照
    single = evaluate_period(clean, 0.5, pd.Timestamp(2026, 10, 1),
                             pd.Timestamp(2026, 10, 31), pd.Timestamp(2026, 9, 30))
    print("\n=== 最优权重下多指标（2026-10 留出期，w=%.1f）===" % best_w)
    print({k: (round(v, 3) if isinstance(v, float) else v)
           for k, v in single.items() if k != "city_metrics"})

    # 滚动回测图：各期MAPE曲线 + 权重汇总柱状
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    for w in W:
        sub = roll_df[roll_df["权重w"] == w]
        ax.plot(sub["留出期"], sub["中位MAPE%"], "o-", lw=1.7, label=f"w={w}")
    ax.set_title("各留出期中位 MAPE（多起点滚动）")
    ax.set_ylabel("中位 MAPE (%)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30)
    ax = axes[1]
    bar_colors = ["#c0392b" if w == best_w else "#95a5a6" for w in sum_df["权重w"]]
    bars = ax.bar([str(w) for w in sum_df["权重w"]], sum_df["6期中位MAPE均值%"],
                  color=bar_colors)
    ax.set_title("各权重 6 期平均中位 MAPE")
    ax.set_xlabel("集成权重 w"); ax.set_ylabel("平均中位 MAPE (%)"); ax.grid(alpha=0.3, axis="y")
    for b, v in zip(bars, sum_df["6期中位MAPE均值%"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=9)
    fig.suptitle("集成权重的多起点滚动回测（降低单一留出期定权重风险）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "q2_rolling.png", dpi=300)
    plt.close(fig)

    out = {
        "滚动留出期": [p[0] for p in periods],
        "候选权重": W,
        "逐期结果": roll,
        "权重汇总": summary,
        "多起点择优权重": best_w,
        "单期对照_2026-10_w0.5": {k: v for k, v in single.items() if k != "city_metrics"},
        "说明": "训练期 2023-02-01 起，各留出期训练截至前一月末；设计矩阵与岭回归口径与 sensitivity.py 完全一致。",
    }
    (ANA / "enhance_rolling.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已输出 rolling_backtest.csv / rolling_summary.csv / q2_rolling.png / enhance_rolling.json")


if __name__ == "__main__":
    main()
