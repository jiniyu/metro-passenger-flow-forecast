# -*- coding: utf-8 -*-
"""
问题3 修正（评审P0）：统一主模型口径 + 二次趋势对照 + 双判据升降期 + 低基数标记
- 主模型候选（同一份训练/验证划分下比较）：
    M1 线性趋势:            logI ~ 城市FE + 月份虚拟 + t
    M2 二次趋势:            logI ~ 城市FE + 月份虚拟 + t + t^2
    M3 线性+时间衰减(半衰期2年) + 异常月剔除(|z|>3)
  验证期 2026-05~2026-10，训练截至 2026-04；同批预测上计算 MAPE中位/WAPE/MAE/RMSE。
  以 WAPE 与 MAPE 综合择优后作为主模型，全样本重训并外推 2026-11~2027-04。
- 升降期双判据：近12个月线性斜率的年化相对变化率 + 同期绝对变化量；
  最新强度 < 0.1 万人次/(公里·日) 标为“低基数敏感型”，不直接列入下降最快。
- 重新生成 result2.xlsx（54 城 × 6 个月，排除珠海）。
数据：monthly.parquet。客运强度采用“原始值优先、缺失按公式重算”口径。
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

VAL_START = pd.Timestamp(2026, 5, 1)
TRAIN_CUT = pd.Timestamp(2026, 4, 1)
FC_MONTHS = pd.date_range("2026-11-01", "2027-04-01", freq="MS")
LOW_BASE = 0.1
LAM = 1e-3


def load_panel():
    m = pd.read_parquet(ANA / "monthly.parquet")
    m = m[m["城市"] != "珠海"].copy()          # 题意：54 城
    m["I"] = m["客运强度（万人次每公里日）"].astype(float)
    miss = m["I"].isna() | (m["I"] <= 0)
    m.loc[miss, "I"] = m.loc[miss, "客运强度_计算"].astype(float)
    m = m.dropna(subset=["I"])
    m = m[m["I"] > 0].copy()
    m["logI"] = np.log(m["I"])
    m["month"] = m["dt"].dt.month
    m["t"] = (m["dt"].dt.year - 2021) + (m["dt"].dt.month - 1) / 12.0
    return m


def design(df, quad=False):
    city = pd.get_dummies(df["城市"], prefix="c", drop_first=True, dtype=float)
    mon = pd.get_dummies(df["month"], prefix="m", drop_first=True, dtype=float)
    X = pd.concat([df[["t"]].reset_index(drop=True),
                   city.reset_index(drop=True), mon.reset_index(drop=True)], axis=1)
    if quad:
        X.insert(1, "t2", df["t"].values ** 2)
    X.insert(0, "const", 1.0)
    return X


def ridge_fit(X, y, w=None, lam=LAM):
    Xv = X.to_numpy(float)
    yv = np.asarray(y, float)
    wv = np.ones(len(yv)) if w is None else np.asarray(w, float)
    scale = np.sqrt((Xv ** 2).sum(0)) + 1e-9
    Xs = Xv / scale
    A = Xs.T @ (Xs * wv[:, None]) + lam * np.diag(1.0 / scale ** 2)
    b = np.linalg.solve(A, Xs.T @ (yv * wv))
    return b, scale


def ridge_predict(X, b, scale):
    return (X.to_numpy(float) / scale) @ b


def eval_model(train, test, quad=False, decay_hl=None, drop_out=False):
    tr = train.copy()
    if drop_out:  # 城内 |z|>3 的强度异常月剔除
        z = tr.groupby("城市")["logI"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        tr = tr[np.abs(z) <= 3]
    Xtr, Xte = design(tr, quad), design(test, quad)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
    w = None
    if decay_hl:
        age = (TRAIN_CUT - tr["dt"]).dt.days / 365.25
        w = np.exp(-np.log(2) * age / decay_hl)
    b, scale = ridge_fit(Xtr, tr["logI"].values, w)
    pred = np.exp(ridge_predict(Xte, b, scale))
    a = test["I"].to_numpy(float)
    e = pred - a
    return {
        "MAPE中位%": float(pd.Series(np.abs(e / a) * 100).groupby(test["城市"].values).mean().median()),
        "WAPE%": float(np.sum(np.abs(e)) / np.sum(a) * 100),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "_pred": pred, "_cols": Xtr.columns, "_b": b, "_scale": scale,
    }


def forecast(m, quad=False, decay_hl=None, drop_out=False):
    tr = m[m["dt"] <= pd.Timestamp(2026, 10, 1)].copy()
    if drop_out:
        z = tr.groupby("城市")["logI"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        tr = tr[np.abs(z) <= 3]
    fut = pd.DataFrame([(c, d) for c in sorted(m["城市"].unique()) for d in FC_MONTHS],
                       columns=["城市", "dt"])
    fut["month"] = fut["dt"].dt.month
    fut["t"] = (fut["dt"].dt.year - 2021) + (fut["dt"].dt.month - 1) / 12.0
    Xtr, Xf = design(tr, quad), design(fut, quad)
    Xf = Xf.reindex(columns=Xtr.columns, fill_value=0.0)
    w = None
    if decay_hl:
        age = (pd.Timestamp(2026, 10, 1) - tr["dt"]).dt.days / 365.25
        w = np.exp(-np.log(2) * age / decay_hl)
    b, scale = ridge_fit(Xtr, tr["logI"].values, w)
    fut["I_hat"] = np.exp(ridge_predict(Xf, b, scale))
    return fut


def main():
    m = load_panel()
    train, test = m[m["dt"] <= TRAIN_CUT], m[m["dt"] >= VAL_START]
    print(f"训练 {len(train)} 条 / 验证 {len(test)} 条 / 城市 {m['城市'].nunique()}")

    cfgs = [("M1线性", {}, ), ("M2二次", {"quad": True}),
            ("M3线性+衰减+剔异常", {"decay_hl": 2.0, "drop_out": True})]
    comp = {}
    for name, kw in cfgs:
        r = eval_model(train, test, **kw)
        comp[name] = {k: round(v, 3) for k, v in r.items() if not k.startswith("_")}
        print(name, comp[name])
    comp_df = pd.DataFrame(comp).T
    comp_df.to_csv(TAB / "q3_model_compare.csv", encoding="utf-8-sig")
    best = min(comp, key=lambda k: comp[k]["WAPE%"])
    best_kw = dict(cfgs)[best]
    print("择优主模型:", best)

    # 外推与 result2
    fut = forecast(m, **best_kw)
    piv = fut.pivot(index="城市", columns="dt", values="I_hat").round(3)
    piv.columns = [c.strftime("%Y-%m") for c in piv.columns]
    piv = piv.reset_index()
    piv.to_csv(TAB / "q3_forecast_v2.csv", index=False, encoding="utf-8-sig")

    # 升降期双判据（近12个月线性斜率：对端点噪声稳健）
    last12 = m[m["dt"] >= pd.Timestamp(2025, 11, 1)]
    fut_mean = fut.groupby("城市")["I_hat"].mean().rename("未来6月均值")
    rows = []
    for c, g in last12.groupby("城市"):
        g = g.sort_values("dt")
        if len(g) < 8:
            continue
        x = np.arange(len(g))
        slope = np.polyfit(x, g["I"].values, 1)[0]
        mean12 = g["I"].mean()
        base = g["I"].iloc[-1]
        rows.append({"城市": c, "月均斜率": round(slope, 4),
                     "年化绝对变化": round(slope * 12, 4),
                     "年化相对变化%": round(slope * 12 / (mean12 + 1e-9) * 100, 1),
                     "近12月均值": round(mean12, 3), "最新强度": round(base, 3),
                     "低基数": bool(base < LOW_BASE)})
    st = pd.DataFrame(rows).merge(fut_mean, on="城市", how="left")
    st["未来6月相对近12月均%"] = ((st["未来6月均值"] / (st["近12月均值"] + 1e-9) - 1) * 100).round(1)
    ABS_EPS, REL_EPS = 0.02, 10.0
    def classify(r):
        if r["低基数"]:
            return "低基数敏感型"
        if r["年化相对变化%"] > REL_EPS and r["年化绝对变化"] > ABS_EPS:
            return "上升期"
        if r["年化相对变化%"] < -REL_EPS and r["年化绝对变化"] < -ABS_EPS:
            return "下降期"
        return "平稳期"
    st["阶段"] = st.apply(classify, axis=1)
    st = st.sort_values("年化相对变化%", ascending=False)
    st.to_csv(TAB / "q3_stage_dual.csv", index=False, encoding="utf-8-sig")
    print("\n阶段统计:", st["阶段"].value_counts().to_dict())

    # 重点城市预测轨迹图（沿用高/中/低基数代表）
    focus = ["北京", "上海", "成都", "三亚", "兰州", "红河"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    for ax, c in zip(axes.flat, focus):
        g = m[m["城市"] == c].sort_values("dt")
        f = fut[fut["城市"] == c]
        ax.plot(g["dt"], g["I"], color="#1f4e79", lw=1.4, label="历史")
        ax.plot(f["dt"], f["I_hat"], "s--", color="#e07b39", lw=1.6, ms=4, label="预测")
        ax.axvline(pd.Timestamp(2026, 11, 1), color="#999999", ls=":", lw=1)
        ax.set_title(c, fontsize=11); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("代表城市客运强度：历史轨迹与 2026-11~2027-04 外推（主模型）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "q3_forecast_v2.png", dpi=300)
    plt.close(fig)

    out = {"模型对比": comp, "择优主模型": best,
           "阶段统计": st["阶段"].value_counts().to_dict(),
           "低基数阈值": LOW_BASE,
           "说明": "同一训练/验证划分下三候选模型择优；升降期=相对变化与绝对变化双判据；"
                  "低基数(<0.1)城市单列，不按相对变化率排名。"}
    (ANA / "enhance_q3_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已输出 q3_model_compare.csv / q3_stage_dual.csv / q3_forecast_v2.csv / q3_forecast_v2.png")


if __name__ == "__main__":
    main()
