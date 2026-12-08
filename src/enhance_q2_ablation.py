# -*- coding: utf-8 -*-
"""
问题2 统一验证口径的消融对比（评审P0/P1）
对 回归 / 季节朴素 / 近期水平 / 基准组合 / 集成 / LightGBM 六个模型，
在【完全相同的训练窗口、验证日期、预测步长与清洗口径】下评估：
  口径一：2026-10 单月留出（训练截至 2026-09-30）；
  口径二：2026-05~10 六起点滚动（各期训练截至前一月末）。
指标：逐城 MAPE 中位、WAPE(全样本)、MAE 中位、RMSE 中位。
同时输出 上海/杭州/武汉/常州 四城 2026-10 留出期 实际vs集成预测 对比图。
设计矩阵与岭回归口径与 sensitivity.py / enhance_rolling.py 完全一致。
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

import lightgbm as lgb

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


def lgbm_recursive(hist, test):
    """LightGBM 基准：滞后/滑动/日历特征，测试月内逐日递归预测。"""
    hq = hist["客运量(万人次)"].to_numpy(float).tolist()
    hd = list(hist["日期"])
    feats_train, y_train = [], []
    for i in range(28, len(hq)):
        f = [hq[i-1], hq[i-2], hq[i-7], hq[i-14], hq[i-21], hq[i-28],
             np.mean(hq[i-7:i]), np.mean(hq[i-14:i]), np.mean(hq[i-28:i]),
             hd[i].dayofweek, hd[i].month, hd[i].day]
        feats_train.append(f)
        y_train.append(np.log1p(hq[i]))
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.9, random_state=42, verbose=-1)
    model.fit(np.asarray(feats_train), np.asarray(y_train))
    preds = []
    ext_q = list(hq)
    for dt in test["日期"]:
        n = len(ext_q)
        f = [ext_q[n-1], ext_q[n-2], ext_q[n-7], ext_q[n-14], ext_q[n-21], ext_q[n-28],
             np.mean(ext_q[n-7:n]), np.mean(ext_q[n-14:n]), np.mean(ext_q[n-28:n]),
             dt.dayofweek, dt.month, dt.day]
        p = float(np.expm1(model.predict(np.asarray(f).reshape(1, -1))[0]))
        p = max(p, 0.0)
        preds.append(p)
        ext_q.append(p)
    return np.asarray(preds)


def city_models(g, test_start, test_end, cutoff, w_ens=0.5, use_lgbm=True):
    g = g.sort_values("日期").reset_index(drop=True)
    hist = g[(g["日期"] >= TRAIN_START) & (g["日期"] <= cutoff) & (g["客运量(万人次)"] > 0)].copy()
    test = g[(g["日期"] >= test_start) & (g["日期"] <= test_end) & (g["客运量(万人次)"] > 0)].copy()
    if len(hist) < 90 or len(test) == 0:
        return None
    last_mile, last_stat = hist["里程(公里)"].iloc[-1], hist["站点数"].iloc[-1]
    Xtr = make_X(hist["日期"]); Xte = make_X(test["日期"])
    for col, key in [("holiday", "是否节假日"), ("pre", "节前"), ("during", "节中"),
                     ("post", "节后"), ("event", "赛事期")]:
        Xtr[col] = hist[key].astype(float).values
        Xte[col] = test[key].astype(float).values
    Xtr["log_mileage"] = np.log1p(hist["里程(公里)"].values)
    Xtr["log_stations"] = np.log1p(hist["站点数"].values)
    Xte["log_mileage"] = np.log1p(last_mile)
    Xte["log_stations"] = np.log1p(last_stat)
    Xtr = Xtr[FEATS].to_numpy(float); Xte = Xte[FEATS].to_numpy(float)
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
    q_naive, q_recent = np.asarray(q_naive), np.asarray(q_recent)
    q_base = 0.7 * q_naive + 0.3 * q_recent
    q_ens = w_ens * q_reg + (1 - w_ens) * q_base
    out = {"城市": g["城市名称"].iloc[0], "dates": list(test["日期"]),
           "actual": test["客运量(万人次)"].to_numpy(float),
           "回归": q_reg, "季节朴素": q_naive, "近期水平": q_recent,
           "基准组合": q_base, "集成": q_ens}
    if use_lgbm:
        try:
            out["LightGBM"] = lgbm_recursive(hist, test)
        except Exception:
            out["LightGBM"] = np.full(len(test), np.nan)
    return out


def metric_dict(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    e = p - a
    return {"MAPE%": float(np.mean(np.abs(e / a)) * 100),
            "MAE": float(np.mean(np.abs(e))),
            "RMSE": float(np.sqrt(np.mean(e ** 2)))}


def evaluate(clean, test_start, test_end, cutoff, use_lgbm=True):
    models = ["回归", "季节朴素", "近期水平", "基准组合", "集成"] + (["LightGBM"] if use_lgbm else [])
    per_city = {m: {"MAPE%": [], "MAE": [], "RMSE": []} for m in models}
    pooled = {m: {"a": [], "p": []} for m in models}
    details = []
    for _, g in clean.groupby("城市名称"):
        r = city_models(g, test_start, test_end, cutoff, use_lgbm=use_lgbm)
        if r is None:
            continue
        details.append(r)
        for m in models:
            mm = metric_dict(r["actual"], r[m])
            for k in mm:
                per_city[m][k].append(mm[k])
            pooled[m]["a"].extend(r["actual"]); pooled[m]["p"].extend(r[m])
    rows = {}
    for m in models:
        a = np.asarray(pooled[m]["a"]); p = np.asarray(pooled[m]["p"])
        rows[m] = {
            "中位MAPE%": round(float(np.median(per_city[m]["MAPE%"])), 3),
            "WAPE全样本%": round(float(np.sum(np.abs(p - a)) / np.sum(a) * 100), 3),
            "中位MAE": round(float(np.median(per_city[m]["MAE"])), 3),
            "中位RMSE": round(float(np.median(per_city[m]["RMSE"])), 3),
        }
    return rows, details


def main():
    clean = pd.read_parquet(ANA / "clean_daily.parquet")

    print("=== 口径一：2026-10 单月留出 ===")
    oct_rows, oct_details = evaluate(clean, pd.Timestamp(2026, 10, 1),
                                     pd.Timestamp(2026, 10, 31), pd.Timestamp(2026, 9, 30))
    oct_df = pd.DataFrame(oct_rows).T
    print(oct_df.to_string())

    print("\n=== 口径二：2026-05~10 六起点滚动（逐期后取均值） ===")
    roll_acc = {}
    for month in range(5, 11):
        ts = pd.Timestamp(2026, month, 1)
        te = ts + pd.offsets.MonthEnd(0)
        cutoff = ts - pd.Timedelta(days=1)
        rows, _ = evaluate(clean, ts, te, cutoff)
        for m, v in rows.items():
            roll_acc.setdefault(m, []).append(v)
        print(f"  2026-{month:02d}: " + "  ".join(
            f"{m} MAPE={v['中位MAPE%']:.2f}" for m, v in rows.items()))
    roll_df = pd.DataFrame({m: {
        "中位MAPE%": round(float(np.mean([v["中位MAPE%"] for v in vs])), 3),
        "WAPE全样本%": round(float(np.mean([v["WAPE全样本%"] for v in vs])), 3),
        "中位MAE": round(float(np.mean([v["中位MAE"] for v in vs])), 3),
        "中位RMSE": round(float(np.mean([v["中位RMSE"] for v in vs])), 3),
    } for m, vs in roll_acc.items()}).T
    print("\n=== 六期平均 ===")
    print(roll_df.to_string())

    abl = pd.concat({"2026-10留出": oct_df, "六期滚动均值": roll_df}, axis=1)
    abl.to_csv(TAB / "q2_ablation.csv", encoding="utf-8-sig")

    # 4 城实际 vs 集成预测 对比图（2026-10 留出期）
    focus = ["上海", "杭州", "武汉", "常州"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=False)
    for ax, city in zip(axes.flat, focus):
        r = next(d for d in oct_details if d["城市"] == city)
        dates = pd.DatetimeIndex(r["dates"])
        ax.plot(dates, r["actual"], "o-", color="#1f4e79", lw=1.8, ms=3.5, label="实际值")
        ax.plot(dates, r["集成"], "s--", color="#e07b39", lw=1.6, ms=3, label="集成预测")
        m = metric_dict(r["actual"], r["集成"])
        ax.set_title(f"{city}（留出期 MAPE={m['MAPE%']:.1f}%）", fontsize=11)
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.set_ylabel("客运量（万人次）", fontsize=9)
    fig.suptitle("典型城市 2026 年 10 月留出期：实际客流与集成模型预测对比", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "q2_actual_vs_pred.png", dpi=300)
    plt.close(fig)

    out = {"口径一_2026-10留出": oct_rows, "口径二_六期滚动均值": {
        m: roll_df.loc[m].to_dict() for m in roll_df.index},
        "说明": "六个模型同一训练窗口/验证日期/清洗口径；集成=0.5*回归+0.5*(0.7*朴素+0.3*近期)；"
               "LightGBM 为独立对照基准(滞后1/2/7/14/21/28+MA7/14/28+日历特征, 逐日递归)。"}
    (ANA / "enhance_q2_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已输出 q2_ablation.csv / q2_actual_vs_pred.png / enhance_q2_ablation.json")


if __name__ == "__main__":
    main()
