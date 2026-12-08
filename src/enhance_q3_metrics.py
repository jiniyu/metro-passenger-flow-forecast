# -*- coding: utf-8 -*-
"""
补强3（续）：问题3 月度客运强度预测的多指标评价
重建论文第7章面板外推模型：log I_it = 城市FE + 月虚拟变量 + 线性趋势，
以 2026-05~2026-10 为留出期（训练截至 2026-04），逐城计算 MAE/RMSE/MAPE 与全样本 WAPE，
口径与 q3_results.json 的 MAPE 对照。数据来自 monthly.parquet。
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
ANA = ROOT / "analysis"
TAB = ROOT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

m = pd.read_parquet(ANA / "monthly.parquet").copy()
m = m[m["城市"] != "珠海"].copy()
m["dt"] = pd.to_datetime(m["dt"])
m["I"] = m["客运强度（万人次每公里日）"].fillna(m["客运强度_计算"])
m["logI"] = np.log(m["I"].clip(lower=1e-4))
m["month"] = m["dt"].dt.month
m["t"] = (m["dt"].dt.year - 2021) + (m["month"] - 1) / 12

CUT = pd.Timestamp(2026, 4, 1)
train = m[(m["dt"] <= CUT) & (m["I"] > 0) & np.isfinite(m["logI"])].copy().reset_index(drop=True)
test = m[m["dt"] >= pd.Timestamp(2026, 5, 1)].copy()

CITY_tr = pd.get_dummies(train["城市"], prefix="city", drop_first=True, dtype=float)
MON_tr = pd.get_dummies(train["month"], prefix="m", drop_first=True, dtype=float)
Xtr = pd.concat([CITY_tr, MON_tr, train[["t"]].reset_index(drop=True)], axis=1)
Xtr = sm.add_constant(Xtr, has_constant="add")
res = sm.OLS(train["logI"].values, Xtr.values).fit()

# 构造测试设计矩阵：对齐训练列，缺失列补0
pred_log = []
for _, r in test.iterrows():
    row = np.zeros(Xtr.shape[1]); row[0] = 1.0
    cols = list(Xtr.columns)
    for c in [f"city_{r['城市']}"]:
        if c in cols: row[cols.index(c)] = 1.0
    mc = f"m_{int(r['month'])}"
    if mc in cols: row[cols.index(mc)] = 1.0
    row[cols.index("t")] = (r["dt"].year - 2021) + (r["month"] - 1) / 12
    pred_log.append(row @ res.params)
test = test.copy()
test["pred"] = np.exp(np.asarray(pred_log))

rows = []
for city, g in test.groupby("城市"):
    a = g["I"].values; p = g["pred"].values
    ok = np.isfinite(a) & np.isfinite(p) & (a > 0)
    if ok.sum() == 0: continue
    a, p = a[ok], p[ok]
    rows.append({"城市": city,
                 "MAPE%": float(np.mean(np.abs((p - a) / a)) * 100),
                 "MAE": float(np.mean(np.abs(p - a))),
                 "RMSE": float(np.sqrt(np.mean((p - a) ** 2))),
                 "WAPE%": float(np.sum(np.abs(p - a)) / np.sum(a) * 100)})
t = pd.DataFrame(rows)
t.to_csv(TAB / "q3_metrics.csv", index=False, encoding="utf-8-sig")
all_a = np.concatenate([test.loc[(test["城市"] == r) & (test["I"] > 0), "I"].values for r in t["城市"]])
all_p = np.concatenate([test.loc[(test["城市"] == r) & (test["I"] > 0), "pred"].values for r in t["城市"]])
wape_all = float(np.sum(np.abs(all_p - all_a)) / np.sum(all_a) * 100)

out = {
    "留出期": "2026-05~2026-10", "训练截至": "2026-04", "城市数": int(len(t)),
    "MAPE均值%": round(t["MAPE%"].mean(), 3),
    "MAPE中位%": round(t["MAPE%"].median(), 3),
    "MAE中位": round(t["MAE"].median(), 4),
    "RMSE中位": round(t["RMSE"].median(), 4),
    "WAPE_全样本%": round(wape_all, 3),
    "WAPE_逐城中位%": round(t["WAPE%"].median(), 3),
    "对照_q3_results中位MAPE%": json.loads((ANA / "q3_results.json").read_text(encoding="utf-8"))["回测"]["中位MAPE"],
    "说明": "面板模型 log I = 城市FE + 月虚拟变量 + 线性趋势，训练截至2026-04，留出2026-05~10。",
}
(ANA / "enhance_q3_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
print("\n已输出 q3_metrics.csv / enhance_q3_metrics.json")
