#!/usr/bin/env python3
"""Q2：24 城 2026-11 每日客运量预测。
方法：对每个城市用最近窗口拟合 logQ ~ 趋势 + 星期固定效应 的稳健回归，
外推到 11 月；与“同星期季节朴素法”加权集成；权重由 2026-10 留出期回测确定。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import statsmodels.api as sm
import common as cm

CITIES = None

def build_features(dates, anchor):
    t = (dates - anchor).dt.days.values.astype(float)
    dow = dates.dt.dayofweek.values
    X = pd.DataFrame({"t": t})
    for k in range(1, 7):
        X[f"dow{k}"] = (dow == k).astype(float)
    return X

def fit_predict(train, target_dates, window=120, ridge=1.0):
    """单城：窗口内稳健回归外推"""
    train = train.sort_values("日期").tail(window).copy()
    anchor = train["日期"].min()
    X = build_features(train["日期"], anchor)
    y = np.log(train["客运量(万人次)"].values)
    Xc = sm.add_constant(X, has_constant="add")
    # 岭正则避免病态
    try:
        beta = np.linalg.solve(Xc.T @ Xc + ridge*np.eye(Xc.shape[1]), Xc.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(Xc) @ y
    Xt = build_features(pd.Series(target_dates), anchor)
    Xtc = sm.add_constant(Xt, has_constant="add")
    pred = np.exp(Xtc @ beta)
    return np.clip(pred, 1, None), beta

def seasonal_naive(train, target_dates):
    """同星期季节朴素：最近 4 个同星期观测的中位数 × 周环比漂移"""
    train = train.sort_values("日期")
    vals = []
    for d in target_dates:
        d = pd.Timestamp(d)
        same = train[train["日期"].dt.dayofweek == d.dayofweek].tail(4)["客运量(万人次)"].values
        vals.append(np.median(same) if len(same) else train["客运量(万人次)"].median())
    return np.array(vals)

def main():
    global CITIES
    df = pd.read_parquet(cm.ANALYSIS / "clean_daily.parquet")
    cities = sorted(df["城市名称"].unique())
    CITIES = cities
    result = {}
    errors = []

    # ---- 回测：以 2026-10 为留出期，训练集截至 2026-09-30 ----
    for city in cities:
        g = df[df["城市名称"] == city].copy()
        train = g[g["日期"] <= "2026-09-30"]
        test = g[(g["日期"] >= "2026-10-01") & (g["日期"] <= "2026-10-31")]
        if len(test) == 0:
            continue
        dates = pd.to_datetime(test["日期"].values)
        y = test["客运量(万人次)"].values
        p_reg, _ = fit_predict(train, dates)
        p_naive = seasonal_naive(train, dates)
        for w in [0.5, 0.7, 0.9]:
            p = w*p_reg + (1-w)*p_naive
            mape = np.mean(np.abs(p-y)/y)*100
            errors.append({"城市": city, "权重": w, "MAPE": mape})

    err_df = pd.DataFrame(errors)
    # 选全局最优权重（中位 MAPE 最小）
    ws = err_df.groupby("权重")["MAPE"].median()
    best_w = float(ws.idxmin())
    result["回测"] = {
        "留出期": "2026-10-01~2026-10-31",
        "候选权重中位MAPE": {str(k): round(float(v),2) for k,v in ws.items()},
        "最优回归权重": best_w,
        "最优权重下各城MAPE": err_df[err_df["权重"]==best_w][["城市","MAPE"]].round(2).to_dict("records"),
        "平均MAPE": round(float(err_df[err_df["权重"]==best_w]["MAPE"].mean()),2),
        "中位MAPE": round(float(err_df[err_df["权重"]==best_w]["MAPE"].median()),2),
    }

    # ---- 正式预测：2026-11-01~30，训练截至 2026-10-31 ----
    target_dates = pd.date_range("2026-11-01", "2026-11-30")
    pred_rows = []
    for city in cities:
        g = df[df["城市名称"] == city]
        train = g[g["日期"] <= "2026-10-31"]
        p_reg, _ = fit_predict(train, target_dates)
        p_naive = seasonal_naive(train, target_dates)
        pred = best_w*p_reg + (1-best_w)*p_naive
        # 四舍五入到 0.1 万人次
        pred = np.round(pred, 1)
        for d, v in zip(target_dates, pred):
            pred_rows.append({"日期": d, "城市名称": city, "预测客运量": float(v)})
    pred_df = pd.DataFrame(pred_rows)

    # 写入 result1.xlsx（按模板结构）
    tpl = pd.read_parquet(cm.ANALYSIS / "tpl_result1.parquet")
    out = tpl.copy()
    day_cols = [c for c in tpl.columns if "客运量" in c]
    for city in tpl["城市名称"]:
        sub = pred_df[pred_df["城市名称"]==city].sort_values("日期")
        for col, (_, r) in zip(day_cols, sub.iterrows()):
            out.loc[out["城市名称"]==city, col] = r["预测客运量"]
    out_path = cm.ROOT / "result1.xlsx"
    out.to_excel(out_path, index=False)
    result["输出文件"] = str(out_path)
    result["预测城市数"] = len(cities)

    # 表1：11-28/29/30
    tbl1 = []
    for city in cities:
        sub = pred_df[pred_df["城市名称"]==city].copy()
        sub["d"] = sub["日期"].dt.day
        row = {"城市": city}
        for day in [28,29,30]:
            row[f"11月{day}日"] = float(sub.loc[sub["d"]==day, "预测客运量"].iloc[0])
        tbl1.append(row)
    tbl1df = pd.DataFrame(tbl1)
    cm.save_csv(tbl1df, "q2_table1.csv")
    result["表1"] = tbl1df.to_dict("records")

    # 各城 11 月日均
    monthly_avg = pred_df.groupby("城市名称")["预测客运量"].mean().round(1).sort_values(ascending=False)
    result["各城11月日均"] = monthly_avg.to_dict()

    cm.save_json(result, "q2_results.json")
    print(f"Q2 DONE best_w={best_w} MAPE={result['回测']['平均MAPE']}% med={result['回测']['中位MAPE']}%")

if __name__ == "__main__":
    main()
