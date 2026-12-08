#!/usr/bin/env python3
"""Q3：54 城（珠海除外）月度客运强度预测 + 关系分析 + 升降期判定。
方法：每个城市拟合 强度 ~ 线性趋势 + 月历哑变量 的稳健回归，外推 6 个月；
留出 2026-05~10 回测。关系分析：强度 vs 人口规模/线网成熟度(里程、线路数)/人口密度。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import statsmodels.api as sm
import common as cm

def fit_predict_city(g, target_months, window=42, ridge=1.0):
    g = g.sort_values("dt").tail(window).copy()
    t0 = g["dt"].min()
    y = g["客运强度（万人次每公里日）"].values.astype(float)
    t = ((g["dt"] - t0).dt.days / 30.44).values
    month = g["dt"].dt.month.values
    X = pd.DataFrame({"t": t})
    for m in range(2, 13):
        X[f"m{m}"] = (month == m).astype(float)
    Xc = sm.add_constant(X, has_constant="add")
    try:
        beta = np.linalg.solve(Xc.T@Xc + ridge*np.eye(Xc.shape[1]), Xc.T@y)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(Xc) @ y
    # 目标
    tm = pd.DatetimeIndex(pd.to_datetime(target_months))
    Xt = pd.DataFrame({"t": ((tm - t0).days/30.44).values})
    for m in range(2, 13):
        Xt[f"m{m}"] = (tm.month == m).astype(float)
    Xtc = sm.add_constant(Xt, has_constant="add")
    pred = Xtc.values @ beta
    return np.clip(pred, 0.01, None), beta[1]  # 返回斜率

def main():
    d2 = pd.read_parquet(cm.ANALYSIS / "monthly.parquet")
    d3 = pd.read_parquet(cm.ANALYSIS / "opstart.parquet")
    d4 = pd.read_parquet(cm.ANALYSIS / "pop.parquet")
    tpl = pd.read_parquet(cm.ANALYSIS / "tpl_result2.parquet")
    target_cities = [c for c in tpl["城市名称"] if c != "珠海"]
    result = {}

    # ---- 回测：留出 2026-05~10 ----
    errs = []
    for city in target_cities:
        g = d2[d2["城市"] == city]
        train = g[g["dt"] <= "2026-04-01"]
        test = g[(g["dt"] >= "2026-05-01") & (g["dt"] <= "2026-10-01")]
        if len(test) < 3:
            continue
        pred, _ = fit_predict_city(train, test["dt"].tolist())
        y = test["客运强度（万人次每公里日）"].values
        mape = np.mean(np.abs(pred-y)/np.maximum(y,0.05))*100
        errs.append({"城市": city, "MAPE": mape})
    ef = pd.DataFrame(errs)
    result["回测"] = {"留出期": "2026-05~2026-10", "平均MAPE": round(float(ef["MAPE"].mean()),2),
                   "中位MAPE": round(float(ef["MAPE"].median()),2)}

    # ---- 正式预测 2026-11 ~ 2027-04 ----
    future = pd.date_range("2026-11-01", "2027-04-01", freq="MS")
    pred_rows = []
    slopes = {}
    for city in target_cities:
        g = d2[d2["城市"] == city]
        pred, slope = fit_predict_city(g, future.tolist())
        slopes[city] = slope
        for dt, v in zip(future, pred):
            pred_rows.append({"城市": city, "dt": dt, "强度": round(float(v), 3)})
    pf = pd.DataFrame(pred_rows)

    # 写入 result2.xlsx
    out = tpl.copy()
    fcols = [c for c in tpl.columns if "客运强度" in c]
    for city in tpl["城市名称"]:
        if city == "珠海":
            continue
        sub = pf[pf["城市"] == city].sort_values("dt")
        for col, (_, r) in zip(fcols, sub.iterrows()):
            out.loc[out["城市名称"] == city, col] = r["强度"]
    out_path = cm.ROOT / "result2.xlsx"
    out.to_excel(out_path, index=False)
    result["输出文件"] = str(out_path)
    result["预测城市数"] = len(target_cities)

    # 表2：12 城
    tbl2cities = ["北京","上海","广州","杭州","长沙","重庆","乌鲁木齐","大连","青岛","芜湖","淮安","三亚"]
    tbl2 = []
    for city in tbl2cities:
        sub = pf[pf["城市"] == city].sort_values("dt")
        row = {"城市": city}
        for dt, v in zip(sub["dt"], sub["强度"]):
            row[dt.strftime("%Y-%m")] = v
        tbl2.append(row)
    tbl2df = pd.DataFrame(tbl2)
    cm.save_csv(tbl2df, "q3_table2.csv")
    result["表2"] = tbl2df.to_dict("records")

    # ---- 关系分析：强度 vs 城市规模/线网成熟度/人口密度 ----
    # 最新月（2026-10）截面
    latest = d2[d2["dt"] == "2026-10-01"].copy()
    pop_latest = d4.set_index("城市名称")["2025年市区总人口（万人）"]
    op = d3.set_index("城市名称")["轨道交通始运营时间"].astype(str)
    opyr = pd.to_datetime(op.str.strip(), format="%Y-%m")
    latest["人口规模"] = latest["城市"].map(pop_latest)
    latest["运营年限"] = latest["城市"].map((pd.Timestamp("2026-10-01") - opyr).dt.days/365.25)
    latest["人口密度代理"] = latest["人口规模"] / latest["运营里程（公里）"]  # 万人/公里（线网服务人口密度）
    latest = latest.dropna(subset=["人口规模","运营年限"])
    corr_cols = ["客运强度（万人次每公里日）", "人口规模", "运营里程（公里）", "运营线路条数", "运营年限", "人口密度代理"]
    corr = latest[corr_cols].corr().round(3)
    corr.to_csv(cm.TABLES / "q3_corr.csv", encoding="utf-8-sig")
    result["相关矩阵"] = corr.to_dict()
    # 面板回归 log强度 ~ log人口 + log里程 + log线路 + 运营年限
    lr = latest.copy()
    lr["logI"] = np.log(lr["客运强度（万人次每公里日）"].clip(lower=0.01))
    lr["logPop"] = np.log(lr["人口规模"])
    lr["logLen"] = np.log(lr["运营里程（公里）"])
    lr["logLines"] = np.log(lr["运营线路条数"].clip(lower=1))
    Xr = sm.add_constant(lr[["logPop","logLen","logLines","运营年限"]])
    mreg = sm.OLS(lr["logI"], Xr).fit(cov_type="HC1")
    # 单变量回归（规避人口/里程/线路数间的强共线性，分别报告各因素效应）
    uni = {}
    for var in ["logPop","logLen","logLines","运营年限"]:
        Xu = sm.add_constant(lr[[var]])
        mu = sm.OLS(lr["logI"], Xu).fit(cov_type="HC1")
        uni[var] = {"系数": round(float(mu.params[var]),3), "p值": float(f"{mu.pvalues[var]:.3g}"),
                    "R2": round(float(mu.rsquared),3)}
    result["截面回归"] = {
        "R2": round(float(mreg.rsquared),3),
        "系数": {k: {"系数": round(float(mreg.params[k]),3), "p值": float(f"{mreg.pvalues[k]:.3g}")} for k in Xr.columns},
        "单变量回归": uni,
        "说明": "人口规模、运营里程、线路数三者相关性>0.6存在强共线，多元回归系数不显著；单变量回归显示三者均显著为正。"
    }

    # ---- 上升期/下降期判定（近12个月强度斜率 + 未来6个月预测斜率） ----
    trend_rows = []
    for city in target_cities:
        g = d2[d2["城市"] == city].sort_values("dt").tail(12)
        if len(g) < 6:
            continue
        yy = g["客运强度（万人次每公里日）"].values
        xx = np.arange(len(yy))
        sl = np.polyfit(xx, yy, 1)[0] if len(yy) >= 2 else 0
        # 相对变化率：斜率*12 / 近12月均值（对极小基数城市做缩尾，避免失真）
        rel = sl*12/ max(np.mean(yy), 0.05) * 100
        rel = float(np.clip(rel, -100, 100))
        trend_rows.append({"城市": city, "近12月斜率": round(float(sl),4), "年化变化率%": round(float(rel),1),
                           "未来6月预测斜率": round(float(slopes[city]),4),
                           "最新强度": round(float(yy[-1]),3)})
    tf = pd.DataFrame(trend_rows)
    cm.save_csv(tf, "q3_city_trend.csv")
    rising = tf[tf["年化变化率%"] > 5].sort_values("年化变化率%", ascending=False)
    falling = tf[tf["年化变化率%"] < -5].sort_values("年化变化率%")
    result["上升期城市"] = rising[["城市","年化变化率%","最新强度"]].to_dict("records")
    result["下降期城市"] = falling[["城市","年化变化率%","最新强度"]].to_dict("records")
    result["趋势分类统计"] = {"上升期": len(rising), "下降期": len(falling), "平稳": len(tf)-len(rising)-len(falling)}

    cm.save_json(result, "q3_results.json")
    print(f"Q3 DONE MAPE={result['回测']['中位MAPE']}% R2={result['截面回归']['R2']} 上升{len(rising)}下降{len(falling)}")

if __name__ == "__main__":
    main()
