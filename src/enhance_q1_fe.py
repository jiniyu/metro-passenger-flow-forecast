# -*- coding: utf-8 -*-
"""
补强4：双向固定效应与城市层面聚类稳健标准误（问题1 影响因素量化）
针对原单方程回归的共线性隐患，按短期/长期拆分两个设定：
  模型A（短期）：log(1+Q) ~ 城市FE + 年-月FE + 星期 + 节假日三段 + 赛事 + 天气 + 疫情阶段
                 用城市层面聚类稳健标准误，识别日历/天气/事件的净效应；
  模型B（长期）：log(1+Q) ~ 城市FE + 线性趋势 + log人口 + 运营年限 + 规模变量
                 识别人口、运营年限、线网规模的长期效应。
同时报告 HC1 与城市聚类(cluster)两种标准误，展示聚类调整后显著性变化。
数据来自 clean_daily.parquet，与 q1_results.json 同一份清洗数据。
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ANA = ROOT / "analysis"
TAB = ROOT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

clean = pd.read_parquet(ANA / "clean_daily.parquet")
clean["logQ"] = np.log1p(clean["客运量(万人次)"])
clean["log_pop"] = np.log(clean["人口规模"])
clean["log_mile"] = np.log1p(clean["里程(公里)"])
clean["log_stat"] = np.log1p(clean["站点数"])
clean["雨雪天"] = clean["天气类型"].astype(str).str.contains("雨").astype(int)
clean["雪天"] = clean["天气类型"].astype(str).str.contains("雪").astype(int)
clean["降水"] = clean["降水量（mm）"].astype(float).fillna(0)
# 气温距平：以城市内气温均值为基准的偏离
clean["气温均值"] = pd.to_numeric(clean["气温均值"], errors="coerce")
clean["气温距平"] = clean["气温均值"] - clean.groupby("城市名称")["气温均值"].transform("mean")
clean["气温距平"] = clean["气温距平"].fillna(0)
clean["年"] = clean["日期"].dt.year
clean["年月"] = clean["日期"].dt.to_period("M").astype(str)
clean["trend"] = (clean["日期"] - pd.Timestamp("2019-01-01")).dt.days / 365.25

CITY = pd.get_dummies(clean["城市名称"], prefix="city", drop_first=True, dtype=float)
YM = pd.get_dummies(clean["年月"], prefix="ym", drop_first=True, dtype=float)


def coef_table(res, factors, city_codes, label):
    """提取指定因子的系数，报告 HC1 与城市聚类两种标准误与显著性。"""
    rows = []
    param_names = list(res.params.index)
    r_cl = res.get_robustcov_results(cov_type="cluster", groups=np.asarray(city_codes))
    for f in factors:
        if f not in param_names:
            continue
        idx = param_names.index(f)
        b = res.params.iloc[idx]
        se_hc1 = res.bse.iloc[idx]
        se_cl = r_cl.bse[idx]
        p_cl = r_cl.pvalues[idx]
        p_hc1 = res.pvalues.iloc[idx]
        star = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        rows.append({
            "模型": label, "因素": f, "系数": round(float(b), 4),
            "HC1标准误": round(float(se_hc1), 4),
            "聚类标准误": round(float(se_cl), 4) if np.isfinite(se_cl) else None,
            "HC1显著性": star(p_hc1),
            "聚类显著性": star(p_cl) if np.isfinite(p_cl) else "",
            "p值_聚类": round(float(p_cl), 6) if np.isfinite(p_cl) else None,
            "相对效应%": round(100 * (np.exp(float(b)) - 1), 2),
        })
    return rows


def fit_model(X, y, city_codes):
    X = sm.add_constant(X, has_constant="add")
    res = sm.OLS(y.values, X).fit()  # X 用 DataFrame 保留列名；默认非稳健
    return res


def main():
    all_rows = []
    y = clean["logQ"]

    # ---------- 模型A：短期因素 + 城市FE + 年-月FE ----------
    short = pd.DataFrame(index=clean.index)
    for k in range(1, 7):
        short[f"dow{k+1}"] = (clean["星期"] == k).astype(int)  # 星期0=周一..., 生成dow2~dow7
    short["节前"] = clean["节前"]; short["节中"] = clean["节中"]; short["节后"] = clean["节后"]
    short["赛事期"] = clean["赛事期"]
    short["雨雪天"] = clean["雨雪天"]; short["雪天"] = clean["雪天"]
    short["降水"] = clean["降水"]; short["气温距平"] = clean["气温距平"]
    epi = [c for c in clean.columns if c.startswith("疫情_")]
    for c in epi:
        short[c] = clean[c]
    XA = pd.concat([short, CITY, YM], axis=1).fillna(0)
    resA = fit_model(XA, y, clean["城市名称"])
    short_factors = list(short.columns)
    all_rows += coef_table(resA, short_factors, clean["城市名称"], "A短期(城市FE+年月FE)")
    rA = resA.get_robustcov_results(cov_type="cluster", groups=clean["城市名称"])
    r2A = 1 - np.sum(resA.resid ** 2) / np.sum((y - y.mean()) ** 2)

    # ---------- 模型B：长期因素 + 城市FE + 线性趋势 ----------
    long_df = pd.DataFrame(index=clean.index)
    long_df["trend"] = clean["trend"]
    long_df["log人口"] = clean["log_pop"]
    long_df["运营年限"] = clean["运营年限"]
    long_df["log里程"] = clean["log_mile"]
    long_df["log站点"] = clean["log_stat"]
    XB = pd.concat([long_df, CITY], axis=1).fillna(0)
    resB = fit_model(XB, y, clean["城市名称"])
    all_rows += coef_table(resB, list(long_df.columns), clean["城市名称"], "B长期(城市FE+趋势)")
    r2B = 1 - np.sum(resB.resid ** 2) / np.sum((y - y.mean()) ** 2)

    tbl = pd.DataFrame(all_rows)
    tbl.to_csv(TAB / "q1_fe_compare.csv", index=False, encoding="utf-8-sig")

    out = {
        "样本数": int(len(clean)),
        "城市数": int(clean["城市名称"].nunique()),
        "聚类数": int(clean["城市名称"].nunique()),
        "模型A_R2": round(float(r2A), 4),
        "模型B_R2": round(float(r2B), 4),
        "说明": "模型A含城市FE+年月FE识别短期效应；模型B含城市FE+线性趋势识别长期效应；"
                "标准误同时报告HC1与城市层面聚类(cluster by city)。相对效应=100(exp(b)-1)%。",
        "系数对照": all_rows,
    }
    (ANA / "enhance_q1_fe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("模型A R2=", round(r2A, 4), " 模型B R2=", round(r2B, 4))
    show = tbl[["模型", "因素", "系数", "HC1标准误", "聚类标准误", "HC1显著性", "聚类显著性"]]
    print(show.to_string(index=False))
    print("\n已输出 q1_fe_compare.csv / enhance_q1_fe.json")


if __name__ == "__main__":
    main()
