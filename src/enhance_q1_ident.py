# -*- coding: utf-8 -*-
"""
问题1 回归可识别性修正（评审P0）
原设定：log(1+Q) ~ 城市FE + 线性趋势t + 运营年限A + ...
由于 A_it = t - T_i（T_i 为城市始运营时间，城市内常数），
alpha_i + beta*t + eta*A_it = (alpha_i - eta*T_i) + (beta+eta)*t，
三者完全共线，运营年限系数不可独立识别。

修正为三模型分工（均报告城市层面聚类稳健标准误）：
  模型A（短期因素）：城市FE + 年月FE + 星期 + 节假日三段 + 赛事 + 天气
       —— 疫情阶段哑变量与年月FE完全共线（同日各城取值一致），予以剔除并说明；
  模型B（运营阶段）：城市FE + 年月FE + 运营阶段哑变量(0-3年基准, 4-10年, >10年)
       —— 用非线性阶段变量替代线性年限，避免与趋势/FE的精确共线；
  模型C（截面规模）：24城均值 log(Q) ~ log人口 + log里程（截面关联，非因果）。
另设对照模型D复现原设定，验证其共线性。
数据：clean_daily.parquet（与正文同一份清洗数据）。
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
clean["雨雪天"] = clean["天气类型"].astype(str).str.contains("雨").astype(int)
clean["雪天"] = clean["天气类型"].astype(str).str.contains("雪").astype(int)
clean["降水"] = clean["降水量（mm）"].astype(float).fillna(0)
clean["气温均值"] = pd.to_numeric(clean["气温均值"], errors="coerce")
clean["气温距平"] = (clean["气温均值"] - clean.groupby("城市名称")["气温均值"].transform("mean")).fillna(0)
clean["年月"] = clean["日期"].dt.to_period("M").astype(str)
clean["trend"] = (clean["日期"] - pd.Timestamp("2019-01-01")).dt.days / 365.25

# 运营阶段：0-3年(培育初期, 基准) / 4-10年(成网中期) / >10年(成熟期)
clean["阶段_4_10年"] = ((clean["运营年限"] > 3) & (clean["运营年限"] <= 10)).astype(int)
clean["阶段_10年以上"] = (clean["运营年限"] > 10).astype(int)

CITY = pd.get_dummies(clean["城市名称"], prefix="city", drop_first=True, dtype=float)
YM = pd.get_dummies(clean["年月"], prefix="ym", drop_first=True, dtype=float)

star = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


def extract(res, factors, label, city_codes):
    names = list(res.params.index)
    r_cl = res.get_robustcov_results(cov_type="cluster", groups=np.asarray(city_codes))
    rows = []
    for f in factors:
        if f not in names:
            rows.append({"模型": label, "因素": f, "系数": None, "聚类标准误": None,
                         "聚类显著性": "共线剔除", "相对效应%": None})
            continue
        i = names.index(f)
        b = res.params.iloc[i]
        rows.append({
            "模型": label, "因素": f, "系数": round(float(b), 4),
            "聚类标准误": round(float(r_cl.bse[i]), 4),
            "聚类显著性": star(r_cl.pvalues[i]),
            "p值_聚类": round(float(r_cl.pvalues[i]), 6),
            "相对效应%": round(100 * (np.exp(float(b)) - 1), 2),
        })
    return rows


def fit(X, y):
    return sm.OLS(y.values, sm.add_constant(X, has_constant="add")).fit()


def main():
    y = clean["logQ"]
    out_rows = []

    # ---------- 模型A：短期因素 ----------
    A = pd.DataFrame(index=clean.index)
    for k in range(1, 7):
        A[f"dow{k+1}"] = (clean["星期"] == k).astype(int)
    A["节前"] = clean["节前"]; A["节中"] = clean["节中"]; A["节后"] = clean["节后"]
    A["赛事期"] = clean["赛事期"]
    A["雨雪天"] = clean["雨雪天"]; A["雪天"] = clean["雪天"]
    A["降水"] = clean["降水"]; A["气温距平"] = clean["气温距平"]
    XA = pd.concat([A, CITY, YM], axis=1).fillna(0)
    resA = fit(XA, y)
    r2A = 1 - resA.ssr / np.sum((y - y.mean()) ** 2)
    out_rows += extract(resA, list(A.columns), "A短期", clean["城市名称"])

    # ---------- 模型B：运营阶段 ----------
    B = pd.DataFrame(index=clean.index)
    B["阶段_4_10年"] = clean["阶段_4_10年"]
    B["阶段_10年以上"] = clean["阶段_10年以上"]
    XB = pd.concat([B, CITY, YM], axis=1).fillna(0)
    resB = fit(XB, y)
    r2B = 1 - resB.ssr / np.sum((y - y.mean()) ** 2)
    out_rows += extract(resB, list(B.columns), "B阶段", clean["城市名称"])

    # ---------- 模型C：截面规模关联 ----------
    cm = clean.groupby("城市名称").agg(
        logQ=("logQ", "mean"), log人口=("log_pop", "mean"), log里程=("log_mile", "mean"),
        平均客运量=("客运量(万人次)", "mean"), 人口=("人口规模", "mean"), 里程=("里程(公里)", "mean"),
    ).reset_index()
    XC = sm.add_constant(cm[["log人口", "log里程"]])
    resC = sm.OLS(cm["logQ"].values, XC).fit(cov_type="HC3")
    for f in ["log人口", "log里程"]:
        i = list(resC.params.index).index(f)
        b = resC.params.iloc[i]
        out_rows.append({
            "模型": "C截面", "因素": f, "系数": round(float(b), 4),
            "聚类标准误": round(float(resC.bse.iloc[i]), 4),
            "聚类显著性": star(resC.pvalues.iloc[i]),
            "p值_聚类": round(float(resC.pvalues.iloc[i]), 6),
            "相对效应%": None,  # 弹性系数, 直接解释
        })
    r2C = resC.rsquared

    # ---------- 对照模型D：原共线设定 ----------
    D = pd.DataFrame(index=clean.index)
    D["trend"] = clean["trend"]; D["运营年限"] = clean["运营年限"]; D["log人口"] = clean["log_pop"]
    XD = pd.concat([D, CITY], axis=1).fillna(0)
    resD = fit(XD, y)
    r2D = 1 - resD.ssr / np.sum((y - y.mean()) ** 2)
    out_rows += extract(resD, list(D.columns), "D对照(原设定)", clean["城市名称"])
    # 验证精确共线关系：resid of 运营年限 ~ trend + 城市FE
    aux = sm.OLS(clean["运营年限"].values,
                 sm.add_constant(pd.concat([clean[["trend"]], CITY], axis=1))).fit()
    aux_r2 = aux.rsquared

    tbl = pd.DataFrame(out_rows)
    tbl.to_csv(TAB / "q1_ident.csv", index=False, encoding="utf-8-sig")

    # 阶段描述统计：各城市跨阶段客流变化（支撑模型B解释）
    stage_desc = (clean.assign(阶段=np.select(
        [clean["运营年限"] <= 3, clean["运营年限"] <= 10], ["0-3年", "4-10年"], default=">10年"))
        .groupby("阶段")["客运量(万人次)"].agg(["mean", "median", "count"]).round(2))

    out = {
        "样本数": int(len(clean)), "城市数": int(clean["城市名称"].nunique()),
        "模型A_R2": round(float(r2A), 4), "模型B_R2": round(float(r2B), 4),
        "模型C_R2": round(float(r2C), 4), "模型D_R2": round(float(r2D), 4),
        "共线性验证_运营年限对趋势与城市FE回归R2": round(float(aux_r2), 6),
        "阶段描述统计": stage_desc.reset_index().to_dict("records"),
        "系数对照": out_rows,
        "说明": "模型A剔除与年月FE完全共线的疫情哑变量；模型B用阶段哑变量替代线性运营年限；"
               "模型C为24城截面关联；模型D复现原设定以演示共线性。标准误均为城市聚类稳健(模型C为HC3)。",
    }
    (ANA / "enhance_q1_ident.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"模型A R2={r2A:.4f}  模型B R2={r2B:.4f}  模型C R2={r2C:.4f}  模型D R2={r2D:.4f}")
    print(f"共线性验证: 运营年限 ~ trend + 城市FE 的 R2 = {aux_r2:.6f}")
    print(tbl.to_string(index=False))
    print("\n阶段描述统计:")
    print(stage_desc.to_string())
    print("\n已输出 tables/q1_ident.csv / analysis/enhance_q1_ident.json")


if __name__ == "__main__":
    main()
