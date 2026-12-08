#!/usr/bin/env python3
"""Q1 分析：Q1-2 分布/趋势/断点/日类型/城市分类 + Q1-3 七类因素量化。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import common as cm

# 中文字体
def set_cjk():
    for f in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc", "/Library/Fonts/Arial Unicode.ttf"]:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            name = font_manager.FontProperties(fname=f).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

set_cjk()

def main():
    df = pd.read_parquet(cm.ANALYSIS / "clean_daily.parquet")
    q1 = {}

    # ========== Q1-2a 分布形态（全样本与分城） ==========
    def dist_stats(s):
        return {
            "均值": round(float(s.mean()), 1), "标准差": round(float(s.std()), 1),
            "偏度": round(float(s.skew()), 3), "峰度": round(float(s.kurt()), 3),
            "P5": round(float(s.quantile(.05)), 1), "P25": round(float(s.quantile(.25)), 1),
            "P50": round(float(s.quantile(.5)), 1), "P75": round(float(s.quantile(.75)), 1),
            "P95": round(float(s.quantile(.95)), 1),
            "最大值": round(float(s.max()), 1), "CV": round(float(s.std()/s.mean()), 3),
        }
    q1["全样本分布"] = dist_stats(df["客运量(万人次)"])
    city_dist = df.groupby("城市名称")["客运量(万人次)"].apply(dist_stats).unstack().reset_index()
    cm.save_csv(city_dist, "q1_dist_by_city.csv")
    q1["分城分布"] = city_dist.to_dict("records")

    # ========== Q1-2b 趋势图 + 月度重采样 ==========
    daily_mean = df.groupby("日期")["客运量(万人次)"].mean()
    monthly = df.set_index("日期").groupby("城市名称")["客运量(万人次)"].resample("MS").mean().reset_index()
    # 全国合计日客运量
    total_daily = df.groupby("日期")["客运量(万人次)"].sum()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(total_daily.index, total_daily.values / 100, lw=0.8, color="#2b6cb0")
    ax.set_title("24 城轨道交通合计日客运量趋势（2019-01—2026-10）")
    ax.set_xlabel("日期"); ax.set_ylabel("合计客运量（百万人次/日）")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_trend.png", dpi=300); plt.close(fig)
    q1["合计日客运量"] = {"首日": round(float(total_daily.iloc[0]),1), "末日": round(float(total_daily.iloc[-1]),1),
                      "峰值": round(float(total_daily.max()),1), "峰值日期": str(total_daily.idxmax().date())}

    # ========== Q1-2c 季节性（月度均值，按年-月） ==========
    df["月份"] = df["日期"].dt.month
    df["年份"] = df["日期"].dt.year
    seas = df.groupby("月份")["客运量(万人次)"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(seas.index, seas.values, color="#3182ce", alpha=.85)
    ax.set_title("平均日客运量的月度季节性（2019—2026）")
    ax.set_xlabel("月份"); ax.set_ylabel("平均日客运量（万人次）")
    ax.set_xticks(range(1,13)); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_seasonality.png", dpi=300); plt.close(fig)
    q1["季节性"] = {str(k): round(float(v),1) for k,v in seas.items()}

    # ========== Q1-2d 结构性断点（CUSUM，基于月度合计标准化距平） ==========
    mmean = monthly.groupby("日期")["客运量(万人次)"].sum()  # 各城月均之和
    # STL 长期趋势
    from statsmodels.tsa.seasonal import STL
    stl = STL(mmean, period=12, robust=True).fit()
    trend = pd.Series(stl.trend, index=mmean.index)
    resid = pd.Series(stl.resid, index=mmean.index)
    # CUSUM 标准化
    cs = resid.cumsum() / (resid.std() * np.sqrt(len(resid)))
    # 滑动窗口前后均值差（窗口6月）检测均值突变
    window = 6
    prev_mean = trend.shift(window).rolling(window, min_periods=3).mean()
    next_mean = trend.shift(-window).rolling(window, min_periods=3).mean()
    jump = (next_mean - prev_mean).abs()
    cand = jump.nlargest(10).index
    breaks = []
    for d in sorted(cand):
        if pd.notna(jump.loc[d]) and all(abs((d - x).days) > 90 for x in breaks):
            breaks.append(d)
    event_map = {"2020-01": "新冠疫情爆发/停工停运", "2020-02": "新冠疫情爆发/停工停运", "2020-03": "疫情冲击",
                 "2020-04": "疫情客流低位运行", "2021-09": "开学与线网扩张", "2022-03": "奥密克戎疫情管控",
                 "2022-04": "上海等地疫情管控", "2022-11": "防控二十条优化", "2022-12": "防控政策优化/新十条",
                 "2023-01": "乙类乙管/客流回升"}
    blist = []
    for d in breaks:
        key = d.strftime("%Y-%m")
        blist.append({"月份": key, "可能成因": event_map.get(key, "需结合事件核查"),
                      "均值跳变": round(float(jump.loc[d]), 1)})
    q1["结构断点"] = blist
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(mmean.index, mmean.values, label="月度合计", lw=1, color="#2b6cb0")
    axes[0].plot(trend.index, trend.values, label="长期趋势(STL)", lw=2, color="#e53e3e")
    axes[0].set_ylabel("月均客运量合计（万人次）"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(cs.index, cs.values, color="#805ad5", lw=1)
    for d in breaks:
        axes[1].axvline(d, color="gray", ls="--", lw=.8)
    axes[1].set_ylabel("CUSUM 统计量"); axes[1].grid(alpha=.3)
    axes[0].set_title("月度合计客运量趋势、长期趋势与结构断点")
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_breakpoints.png", dpi=300); plt.close(fig)

    # ========== Q1-2e 工作日/周末/节假日差异（Kruskal-Wallis） ==========
    groups = [g["客运量(万人次)"].values for _, g in df.groupby("日类型")]
    kw_h, kw_p = stats.kruskal(*groups)
    daytype = df.groupby("日类型")["客运量(万人次)"].agg(["mean","median","std","count"]).round(1).reset_index()
    daytype["名称"] = daytype["日类型"].map({0:"工作日", 1:"周末", 2:"法定节假日"})
    cm.save_csv(daytype, "q1_daytype.csv")
    q1["日类型差异"] = {"Kruskal_H": round(float(kw_h),1), "p值": float(f"{kw_p:.3e}"),
                    "统计": daytype.to_dict("records")}
    # 分箱分布图
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for t, name, color in [(0,"工作日","#3182ce"),(1,"周末","#ed8936"),(2,"法定节假日","#38a169")]:
        ax.hist(np.log1p(df.loc[df["日类型"]==t, "客运量(万人次)"]), bins=60, alpha=.45, density=True, label=name, color=color)
    ax.set_title("不同日类型日客运量分布（对数横轴）")
    ax.set_xlabel("log(1+客运量)"); ax.set_ylabel("密度"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_daytype_dist.png", dpi=300); plt.close(fig)

    # ========== Q1-2f 城市规模-波动二维分类 ==========
    cagg = df.groupby("城市名称")["客运量(万人次)"].agg(均值="mean", 标准差="std").reset_index()
    cagg["CV"] = cagg["标准差"]/cagg["均值"]
    med_q, med_cv = cagg["均值"].median(), cagg["CV"].median()
    def cls(r):
        hi_q = r["均值"] >= med_q; hi_cv = r["CV"] >= med_cv
        if hi_q and not hi_cv: return "高客流-低波动"
        if not hi_q and hi_cv: return "低客流-高波动"
        if hi_q and hi_cv: return "高客流-高波动"
        return "低客流-低波动"
    cagg["类型"] = cagg.apply(cls, axis=1)
    cm.save_csv(cagg.round(2), "q1_city_class.csv")
    q1["城市规模波动分类"] = cagg.round(3).to_dict("records")
    q1["分类中位数"] = {"客流量中位数": round(float(med_q),1), "CV中位数": round(float(med_cv),3)}
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"高客流-低波动":"#2b6cb0","低客流-高波动":"#e53e3e","高客流-高波动":"#ed8936","低客流-低波动":"#a0aec0"}
    for t, sub in cagg.groupby("类型"):
        ax.scatter(sub["均值"], sub["CV"], s=70, label=t, color=colors[t], alpha=.85)
    for _, r in cagg.iterrows():
        ax.annotate(r["城市名称"], (r["均值"], r["CV"]), fontsize=8, xytext=(3,3), textcoords="offset points")
    ax.axhline(med_cv, color="gray", ls="--", lw=.8); ax.axvline(med_q, color="gray", ls="--", lw=.8)
    ax.set_xlabel("平均日客运量（万人次）"); ax.set_ylabel("变异系数 CV")
    ax.set_title("24 城规模—波动二维分类"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_city_scatter.png", dpi=300); plt.close(fig)

    # ========== Q1-3 七类因素影响量化：城市固定效应面板回归 ==========
    model_df = df[df["日期"] <= "2026-10-31"].copy()
    model_df["logQ"] = np.log(model_df["客运量(万人次)"])
    model_df["趋势t"] = (model_df["日期"] - pd.Timestamp("2019-01-01")).dt.days / 365.25
    # 天气哑变量
    model_df["雨雪天"] = model_df["天气类型"].isin(["雨","雪"]).astype(int)
    model_df["雪天"] = (model_df["天气类型"]=="雪").astype(int)
    # 降温：以同城气温均值的标准化距平
    model_df["气温距平"] = model_df.groupby("城市名称")["气温均值"].transform(lambda s: (s - s.mean())/(s.std()+1e-9))
    # 疫情主阶段（合并）：以“后疫情”为基线
    epi_cols = [c for c in model_df.columns if c.startswith("疫情_") and c != "疫情_后疫情"]
    model_df["log人口"] = np.log(model_df["人口规模"])
    # 全样本 OLS（6.7 万行），HC1 稳健标准误
    # 注意：去掉“是否节假日”（与节中重复）、去掉全局趋势t（与运营年限+城市固定效应共线）
    f = "logQ ~ C(城市名称) + 星期 + 节前 + 节中 + 节后 + 赛事期 + 雨雪天 + 雪天 + 气温距平 + 天气降水 + " + " + ".join(epi_cols) + " + 运营年限 + log人口"
    print("FITTING OLS...", flush=True)
    mod = smf.ols(f, data=model_df).fit(cov_type="HC1")
    keep = ["星期","节前","节中","节后","赛事期","雨雪天","雪天","气温距平","天气降水","运营年限","log人口"] + epi_cols
    rows = []
    for term in keep:
        if term in mod.params.index:
            rows.append({"因素": term, "系数": round(float(mod.params[term]),4),
                         "标准误": round(float(mod.bse[term]),4),
                         "t值": round(float(mod.tvalues[term]),2),
                         "p值": float(f"{mod.pvalues[term]:.3g}"),
                         "显著": "***" if mod.pvalues[term]<.01 else "**" if mod.pvalues[term]<.05 else "*" if mod.pvalues[term]<.1 else ""})
    coef = pd.DataFrame(rows)
    cm.save_csv(coef, "q1_regression.csv")
    q1["回归"] = {"R2": round(float(mod.rsquared),4), "调整R2": round(float(mod.rsquared_adj),4),
               "样本数": int(mod.nobs), "系数": coef.to_dict("records"),
               "可识别性说明": "本方程为初版HC1估计。运营年限A_it=(t-T_i)与城市固定效应、共同时间趋势精确共线，"
                          "其系数不可解释为年限的因果效应；疫情阶段哑变量亦与年月固定效应共线。"
                          "修订后的可识别模型(短期/阶段/截面三设定+城市聚类稳健标准误)见 enhance_q1_ident.py 与 q1_ident.csv。"}
    # 效应可视化（百分比 = (exp(c)-1)*100）
    coef2 = coef[coef["因素"].isin(["节前","节中","节后","赛事期","雨雪天","雪天","气温距平","疫情_爆发期","疫情_常态化防控","疫情_奥密克戎广泛","疫情_防控优化"])].copy()
    coef2["效应%"] = ((np.exp(coef2["系数"])-1)*100).round(1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors2 = ["#38a169" if v>0 else "#e53e3e" for v in coef2["效应%"]]
    ax.barh(coef2["因素"], coef2["效应%"], color=colors2, alpha=.85)
    ax.axvline(0, color="black", lw=.8)
    ax.set_title("主要因素对日客运量的效应（相对基线 %，控制城市固定效应）")
    ax.set_xlabel("效应 (%)"); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q1_effects.png", dpi=300); plt.close(fig)

    cm.save_json(q1, "q1_results.json")
    print("Q1 DONE. R2=", round(mod.rsquared,4), "breaks=", len(blist), "anomalies in diag", flush=True)

if __name__ == "__main__":
    main()
