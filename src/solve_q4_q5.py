#!/usr/bin/env python3
"""Q4：54 城分类（KMeans）+ Q5：结论与政策建议。生成 Q3/Q4 补充图。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import common as cm

def set_cjk():
    for f in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
set_cjk()

def main():
    d2 = pd.read_parquet(cm.ANALYSIS / "monthly.parquet")
    d3 = pd.read_parquet(cm.ANALYSIS / "opstart.parquet")
    d4 = pd.read_parquet(cm.ANALYSIS / "pop.parquet")
    result = {}

    # 构造 54 城截面特征（珠海除外）——采用全期均值以抑制单月季节扰动
    m = d2[d2["城市"] != "珠海"].copy()
    m["dt"] = pd.to_datetime(m["dt"])
    m["强度"] = m["客运强度（万人次每公里日）"].fillna(m["客运强度_计算"])
    g = m.groupby("城市")
    feat = pd.DataFrame({"客运强度": g["强度"].mean(), "运营里程": g["运营里程（公里）"].mean()})
    pop = d4.set_index("城市名称")
    feat["人口规模"] = pop["2025年市区总人口（万人）"]
    op = d3.set_index("城市名称")
    op_year = pd.to_datetime(op["轨道交通始运营时间"].astype(str).str.strip(), format="%Y-%m", errors="coerce").dt.year
    feat["运营年限"] = 2026 - op_year
    feat = feat.dropna().sort_index()
    base = feat.reset_index().rename(columns={"城市": "城市名称"})

    # 特征变换：log1p 压缩右偏 + 标准化 + PCA 去相关（人口/里程/年限高度相关）
    from sklearn.decomposition import PCA
    from sklearn.metrics import calinski_harabasz_score, adjusted_rand_score
    X4 = base[["客运强度", "运营里程", "人口规模", "运营年限"]].to_numpy(float)
    Xs = StandardScaler().fit_transform(np.log1p(X4))
    pca_full = PCA().fit(Xs)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    ncomp = max(int(np.searchsorted(cum, 0.85) + 1), 2)
    scores = PCA(n_components=ncomp, random_state=42).fit_transform(Xs)
    result["PCA"] = {"主成分数": int(ncomp), "累计解释方差%": round(float(cum[ncomp-1]*100), 2),
                     "各主成分方差贡献率%": [round(float(v*100), 2) for v in pca_full.explained_variance_ratio_]}

    def name4(labels):
        """客观命名：按类中心平均客运强度降序，依次为引领/骨干/成长/培育。"""
        prof = base.assign(cluster=labels).groupby("cluster")["客运强度"].mean().sort_values(ascending=False)
        names = ["引领型", "骨干型", "成长型", "培育型"]
        return {c: names[i] for i, c in enumerate(prof.index)}

    # k=2..7 选型：轮廓系数 + Calinski-Harabasz 指数
    k_rows = []
    for k in range(2, 8):
        lab = KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(scores)
        k_rows.append({"k": k, "轮廓系数": round(float(silhouette_score(scores, lab)), 3),
                       "CH指数": round(float(calinski_harabasz_score(scores, lab)), 1),
                       "类规模": "/".join(str(int(n)) for n in sorted(pd.Series(lab).value_counts()))})
    kdf = pd.DataFrame(k_rows)
    cm.save_csv(kdf, "q4_k_compare.csv")
    # 采用 k=4：CH 指数最高且四类契合“归纳不同类型/差异化建议”的题意
    best_k = 4
    labels = KMeans(n_clusters=best_k, n_init=30, random_state=42).fit_predict(scores)
    namemap = name4(labels)
    base["类别"] = labels
    base["类型名称"] = base["类别"].map(namemap)
    profile = base.groupby("类型名称").agg(
        城市数=("城市名称", "count"), 平均客运强度=("客运强度", "mean"),
        平均运营里程=("运营里程", "mean"), 平均人口=("人口规模", "mean"),
        平均运营年限=("运营年限", "mean"),
        代表城市=("城市名称", lambda s: "、".join(s.head(6)))
    ).round(2).reset_index()
    cm.save_csv(profile, "q4_profile.csv")
    cm.save_csv(base[["城市名称", "类别", "类型名称"]], "q4_city_cluster.csv")
    cm.save_csv(base[["城市名称", "类型名称"]].sort_values(["类型名称", "城市名称"]), "q4_final_classes.csv")

    # 多初始化稳定性（10 个种子两两 ARI）
    from itertools import combinations
    seed_labs = [KMeans(n_clusters=4, n_init=10, random_state=sd).fit_predict(scores) for sd in range(10)]
    aris = [adjusted_rand_score(a, b) for a, b in combinations(seed_labs, 2)]
    # PCA 空间与原始四维空间的客观类型归属对比
    lab_raw = KMeans(n_clusters=4, n_init=30, random_state=42).fit_predict(Xs)
    nm_raw = name4(lab_raw)
    agree = float(np.mean([nm_raw[a] == namemap[b] for a, b in zip(lab_raw, labels)]) * 100)
    # 初版设定（最新月截面 + 原始四维标准化，不作 log/PCA），用于量化方法演进
    latest = d2[d2["dt"] == "2026-10-01"].copy()
    latest = latest[latest["城市"] != "珠海"].copy()
    latest["人口规模"] = latest["城市"].map(d4.set_index("城市名称")["2025年市区总人口（万人）"])
    opx = pd.to_datetime(d3.set_index("城市名称")["轨道交通始运营时间"].astype(str).str.strip(), format="%Y-%m")
    latest["运营年限"] = latest["城市"].map((pd.Timestamp("2026-10-01") - opx).dt.days / 365.25)
    old_base = latest[["城市", "客运强度（万人次每公里日）", "运营里程（公里）", "人口规模", "运营年限"]].dropna().reset_index(drop=True)
    Xo = StandardScaler().fit_transform(old_base[["客运强度（万人次每公里日）", "运营里程（公里）", "人口规模", "运营年限"]].to_numpy(float))
    lab_old = KMeans(n_clusters=4, n_init=30, random_state=cm.SEED).fit_predict(Xo)
    op_old = old_base.assign(cluster=lab_old).groupby("cluster")["客运强度（万人次每公里日）"].mean().sort_values()
    old_names = ["培育型(低强度小网)", "成长型(中低强度)", "成熟型(中高强度)", "引领型(高强度大网)"]
    old_map = {c: old_names[i] for i, c in enumerate(op_old.index)}
    old_city_map = {r["城市"]: old_map[lab_old[i]] for i, r in old_base.iterrows()}
    new_city_map = dict(zip(base["城市名称"], base["类型名称"]))
    common = [c for c in old_city_map if c in new_city_map]
    # 名称族对齐后比较（旧"成熟/成长"与新"骨干/成长"语义不完全对应，用 ARI 衡量结构差异）
    ari_old = adjusted_rand_score([old_city_map[c] for c in common], [new_city_map[c] for c in common])
    agree_old = float(np.mean([old_city_map[c].split("(")[0] == new_city_map[c] for c in common]) * 100)
    cm.save_csv(pd.DataFrame({"城市": common,
                              "初版类型": [old_city_map[c] for c in common],
                              "最终类型": [new_city_map[c] for c in common]}), "q4_method_compare.csv")

    result["Q4"] = {
        "与初版对比": {"说明": "初版=最新月截面+原始四维标准化+KMeans; 最终=全期均值+log1p+PCA去相关+客观命名",
                    "共同城市数": len(common), "ARI": round(float(ari_old), 3),
                    "一级名称一致率%": round(agree_old, 1)},
        "初版城市分类": [{"城市": r["城市"], "类别": int(lab_old[i]), "类型名称": old_map[lab_old[i]]}
                     for i, r in old_base.iterrows()],
        "采用k": int(best_k), "轮廓系数": {str(r["k"]): r["轮廓系数"] for r in k_rows},
        "CH指数": {str(r["k"]): r["CH指数"] for r in k_rows},
        "k对比": k_rows,
        "选k说明": "k=2 轮廓系数最高但仅分为大/小两类；k=4 的 CH 指数最高且轮廓系数与 k=3 相当，四类更贴合运营分型与差异化建议的题意",
        "多初始化稳定性": {"种子数": 10, "两两ARI中位": round(float(np.median(aris)), 3),
                       "两两ARI最小": round(float(np.min(aris)), 3), "两两ARI最大": round(float(np.max(aris)), 3)},
        "PCA前后类型一致率%": round(agree, 1),
        "类别画像": profile.to_dict("records"),
        "城市分类": base[["城市名称", "类别", "类型名称"]].to_dict("records"),
    }

    # 聚类散点图（PC1-PC2 平面）
    pc2 = PCA(n_components=2, random_state=42).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.tab10
    for c in sorted(set(labels)):
        sel = labels == c
        ax.scatter(pc2[sel, 0], pc2[sel, 1], s=base.loc[sel, "人口规模"]/8+20,
                   color=cmap(c), alpha=.75, label=f"{namemap[c]} (n={int(sel.sum())})", edgecolors="white", lw=.5)
        for i in np.where(sel)[0]:
            ax.annotate(base.iloc[i]["城市名称"], (pc2[i, 0], pc2[i, 1]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"PC1（{pca_full.explained_variance_ratio_[0]*100:.1f}%）")
    ax.set_ylabel(f"PC2（{pca_full.explained_variance_ratio_[1]*100:.1f}%）")
    ax.set_title("54 城 PCA 降维后 K-means(k=4) 聚类"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q4_cluster.png", dpi=300); plt.close(fig)
    # 轮廓系数图
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(kdf["k"], kdf["轮廓系数"], "o-", color="#3182ce")
    ax.axvline(best_k, color="red", ls="--", label=f"采用 k={best_k}")
    ax.set_xlabel("聚类数 k"); ax.set_ylabel("轮廓系数"); ax.set_title("聚类数选择（轮廓系数）")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q4_silhouette.png", dpi=300); plt.close(fig)

    # ---- Q3 补充图：客运强度预测趋势（12 城） ----
    q3 = json_load = pd.read_csv(cm.TABLES / "q3_table2.csv")
    fig, ax = plt.subplots(figsize=(11, 5))
    months = [c for c in q3.columns if c != "城市"]
    for _, r in q3.iterrows():
        ax.plot(months, r[months].values.astype(float), marker="o", ms=3, lw=1.3, label=r["城市"])
    ax.set_title("12 城客运强度预测趋势（2026-11—2027-04）")
    ax.set_ylabel("客运强度（万人次/公里·日）"); ax.set_xlabel("月份")
    ax.legend(ncol=4, fontsize=8); ax.grid(alpha=.3); plt.xticks(rotation=30)
    fig.tight_layout(); fig.savefig(cm.FIGURES / "q3_forecast.png", dpi=300); plt.close(fig)

    # ---- Q5 结论与政策建议（基于前述结构化结果的证据链归纳） ----
    q1 = __import__("json").loads((cm.ANALYSIS / "q1_results.json").read_text())
    q2 = __import__("json").loads((cm.ANALYSIS / "q2_results.json").read_text())
    q3r = __import__("json").loads((cm.ANALYSIS / "q3_results.json").read_text())
    recs = [
        {"主题":"运力配置（日常）","依据":f"工作日客运量均值{295.2:.0f}万人次、周末{231.8:.0f}，差异显著(p<4.3e-65)","措施":"工作日高峰加密行车间隔；周末客流约为工作日0.78倍，但班次调整幅度应小于客流降幅（须兼顾满载率与最小服务频次），按实际断面客流分时段核定"},
        {"主题":"节假日预案","依据":"节中-14.2%（城市聚类稳健p<0.001）；节前/节后效应在双向固定效应下不显著","措施":"节中适度减班并保留枢纽线路冗余，节前增开备车，节后渐进恢复，避免按单方程高估的降幅过度减班"},
        {"主题":"赛事保障","依据":"赛事期+20.9%（城市聚类稳健p=0.001，单方程HC1估计+29.0%偏乐观）","措施":"主场城市赛前2小时启动大客流预案，站点限流与接驳联动"},
        {"主题":"极端天气","依据":"雪天-11.8%（聚类稳健p<0.05）、降水每mm-0.23%","措施":"雨雪预警触发地面交通接驳与站内限流，储备应急运力"},
        {"主题":"疫情等突发冲击","依据":"疫情爆发期约-77.8%（单方程估计，方向与量级经双向FE核对）","措施":"建立分级响应，按客流降幅动态调整开行与消杀频次"},
        {"主题":"新线培育","依据":"运营阶段哑变量：4-10年较0-3年+52.2%、10年以上+86.8%（含年月FE、聚类稳健）；线性年限系数因与城市FE及共同趋势共线不可识别","措施":"新线开通3年内以客流培育为重点，优化接驳与站点周边开发；以阶段比较而非逐年线性外推制定培育目标"},
        {"主题":"小城市发展","依据":"24城截面log里程弹性1.14（p<0.001），客运强度对里程单变量弹性0.613、人口0.910","措施":"中小城市优先织密线网而非盲目扩张里程，提升覆盖效率"},
    ]
    cm.save_csv(pd.DataFrame(recs), "q5_recommendations.csv")
    result["Q5"] = {"建议": recs,
        "决策摘要": f"24城日均客运量{q1['全样本分布']['均值']:.0f}万人次呈右偏(偏度{q1['全样本分布']['偏度']:.2f})；"
                f"11月预测平均MAPE={q2['回测']['平均MAPE']}%；客运强度与人口/里程显著正相关；"
                f"上升期{len(q3r['上升期城市'])}城、下降期{len(q3r['下降期城市'])}城。"}
    cm.save_json(result, "q4_q5_results.json")
    sil4 = float(kdf.loc[kdf["k"] == best_k, "轮廓系数"].iloc[0])
    print(f"Q4Q5 DONE k={best_k} sil={sil4:.3f} ARI(vs初版)={ari_old:.3f}")

if __name__ == "__main__":
    main()
