# -*- coding: utf-8 -*-
"""
补强1：PCA 降维后再聚类（问题4）
在标准化后的四维特征（客运强度、运营里程、人口规模、运营年限）上先做 PCA，
选择累计解释方差达到 85% 的主成分，再在主成分得分上做 K-means(k=4)。
输出：PCA 方差贡献表、新四类画像、新旧聚类交叉对比（ARI）、PCA 散点图。
所有数据来自 B_work2/analysis 下的 parquet 与 q4_q5_results.json。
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

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def build_features():
    """构造 54 城四维特征，与论文 Q4 口径一致：历史均值强度/里程/2025人口/运营年限。"""
    m = pd.read_parquet(ANA / "monthly.parquet").copy()
    m = m[m["城市"] != "珠海"].copy()  # 问题3/4 排除珠海
    m["dt"] = pd.to_datetime(m["dt"])
    # 客运强度：用原始列，缺失时用公式计算列兜底
    m["强度"] = m["客运强度（万人次每公里日）"].fillna(m["客运强度_计算"])
    g = m.groupby("城市")
    feat = pd.DataFrame({
        "客运强度": g["强度"].mean(),
        "运营里程": g["运营里程（公里）"].mean(),
    })
    pop = pd.read_parquet(ANA / "pop.parquet").set_index("城市名称")
    feat["人口规模"] = pop["2025年市区总人口（万人）"]
    op = pd.read_parquet(ANA / "opstart.parquet").set_index("城市名称")
    op_year = pd.to_datetime(op["轨道交通始运营时间"], format="%Y-%m", errors="coerce").dt.year
    feat["运营年限"] = 2026 - op_year
    feat = feat.dropna()
    return feat.sort_index()


def name_clusters(feat, labels):
    """客观命名：按类中心平均客运强度降序，依次为引领/骨干/成长/培育。

    与 solve_q4_q5.py、enhance_q4_v2.py 完全一致，避免"名称与画像矛盾"。
    """
    prof = feat.assign(cluster=labels).groupby("cluster").agg(
        强度=("客运强度", "mean"), 里程=("运营里程", "mean"), n=("客运强度", "size"))
    order = prof["强度"].sort_values(ascending=False).index.tolist()
    names = ["引领型", "骨干型", "成长型", "培育型"]
    return {c: names[i] for i, c in enumerate(order)}, prof


def main():
    feat = build_features()
    X = feat[["客运强度", "运营里程", "人口规模", "运营年限"]].to_numpy(float)
    Xs = StandardScaler().fit_transform(np.log1p(X))

    pca = PCA().fit(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)
    ncomp = int(np.searchsorted(cum, 0.85) + 1)
    ncomp = max(ncomp, 2)  # 至少保留 2 个主成分以便作图
    scores = PCA(n_components=ncomp, random_state=42).fit_transform(Xs)

    # 主成分空间 K-means(k=4)
    km = KMeans(n_clusters=4, n_init=30, random_state=42).fit(scores)
    labels = km.labels_
    name, prof = name_clusters(feat, labels)

    # PCA 方差贡献表
    var = pd.DataFrame({
        "主成分": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
        "特征值": np.round(pca.explained_variance_, 4),
        "方差贡献率%": np.round(pca.explained_variance_ratio_ * 100, 2),
        "累计贡献率%": np.round(cum * 100, 2),
    })
    var.to_csv(TAB / "pca_variance.csv", index=False, encoding="utf-8-sig")

    # 新画像表
    profile_rows = []
    for c in sorted(prof.index):
        sub = feat.assign(cluster=labels).query("cluster == @c")
        profile_rows.append({
            "类别": int(c), "类型名称": name[c], "城市数": int(len(sub)),
            "平均客运强度": round(sub["客运强度"].mean(), 3),
            "平均运营里程": round(sub["运营里程"].mean(), 2),
            "平均人口": round(sub["人口规模"].mean(), 2),
            "平均年限": round(sub["运营年限"].mean(), 2),
            "代表城市": "、".join(sub.index.tolist()[:5]),
        })
    prof_df = pd.DataFrame(profile_rows)
    prof_df.to_csv(TAB / "q4_pca_profile.csv", index=False, encoding="utf-8-sig")

    # 与原 K-means 标签对比
    old = json.loads((ANA / "q4_q5_results.json").read_text(encoding="utf-8"))["Q4"]["初版城市分类"]
    old_map = {r["城市"]: r["类型名称"] for r in old}
    common = [c for c in feat.index if c in old_map]
    new_names = {c: name[labels[feat.index.get_loc(c)]] for c in common}
    ari = adjusted_rand_score([old_map[c] for c in common], [new_names[c] for c in common])
    agree = np.mean([old_map[c] == new_names[c] for c in common]) * 100
    compare = pd.DataFrame({"城市": common, "原Kmeans类型": [old_map[c] for c in common],
                            "PCA+Kmeans类型": [new_names[c] for c in common]})
    compare.to_csv(TAB / "q4_pca_compare.csv", index=False, encoding="utf-8-sig")

    # PCA 散点图（PC1-PC2，按新类着色）
    pc = PCA(n_components=2, random_state=42).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    colors = ["#c0392b", "#2980b9", "#27ae60", "#f39c12"]
    handles = []
    for c in sorted(set(labels)):
        sel = labels == c
        sc = ax.scatter(pc[sel, 0], pc[sel, 1], s=58, alpha=0.82, color=colors[c % 4],
                        edgecolors="white", linewidths=0.6, label=name[c])
        handles.append(sc)
        for i in np.where(sel)[0]:
            ax.annotate(feat.index[i], (pc[i, 0], pc[i, 1]), fontsize=7, alpha=0.75,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"PC1（{pca.explained_variance_ratio_[0]*100:.1f}%）")
    ax.set_ylabel(f"PC2（{pca.explained_variance_ratio_[1]*100:.1f}%）")
    ax.set_title("54 城 PCA 降维后 K-means 聚类（PC1–PC2 平面）")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "q4_pca_cluster.png", dpi=300)
    plt.close(fig)

    out = {
        "选择主成分数": ncomp,
        "累计解释方差%": round(cum[ncomp - 1] * 100, 2),
        "PCA方差贡献": var.to_dict("records"),
        "新四类画像": profile_rows,
        "与原聚类ARI": round(float(ari), 3),
        "与原聚类类型一致率%": round(float(agree), 1),
        "城市PCA聚类": [{"城市": c, "类别": int(labels[feat.index.get_loc(c)]),
                       "类型名称": name[labels[feat.index.get_loc(c)]]} for c in feat.index],
    }
    (ANA / "enhance_q4_pca.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PCA 主成分数:", ncomp, "累计方差%:", out["累计解释方差%"])
    print(var.to_string(index=False))
    print("ARI:", out["与原聚类ARI"], "一致率%:", out["与原聚类类型一致率%"])
    print(prof_df.to_string(index=False))
    print("已输出 pca_variance.csv / q4_pca_profile.csv / q4_pca_compare.csv / q4_pca_cluster.png / enhance_q4_pca.json")


if __name__ == "__main__":
    main()
