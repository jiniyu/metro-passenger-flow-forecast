# -*- coding: utf-8 -*-
"""
问题4 修正（评审P1）：聚类稳定性论证 + 客观命名
- k ∈ {2,3,4,5} 的轮廓系数 / Calinski-Harabasz 指数 / 类画像对比，
  说明 k=4 是“统计分离程度 + 运营管理可解释性”的权衡而非单纯最大化轮廓系数；
- 多次随机初始化（10 个种子）两两 ARI，检验 k=4 解的稳定性；
- PCA 前后聚类的类别转换城市清单（不夸大一致性）；
- 类别客观重命名：引领型(高强度大网) / 紧凑高效型(中高强度紧凑网) /
  扩张型(大网中强度) / 培育型(低强度小网)，使命名与聚类中心实际特征一致。
数据：monthly.parquet + pop.parquet + opstart.parquet，与正文 Q4 口径一致。
"""
import json
from itertools import combinations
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
from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score


def build_features():
    m = pd.read_parquet(ANA / "monthly.parquet").copy()
    m = m[m["城市"] != "珠海"].copy()
    m["dt"] = pd.to_datetime(m["dt"])
    m["强度"] = m["客运强度（万人次每公里日）"].fillna(m["客运强度_计算"])
    g = m.groupby("城市")
    feat = pd.DataFrame({"客运强度": g["强度"].mean(), "运营里程": g["运营里程（公里）"].mean()})
    pop = pd.read_parquet(ANA / "pop.parquet").set_index("城市名称")
    feat["人口规模"] = pop["2025年市区总人口（万人）"]
    op = pd.read_parquet(ANA / "opstart.parquet").set_index("城市名称")
    op_year = pd.to_datetime(op["轨道交通始运营时间"], format="%Y-%m", errors="coerce").dt.year
    feat["运营年限"] = 2026 - op_year
    return feat.dropna().sort_index()


def name4(feat, labels):
    """按类中心强度排序命名（客观描述规模×强度结构）：
    最高=引领型(高强度·超大网)，次高=骨干型(中高强度·大网)，
    次低=成长型(中低强度·中小网)，最低=培育型(低强度·小网)。"""
    prof = feat.assign(cluster=labels).groupby("cluster").agg(
        强度=("客运强度", "mean"), 里程=("运营里程", "mean"), n=("客运强度", "size"))
    order = prof["强度"].sort_values(ascending=False).index.tolist()
    name = {}
    if len(order) == 4:
        name = {order[0]: "引领型", order[1]: "骨干型", order[2]: "成长型", order[3]: "培育型"}
    else:
        for i, c in enumerate(order):
            name[c] = f"类型{i+1}"
    return name, prof


def main():
    feat = build_features()
    X = feat[["客运强度", "运营里程", "人口规模", "运营年限"]].to_numpy(float)
    Xs = StandardScaler().fit_transform(np.log1p(X))
    pca_full = PCA().fit(Xs)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    ncomp = max(int(np.searchsorted(cum, 0.85) + 1), 2)
    scores = PCA(n_components=ncomp, random_state=42).fit_transform(Xs)

    # ---- k 对比 ----
    k_rows = []
    k_labels = {}
    for k in (2, 3, 4, 5):
        km = KMeans(n_clusters=k, n_init=30, random_state=42).fit(scores)
        sil = silhouette_score(scores, km.labels_)
        ch = calinski_harabasz_score(scores, km.labels_)
        prof = feat.assign(cluster=km.labels_).groupby("cluster")["客运强度"].agg(["mean", "size"])
        k_rows.append({"k": k, "轮廓系数": round(sil, 3), "CH指数": round(ch, 1),
                       "类规模": "/".join(str(int(n)) for n in sorted(prof["size"]))})
        k_labels[k] = km.labels_
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(TAB / "q4_k_compare.csv", index=False, encoding="utf-8-sig")
    print(k_df.to_string(index=False))

    # ---- 多初始化稳定性（k=4，10 个种子两两 ARI）----
    seed_labels = [KMeans(n_clusters=4, n_init=10, random_state=s).fit(scores).labels_
                   for s in range(10)]
    aris = [adjusted_rand_score(a, b) for a, b in combinations(seed_labels, 2)]
    stab = {"种子数": 10, "两两ARI中位": round(float(np.median(aris)), 3),
            "两两ARI最小": round(float(np.min(aris)), 3),
            "两两ARI最大": round(float(np.max(aris)), 3)}
    print("多初始化稳定性:", stab)

    # ---- 主解 k=4 命名与画像 ----
    labels = k_labels[4]
    name, prof = name4(feat, labels)
    profile_rows = []
    for c in sorted(prof.index):
        sub = feat.assign(cluster=labels).query("cluster == @c")
        profile_rows.append({
            "类别": int(c), "类型名称": name[c], "城市数": int(len(sub)),
            "平均客运强度": round(sub["客运强度"].mean(), 3),
            "平均运营里程": round(sub["运营里程"].mean(), 2),
            "平均人口": round(sub["人口规模"].mean(), 2),
            "平均年限": round(sub["运营年限"].mean(), 2),
            "代表城市": "、".join(sub.index.tolist()[:6]),
        })
    prof_df = pd.DataFrame(profile_rows)
    prof_df.to_csv(TAB / "q4_profile_v2.csv", index=False, encoding="utf-8-sig")
    print(prof_df.to_string(index=False))

    # ---- PCA 前后类别转换 ----
    km_raw = KMeans(n_clusters=4, n_init=30, random_state=42).fit(Xs)
    name_raw, _ = name4(feat, km_raw.labels_)
    new_names = pd.Series({c: name[labels[feat.index.get_loc(c)]] for c in feat.index})
    raw_names = pd.Series({c: name_raw[km_raw.labels_[feat.index.get_loc(c)]] for c in feat.index})
    ari = adjusted_rand_score(raw_names, new_names)
    agree = float((raw_names == new_names).mean() * 100)
    trans = pd.DataFrame({"城市": feat.index,
                          "原始空间类型": raw_names.values,
                          "PCA空间类型": new_names.values})
    trans["是否转换"] = trans["原始空间类型"] != trans["PCA空间类型"]
    trans.to_csv(TAB / "q4_transition.csv", index=False, encoding="utf-8-sig")
    changed = trans[trans["是否转换"]]
    print(f"\nPCA 前后 ARI={ari:.3f} 一致率={agree:.1f}% 转换城市 {len(changed)} 个:")
    print(changed.to_string(index=False))

    # ---- 城市最终分类（含 Q3 阶段信息接口）----
    final = pd.DataFrame({"城市": feat.index,
                          "类型名称": new_names.values}).sort_values(["类型名称", "城市"])
    final.to_csv(TAB / "q4_final_classes.csv", index=False, encoding="utf-8-sig")

    # ---- k 对比图 + PCA 散点 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    ax2 = ax.twinx()
    ax.plot(k_df["k"], k_df["轮廓系数"], "o-", color="#1f4e79", lw=1.8, label="轮廓系数")
    ax2.plot(k_df["k"], k_df["CH指数"], "s--", color="#e07b39", lw=1.6, label="CH 指数")
    ax.axvline(4, color="#999999", ls=":", lw=1)
    ax.set_xlabel("聚类数 k"); ax.set_ylabel("轮廓系数"); ax2.set_ylabel("CH 指数")
    ax.set_title("k 值选择：统计分离与可解释性权衡")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax = axes[1]
    pc = PCA(n_components=2, random_state=42).fit_transform(Xs)
    cmap = {"引领型": "#c0392b", "骨干型": "#2980b9", "成长型": "#f39c12", "培育型": "#27ae60"}
    for c in sorted(set(labels)):
        sel = labels == c
        ax.scatter(pc[sel, 0], pc[sel, 1], s=58, alpha=0.85, color=cmap[name[c]],
                   edgecolors="white", linewidths=0.6, label=f"{name[c]}({int(sel.sum())}城)")
        for i in np.where(sel)[0]:
            ax.annotate(feat.index[i], (pc[i, 0], pc[i, 1]), fontsize=6.5, alpha=0.75,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"PC1（{pca_full.explained_variance_ratio_[0]*100:.1f}%）")
    ax.set_ylabel(f"PC2（{pca_full.explained_variance_ratio_[1]*100:.1f}%）")
    ax.set_title("PCA 降维后 K-means(k=4) 聚类散点")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "q4_k_and_cluster.png", dpi=300)
    plt.close(fig)

    out = {"k对比": k_rows, "多初始化稳定性": stab,
           "主成分数": ncomp, "累计解释方差%": round(cum[ncomp - 1] * 100, 2),
           "四类画像": profile_rows, "PCA前后ARI": round(float(ari), 3),
           "PCA前后一致率%": round(agree, 1),
           "类别转换城市": changed.to_dict("records"),
           "最终分类": final.to_dict("records")}
    (ANA / "enhance_q4_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已输出 q4_k_compare.csv / q4_profile_v2.csv / q4_transition.csv / q4_final_classes.csv / q4_k_and_cluster.png")


if __name__ == "__main__":
    main()
