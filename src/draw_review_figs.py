# -*- coding: utf-8 -*-
"""
图表补充（评审）：24城客流箱线图 + 3典型城市STL分解图
- 箱线图：突出城市间分布差异（按中位数排序，对数轴）；
- STL 分解：上海(超大)、杭州(旅游波动)、常州(小规模) 三城，
  观测/趋势/季节/残差四联图，体现城市异质性。
数据：clean_daily.parquet。
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ANA = ROOT / "analysis"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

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

from statsmodels.tsa.seasonal import STL

clean = pd.read_parquet(ANA / "clean_daily.parquet")

# ---------- 1. 24 城箱线图 ----------
order = (clean.groupby("城市名称")["客运量(万人次)"].median()
         .sort_values(ascending=False).index.tolist())
data = [clean.loc[clean["城市名称"] == c, "客运量(万人次)"].values for c in order]
fig, ax = plt.subplots(figsize=(12.5, 5.6))
bp = ax.boxplot(data, tick_labels=order, showfliers=False, patch_artist=True,
                medianprops=dict(color="#c0392b", lw=1.6),
                whiskerprops=dict(color="#666666"), capprops=dict(color="#666666"))
for patch in bp["boxes"]:
    patch.set(facecolor="#bcd4ea", edgecolor="#1f4e79", alpha=0.9)
ax.set_yscale("log")
ax.set_ylabel("日客运量（万人次，对数轴）")
ax.set_title("24 座城市日客运量分布（箱线图，按中位数降序；须线为 1.5×IQR，不显示离群点）")
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(FIG / "q1_boxplot.png", dpi=300)
plt.close(fig)
print("已输出 q1_boxplot.png")

# ---------- 2. 三典型城市 STL 分解 ----------
focus = [("上海", "超大城市"), ("杭州", "旅游与事件波动明显"), ("常州", "中小规模城市")]
fig, axes = plt.subplots(len(focus), 4, figsize=(13.5, 8.6))
period = 7
for r, (city, tag) in enumerate(focus):
    g = clean[clean["城市名称"] == city].sort_values("日期")
    s = g.set_index("日期")["客运量(万人次)"].asfreq("D").interpolate(limit_direction="both")
    s = np.log1p(s)
    stl = STL(s, period=period, robust=True).fit()
    parts = [("观测 log(1+Q)", stl.observed), ("趋势", stl.trend),
             ("季节(周期7)", stl.seasonal), ("残差", stl.resid)]
    for c, (title, series) in enumerate(parts):
        ax = axes[r, c]
        ax.plot(series.index, series.values, lw=0.8, color="#1f4e79")
        ax.set_title(f"{city}·{title}" if r == 0 else f"{city}", fontsize=9)
        if r == 0:
            ax.set_title(f"{title}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
        if c == 0:
            ax.set_ylabel(f"{city}\n({tag})", fontsize=8)
fig.suptitle("典型城市 STL 分解（周期 7，对数尺度）——城市异质性对照", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "q1_stl_3cities.png", dpi=300)
plt.close(fig)
print("已输出 q1_stl_3cities.png")
