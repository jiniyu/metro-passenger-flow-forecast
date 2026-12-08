import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd
import numpy as np
import json

names = {f.name for f in fm.fontManager.ttflist}
for cand in ["PingFang SC", "Songti SC", "STHeiti", "Heiti SC", "Arial Unicode MS", "SimHei"]:
    if cand in names:
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
if not FIG.exists():
    FIG.mkdir(parents=True, exist_ok=True)
res = json.load(open(ROOT / "analysis" / "q2_results.json", encoding="utf-8"))
r1 = pd.read_excel(ROOT / "result1.xlsx")
day_cols = [c for c in r1.columns if "客运量" in c]

# 图1：24城11月日均客运量
s = pd.Series(res["各城11月日均"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
colors = ["#c0392b" if v >= 500 else "#2980b9" if v >= 200 else "#27ae60" for v in s.values]
ax.barh(s.index, s.values, color=colors)
ax.set_xlabel("日均客运量（万人次/日）")
ax.set_title("24 城 2026 年 11 月日均客运量预测")
ax.grid(axis="x", alpha=0.3)
for i, v in enumerate(s.values):
    ax.text(v + 8, i, f"{v:.0f}", va="center", fontsize=8)
ax.set_xlim(0, max(s.values) * 1.12)
fig.tight_layout()
fig.savefig(FIG / "q2_nov_mean.png", dpi=300)
plt.close(fig)

# 图2：代表性城市逐日曲线
sel = ["北京", "上海", "广州", "兰州"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
x = np.arange(1, 31)
for ax, city in zip(axes.ravel(), sel):
    y = r1.loc[r1["城市名称"] == city, day_cols].values.ravel()
    ax.plot(x, y, marker="o", ms=2.5, color="#c0392b", lw=1.4)
    ax.set_title(city)
    ax.grid(alpha=0.3)
    ax.set_ylabel("客运量（万人次/日）")
for ax in axes.ravel()[-2:]:
    ax.set_xlabel("2026 年 11 月日期（日）")
fig.suptitle("代表性城市 2026 年 11 月逐日客运量预测")
fig.tight_layout()
fig.savefig(FIG / "q2_daily_curve.png", dpi=300)
plt.close(fig)

# 图3：回测各城 MAPE
bt = pd.DataFrame(res["回测"]["最优权重下各城MAPE"]).sort_values("MAPE")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(bt["城市"], bt["MAPE"], color="#2980b9")
ax.axvline(res["回测"]["中位MAPE"], color="#c0392b", ls="--", lw=1.2,
           label=f"中位 MAPE={res['回测']['中位MAPE']}%")
ax.set_xlabel("MAPE（%）")
ax.set_title("2026 年 10 月留出期各城市回测误差")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "q2_backtest.png", dpi=300)
plt.close(fig)
print("Q2 figures done")
