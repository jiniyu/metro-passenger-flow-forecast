#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B 题一键复现入口（One-click reproduction entry）。

Run from any directory:
    python run_all.py

Pipeline order (each script is standalone and reads only structured inputs):
  1. prepare.py            load raw Excel -> clean -> calendar/event/static features -> parquet
  2. solve_q1.py           Q1 distribution / trend / breakpoints / daytype / FE regression
  3. solve_q2.py           Q2 daily ensemble -> result1.xlsx
  4. solve_q3.py           Q3 monthly panel extrapolation -> result2.xlsx
  5. solve_q4_q5.py        Q4 PCA+KMeans(4) with objective naming, Q5 recommendations
  6. sensitivity.py        three-parameter perturbation
  7. draw_q2.py            Q2 figures
  8. enhance_q1_fe.py      two-way FE and clustered SE (early check)
  9. enhance_rolling.py    six-origin rolling backtest
 10. enhance_q3_metrics.py monthly multi-metric review
 11. enhance_q4_pca.py     PCA clustering comparison (early check)
 12. enhance_q1_ident.py   Q1 identifiability: short-term / stage / cross-section models
 13. enhance_q2_ablation.py Q2 six-model ablation under two unified backtest protocols
 14. enhance_q3_v2.py      Q3 model selection + dual-criterion stage identification
 15. enhance_q4_v2.py      Q4 k selection + multi-init stability + objective naming
 16. draw_review_figs.py   additional review figures
 17. enhance_q1_anomaly.py  anomaly cause attribution + drop-sensitivity
 18. enhance_q1_pettitt.py  Pettitt change-point test
 19. enhance_q5_cross.py    cluster-type x stage cross-tab
 20. gen_full_tables.py     generate full LaTeX result tables from xlsx

All random seeds are fixed (see common.SEED and per-script constants).
Outputs: analysis/*.json, tables/*.csv, figures/*.png, result1.xlsx, result2.xlsx.
Dependencies: numpy, pandas, scipy, statsmodels, scikit-learn, lightgbm,
              chinese_calendar, matplotlib, openpyxl, pyarrow.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("prepare.py", "数据清洗与特征工程"),
    ("solve_q1.py", "问题一：规律与影响因素"),
    ("solve_q2.py", "问题二：日客运量预测 / result1.xlsx"),
    ("solve_q3.py", "问题三：客运强度预测 / result2.xlsx"),
    ("solve_q4_q5.py", "问题四/五：分型与政策建议"),
    ("sensitivity.py", "灵敏度分析"),
    ("draw_q2.py", "问题二图表"),
    ("enhance_q1_fe.py", "双向固定效应（早期核对）"),
    ("enhance_rolling.py", "六起点滚动回测"),
    ("enhance_q3_metrics.py", "月度多指标复核"),
    ("enhance_q4_pca.py", "PCA 聚类（早期核对）"),
    ("enhance_q1_ident.py", "问题一可识别性修订"),
    ("enhance_q2_ablation.py", "问题二六模型消融"),
    ("enhance_q3_v2.py", "问题三择优与双判据"),
    ("enhance_q4_v2.py", "问题四 k 选型与稳定性"),
    ("draw_review_figs.py", "评审补充图表"),
    ("enhance_q1_anomaly.py", "异常点成因分类与剔除敏感性"),
    ("enhance_q1_pettitt.py", "Pettitt 突变点检验"),
    ("enhance_q5_cross.py", "四型 x 四阶段交叉分析"),
    ("gen_full_tables.py", "生成论文完整结果表 LaTeX 片段"),
]

REQUIRED = [
    HERE.parent / "result1.xlsx",
    HERE.parent / "result2.xlsx",
    HERE / "clean_daily.parquet",
    HERE / "monthly.parquet",
    HERE / "q1_results.json",
    HERE / "q2_results.json",
    HERE / "q3_results.json",
    HERE / "q4_q5_results.json",
    HERE / "enhance_q1_ident.json",
    HERE / "enhance_q2_ablation.json",
    HERE / "enhance_q3_v2.json",
    HERE / "enhance_q4_v2.json",
    HERE.parent / "paper" / "tab_q1_full.tex",
    HERE.parent / "paper" / "tab_q2_full.tex",
]


def main():
    t0 = time.time()
    print("=" * 68)
    print("B 题完整复现链 | python:", PY)
    print("=" * 68)
    failed = []
    for i, (script, desc) in enumerate(STEPS, 1):
        path = HERE / script
        if not path.exists():
            print(f"[{i:2d}/{len(STEPS)}] 缺失 {script} —— 跳过")
            failed.append((script, "file missing"))
            continue
        ts = time.time()
        print(f"[{i:2d}/{len(STEPS)}] {script:<26} {desc} ...", flush=True)
        r = subprocess.run([PY, str(path)], cwd=str(HERE),
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"       失败 (exit {r.returncode})")
            print("       " + (r.stderr or r.stdout).strip().splitlines()[-1][:200])
            failed.append((script, (r.stderr or r.stdout)[-500:]))
        else:
            tail = [x for x in r.stdout.strip().splitlines() if x.strip()]
            print(f"       OK ({time.time()-ts:.1f}s)" + (f" | {tail[-1][:110]}" if tail else ""))

    print("-" * 68)
    missing = [str(p) for p in REQUIRED if not p.exists()]
    if missing:
        print("关键产物缺失:")
        for m in missing:
            print("  -", m)
    else:
        print("关键产物校验：全部 14 项存在")

    print(f"总耗时 {time.time()-t0:.1f}s | 失败 {len(failed)} 项")
    if failed:
        for s, e in failed:
            print(f"  FAILED {s}: {e[:160]}")
        return 1
    print("复现完成：论文全部数值、图表与两张结果表均可由本脚本重建。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
