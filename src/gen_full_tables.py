#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文中的完整结果表 LaTeX 片段（第二轮评审修订 / 赛题硬性要求）。

赛题要求"在论文中以表 1 / 表 2 的格式给出指定结果"，且完整结果须在 PDF 内
可查、不能只写"详见 xlsx"。本脚本从两张交付表真实取值，生成四个片段：
  paper/tab_q1_full.tex        正文表 1（赛题双栏格式，24 城 x 11/28-30）
  paper/tab_q2_full.tex        正文表 2（赛题 12 城 x 6 个月）
  paper/tab_app_result1.tex    附录 B 附表 B-1（24 城 x 30 日全量，3 段 longtable）
  paper/tab_app_result2.tex    附录 B 附表 B-2（54 城 x 6 月全量，longtable）
主论文用 \\input{} 引入，故重跑本脚本后编译即可保证 PDF 与 xlsx 逐值一致。
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

r1 = pd.read_excel(ROOT / "result1.xlsx")
r2 = pd.read_excel(ROOT / "result2.xlsx")
d1 = r1.set_index("城市名称")
d2 = r2.set_index("城市名称")
day_cols = list(r1.columns)[1:]          # 11/1 - 11/30
mon_cols = list(r2.columns)[1:]          # 2026-11 - 2027-04

# 赛题表 1 的两栏顺序（左 12 / 右 12），集合与 result1.xlsx 完全一致
LEFT = ["北京", "上海", "广州", "成都", "武汉", "南京", "杭州", "重庆", "西安", "郑州", "天津", "沈阳"]
RIGHT = ["合肥", "长春", "昆明", "南昌", "贵阳", "哈尔滨", "石家庄", "兰州", "深圳", "苏州", "厦门", "常州"]
# 赛题表 2 指定的 12 城
C12 = ["北京", "上海", "广州", "杭州", "长沙", "重庆", "乌鲁木齐", "大连", "青岛", "芜湖", "淮安", "三亚"]

f1 = lambda v: f"{float(v):.1f}"
f3 = lambda v: f"{float(v):.3f}"


def write(name, lines):
    (PAPER / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  已生成 {name}  ({len(lines)} 行)")


# ---------------- 正文表 1（双栏，赛题格式） ----------------
o = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{表 1\quad 24 座城市 2026 年 11 月 28--30 日轨道交通客运量预测结果（单位：万人次/日）}",
    r"\label{tab:q2t1}",
    r"\small",
    r"\setlength{\tabcolsep}{5pt}",
    r"\begin{tabular}{@{}l S[table-format=4.1] S[table-format=4.1] S[table-format=4.1] @{\hspace{8pt}} l S[table-format=4.1] S[table-format=4.1] S[table-format=4.1]@{}}",
    r"\toprule",
    r"{城市名称} & {11-28} & {11-29} & {11-30} & {城市名称} & {11-28} & {11-29} & {11-30} \\",
    r"\midrule",
]
c28 = day_cols[-3:]
for l, r in zip(LEFT, RIGHT):
    lv = [f1(d1.loc[l, c]) for c in c28]
    rv = [f1(d1.loc[r, c]) for c in c28]
    o.append(f"{l} & {lv[0]} & {lv[1]} & {lv[2]} & {r} & {rv[0]} & {rv[1]} & {rv[2]} \\\\")
o += [
    r"\bottomrule",
    r"\multicolumn{8}{@{}l}{\footnotesize 注：数值与 result1.xlsx 中 11 月 28--30 日三列逐值一致；11 月 1--30 日全量见附录 B 附表 B-1。}",
    r"\end{tabular}",
    r"\end{table}",
]
write("tab_q1_full.tex", o)

# ---------------- 正文表 2（12 城 x 6 月） ----------------
o = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{表 2\quad 12 座城市 2026 年 11 月--2027 年 4 月轨道交通客运强度预测结果（单位：万人次/(公里$\cdot$日)）}",
    r"\label{tab:q3t2}",
    r"\small",
    r"\setlength{\tabcolsep}{5pt}",
    r"\begin{tabular}{@{}l *{6}{S[table-format=1.3]}@{}}",
    r"\toprule",
    r"{城市名称} & {2026-11} & {2026-12} & {2027-01} & {2027-02} & {2027-03} & {2027-04} \\",
    r"\midrule",
]
for c in C12:
    vs = [f3(d2.loc[c, m]) for m in mon_cols]
    o.append(f"{c} & {vs[0]} & {vs[1]} & {vs[2]} & {vs[3]} & {vs[4]} & {vs[5]} \\\\")
o += [
    r"\bottomrule",
    r"\multicolumn{7}{@{}l}{\footnotesize 注：数值与 result2.xlsx 逐值一致；54 城（珠海除外）全量见附录 B 附表 B-2。}",
    r"\end{tabular}",
    r"\end{table}",
]
write("tab_q2_full.tex", o)

# ---------------- 附录 B 附表 B-1：24 城 x 30 日，分 3 段 longtable ----------------
o = [r"\small", r"\setlength{\tabcolsep}{3pt}"]
for si in range(3):
    cols = day_cols[si * 10:(si + 1) * 10]
    heads = [f"11-{si*10+j+1:02d}" for j in range(10)]
    hdr = "{城市名称} & " + " & ".join(f"{{{h}}}" for h in heads) + r" \\"
    tag = "abc"[si]
    o += [
        r"\begin{longtable}{@{}l *{10}{S[table-format=4.1]}@{}}",
        rf"\caption{{附表 B-1({tag})\quad 24 座城市 2026 年 11 月 {si*10+1}--{si*10+10} 日客运量预测全量（单位：万人次/日）}}"
        rf"\label{{tab:app_r1{tag}}}\\",
        r"\toprule", hdr, r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{11}{r}{\footnotesize 续表}\\",
        r"\toprule", hdr, r"\midrule",
        r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for city in d1.index:
        vs = [f1(d1.loc[city, c]) for c in cols]
        o.append(city + " & " + " & ".join(vs) + r" \\")
    o.append(r"\end{longtable}")
o.append(r"\normalsize")
write("tab_app_result1.tex", o)

# ---------------- 附录 B 附表 B-2：54 城 x 6 月 longtable ----------------
o = [
    r"\small", r"\setlength{\tabcolsep}{5pt}",
    r"\begin{longtable}{@{}l *{6}{S[table-format=1.3]}@{}}",
    r"\caption{附表 B-2\quad 54 座城市（珠海除外）2026 年 11 月--2027 年 4 月客运强度预测全量（单位：万人次/(公里$\cdot$日)）}"
    r"\label{tab:app_r2}\\",
    r"\toprule",
    r"{城市名称} & {2026-11} & {2026-12} & {2027-01} & {2027-02} & {2027-03} & {2027-04} \\",
    r"\midrule",
    r"\endfirsthead",
    r"\multicolumn{7}{r}{\footnotesize 续表}\\",
    r"\toprule",
    r"{城市名称} & {2026-11} & {2026-12} & {2027-01} & {2027-02} & {2027-03} & {2027-04} \\",
    r"\midrule",
    r"\endhead",
    r"\bottomrule", r"\endfoot",
]
for city in d2.index:
    if str(city) == "珠海":
        continue
    vs = [f3(d2.loc[city, m]) for m in mon_cols]
    o.append(city + " & " + " & ".join(vs) + r" \\")
o += [r"\end{longtable}", r"\normalsize"]
write("tab_app_result2.tex", o)

print("全部表格片段已由 result1.xlsx / result2.xlsx 真实生成。")
