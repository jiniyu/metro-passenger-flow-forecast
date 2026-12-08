#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q5 聚类四型 × 阶段四类的交叉联动分析（第二轮评审修订）。

问题 4 给出 54 城的运营分型，问题 3 给出上升/下降/平稳/低基数阶段识别，
此前两者独立呈现。本脚本把两套结果按城市真实连接，输出交叉表与
每型的阶段构成，为差异化政策提供联动依据。只读两张已有 CSV。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB, ANA = ROOT / "tables", ROOT / "analysis"

TYPES = ["引领型", "骨干型", "成长型", "培育型"]
STAGES = ["上升期", "下降期", "平稳", "低基数敏感型"]


def main():
    cls = pd.read_csv(TAB / "q4_final_classes.csv")
    stg = pd.read_csv(TAB / "q3_stage_dual.csv")
    # 统一阶段命名（源表可能出现"平稳期"等变体）
    stg["阶段"] = stg["阶段"].replace({"平稳期": "平稳", "低基数": "低基数敏感型"})
    df = cls.merge(stg[["城市", "阶段", "年化相对变化%", "近12月均值"]],
                   on="城市", how="inner", validate="one_to_one")

    ct = pd.crosstab(df["类型名称"], df["阶段"])
    ct = ct.reindex(index=TYPES, columns=[s for s in STAGES if s in ct.columns], fill_value=0)
    ct["合计"] = ct.sum(axis=1)
    ct.loc["合计"] = ct.sum(axis=0)
    ct.to_csv(TAB / "q5_cross.csv", encoding="utf-8-sig")

    # Cramér's V（描述性关联强度，样本小不作显著性推断）
    obs = pd.crosstab(df["类型名称"], df["阶段"]).reindex(
        index=TYPES, columns=[s for s in STAGES if s in ct.columns], fill_value=0).values
    n = obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0)) / n
    chi2 = float(((obs - exp) ** 2 / np.where(exp == 0, 1, exp)).sum())
    v = float(np.sqrt(chi2 / (n * (min(obs.shape) - 1)))) if min(obs.shape) > 1 else 0.0

    rows = []
    for t in TYPES:
        sub = df[df["类型名称"] == t]
        up = sub[sub["阶段"] == "上升期"]["城市"].tolist()
        down = sub[sub["阶段"] == "下降期"]["城市"].tolist()
        low = sub[sub["阶段"] == "低基数敏感型"]["城市"].tolist()
        rows.append({
            "类型": t, "城市数": len(sub),
            "上升期": len(up), "下降期": len(down),
            "平稳": int((sub["阶段"] == "平稳").sum()),
            "低基数敏感型": len(low),
            "上升期占比%": round(100 * len(up) / len(sub), 1),
            "上升期城市": "、".join(up[:6]),
            "下降期城市": "、".join(down[:6]),
        })
    profile = pd.DataFrame(rows)
    profile.to_csv(TAB / "q5_cross_profile.csv", index=False, encoding="utf-8-sig")

    result = {
        "连接城市数": int(len(df)),
        "交叉表": ct.reset_index().to_dict("records"),
        "各型阶段构成": profile.to_dict("records"),
        "CramerV": round(v, 3),
        "描述性说明": "交叉表为 4 型 × 4 阶段的列联频数；Cramér's V 仅描述关联强度，"
                     "因部分单元期望频数较小，不作卡方显著性推断。",
        "关键发现": [
            f"上升期共 {int((df['阶段']=='上升期').sum())} 城，其中成长型 "
            f"{len(df[(df['类型名称']=='成长型')&(df['阶段']=='上升期')])} 城、骨干型 "
            f"{len(df[(df['类型名称']=='骨干型')&(df['阶段']=='上升期')])} 城，"
            "扩张期网络是客流增长主力，应提前储备运力",
            f"低基数敏感型共 {int((df['阶段']=='低基数敏感型').sum())} 城，"
            f"其中培育型 {len(df[(df['类型名称']=='培育型')&(df['阶段']=='低基数敏感型')])} 城，"
            "与'低强度小网'画像一致，不宜按相对变化率排名施策",
            f"下降期共 {int((df['阶段']=='下降期').sum())} 城，"
            "需按所属类型分别审视需求匹配或线网结构，而非统一减班",
        ],
    }
    (ANA / "enhance_q5_cross.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 四型 × 四阶段交叉表 ===")
    print(ct.to_string())
    print("\n=== 各型阶段构成 ===")
    print(profile.to_string(index=False))
    print("\nCramer's V =", round(v, 3))
    for s in result["关键发现"]:
        print(" -", s)
    print("\n已输出 q5_cross.csv / q5_cross_profile.csv / enhance_q5_cross.json")


if __name__ == "__main__":
    main()
