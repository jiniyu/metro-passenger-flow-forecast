#!/usr/bin/env python3
"""公共模块：数据加载、清洗、特征工程（B题 城市轨道交通客流）。
所有输入只读自工作区 input_data/，不修改原始附件。随机种子固定 2026。
"""
from __future__ import annotations
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import chinese_calendar as cc

SEED = 2026
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "input_data"
TABLES = ROOT / "tables"
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"
for p in (TABLES, ANALYSIS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)

# ---- 外部事件日历（公开可核验来源见论文“数据来源”小节） ----
# 重大体育赛事：题目正文明确列出，举办日期为公开事实
SPORTS_EVENTS = {
    "武汉军运会": ("2019-10-18", "2019-10-27"),
    "西安全运会": ("2021-09-15", "2021-09-27"),
    "北京冬奥会": ("2022-02-04", "2022-02-20"),
    "北京冬残奥会": ("2022-03-04", "2022-03-13"),
    "杭州亚运会": ("2023-09-23", "2023-10-08"),
}
# 疫情阶段（国务院联防联控机制及各地政府公开公告）
EPIDEMIC_PHASES = {
    "爆发期": ("2020-01-20", "2020-04-30"),
    "常态化防控": ("2020-05-01", "2021-07-31"),
    "德尔塔局部": ("2021-08-01", "2022-02-28"),
    "奥密克戎广泛": ("2022-03-01", "2022-11-10"),
    "防控优化": ("2022-11-11", "2022-12-31"),
    "乙类乙管": ("2023-01-01", "2023-03-31"),
    "后疫情": ("2023-04-01", "2026-10-31"),
}


def load_all():
    d1 = pd.read_excel(DATA / "附件1.xlsx")
    d2 = pd.read_excel(DATA / "附件2.xlsx")
    d3 = pd.read_excel(DATA / "附件3.xlsx")
    d4 = pd.read_excel(DATA / "附件4.xlsx")
    tpl = DATA / "附件5"
    t1 = pd.read_excel((tpl / "result1.xlsx") if (tpl / "result1.xlsx").exists() else (DATA / "result1.xlsx"))
    t2 = pd.read_excel((tpl / "result2.xlsx") if (tpl / "result2.xlsx").exists() else (DATA / "result2.xlsx"))
    d1["日期"] = pd.to_datetime(d1["日期"])
    d1 = d1.sort_values(["城市名称", "日期"]).reset_index(drop=True)
    d2["年月"] = d2["年月"].astype(str)
    d2["dt"] = pd.to_datetime(d2["年月"].str.replace("年", "-").str.replace("月", ""), format="%Y-%m")
    # 数值列清洗：存在“暂停运营”等文本，转数值后按城市时间插值填补
    numcols = ["运营线路条数", "运营里程（公里）", "客运量（万人次）", "进站量（万人次）", "客运强度（万人次每公里日）"]
    for c in numcols:
        d2[c] = pd.to_numeric(d2[c], errors="coerce")
    d2 = d2.sort_values(["城市", "dt"]).reset_index(drop=True)
    for c in numcols:
        d2[c] = d2.groupby("城市")[c].transform(lambda s: s.interpolate(limit_direction="both"))
    # 客运强度缺失按定义重算：I = 客运量/(里程*天数)
    days = d2["dt"].dt.days_in_month
    calc = d2["客运量（万人次）"] / (d2["运营里程（公里）"] * days)
    d2["客运强度_计算"] = calc
    d2["客运强度（万人次每公里日）"] = d2["客运强度（万人次每公里日）"].fillna(calc.round(4))
    return d1, d2, d3, d4, t1, t2


def parse_weather(s):
    s = str(s)
    root = re.sub(r"\[.*?\]", "", s).strip()
    m = re.search(r"\[([\d.]+)\]", s)
    precip = float(m.group(1)) if m else 0.0
    return pd.Series({"天气类型": root, "天气降水": precip})


def parse_temp(s):
    s = str(s).replace("°", "").strip()
    parts = s.split("~")
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        return pd.Series({"气温最低": np.nan, "气温最高": np.nan, "气温均值": np.nan})
    if len(vals) == 1:
        lo = hi = vals[0]
    else:
        lo, hi = vals[0], vals[1]
    return pd.Series({"气温最低": lo, "气温最高": hi, "气温均值": (lo + hi) / 2})


def add_calendar_features(df):
    """为日度数据添加日历/节假日特征"""
    df = df.copy()
    d = df["日期"]
    df["星期"] = d.dt.dayofweek  # 0=周一
    df["是否周末"] = df["星期"].isin([5, 6]).astype(int)
    # 法定节假日：chinese_calendar 中带名称的假日（排除普通周末与调休）
    detail = d.map(lambda x: cc.get_holiday_detail(x.date())[1])
    on_hol = detail.notna()  # 有名称 = 法定节假日
    df["是否节假日"] = on_hol.astype(int)
    df["是普通周末"] = (df["星期"].isin([5, 6]) & ~on_hol).astype(int)
    # 日类型：0=工作日 1=周末 2=法定节假日
    df["日类型"] = np.where(on_hol, 2, np.where(df["星期"].isin([5, 6]), 1, 0))
    # 节假日三段：节前1天 / 节中 / 节后1天（按城市内升序 shift）
    df["节中"] = on_hol.astype(int)
    prev = df.groupby("城市名称")["节中"].shift(-1).fillna(0).astype(bool)  # 明天节假日
    nxt = df.groupby("城市名称")["节中"].shift(1).fillna(0).astype(bool)   # 昨天节假日
    df["节前"] = (prev & ~on_hol).astype(int)
    df["节后"] = (nxt & ~on_hol).astype(int)
    # 春节/五一/国庆专项（按节假日名称）
    for key, name in [("春节", "Spring Festival"), ("五一", "Labour Day"), ("国庆", "National Day")]:
        mask = detail == name
        df[f"{key}_节中"] = mask.astype(int)
        df[f"{key}_节前"] = (df.groupby("城市名称")[f"{key}_节中"].shift(-1).fillna(0).astype(bool) & ~mask).astype(int)
        df[f"{key}_节后"] = (df.groupby("城市名称")[f"{key}_节中"].shift(1).fillna(0).astype(bool) & ~mask).astype(int)
    return df


def add_event_features(df):
    df = df.copy()
    d = df["日期"]
    # 体育赛事（按城市匹配）
    city_event = {
        "武汉": ["武汉军运会"], "西安": ["西安全运会"], "北京": ["北京冬奥会", "北京冬残奥会"],
        "杭州": ["杭州亚运会"],
    }
    df["赛事期"] = 0
    for city, evs in city_event.items():
        for ev in evs:
            s, e = pd.to_datetime(SPORTS_EVENTS[ev])
            mask = (df["城市名称"] == city) & (d >= s) & (d <= e)
            df.loc[mask, "赛事期"] = 1
    # 疫情阶段（全国，分阶段哑变量）
    for name, (s, e) in EPIDEMIC_PHASES.items():
        df[f"疫情_{name}"] = ((d >= pd.to_datetime(s)) & (d <= pd.to_datetime(e))).astype(int)
    return df


def add_static_features(df, d3, d4):
    """运营年限与人口规模（按城市映射到日度面板）"""
    df = df.copy()
    # 始运营时间
    op = d3.set_index("城市名称")["轨道交通始运营时间"].astype(str)
    op_dt = pd.to_datetime(op.str.strip(), format="%Y-%m")
    start = df["城市名称"].map(op_dt)
    df["运营年限"] = ((df["日期"] - start).dt.days / 365.25).clip(lower=0).fillna(0)
    # 人口：按年份取年末常住人口，插值到年
    pop_cols = [c for c in d4.columns if "市区总人口" in c]
    pop = d4.set_index("城市名称")[pop_cols].copy()
    pop.columns = [int(re.search(r"(\d{4})年", c).group(1)) for c in pop.columns]
    years = sorted(pop.columns)

    def get_pop(row):
        city, yr = row["城市名称"], row["日期"].year
        if city not in pop.index:
            return np.nan
        s = pop.loc[city]
        if yr in s.index and pd.notna(s[yr]):
            return float(s[yr])
        if yr < years[0]:
            return float(s[years[0]])
        if yr > years[-1]:
            return float(s[years[-1]])
        return np.nan

    df["人口规模"] = df.apply(get_pop, axis=1)
    df["人口规模"] = df.groupby("城市名称")["人口规模"].transform(lambda x: x.interpolate(limit_direction="both"))
    return df


def clean_daily(d1, d2):
    """Q1-1：数据清洗。返回 (清洗后的 df, 诊断记录 dict)"""
    df = d1.copy()
    diag = {}
    diag["原始行数"] = len(df)
    diag["原始缺失"] = df.isna().sum().to_dict()
    # 天气、气温解析
    w = df["天气"].astype(str).apply(parse_weather)
    t = df["气温"].astype(str).apply(parse_temp)
    df = pd.concat([df, w, t], axis=1)
    # 客运量 0 值 -> 视为缺失（多为停运/漏报）
    zero_mask = df["客运量(万人次)"] <= 0
    diag["零客运量行数"] = int(zero_mask.sum())
    diag["零客运量城市"] = df.loc[zero_mask, "城市名称"].value_counts().to_dict()
    df.loc[zero_mask, "客运量(万人次)"] = np.nan
    # 缺失填补：时间线性插值 + 同星期中位数兜底
    df["星期"] = df["日期"].dt.dayofweek
    df["客运量_原始"] = df["客运量(万人次)"]  # 保存以便异常检测对比
    df["客运量_填补标记"] = df["客运量(万人次)"].isna().astype(int)
    # 时间插值（组内）
    interp = df.groupby("城市名称")["客运量(万人次)"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    df["客运量(万人次)"] = interp
    # 若仍有缺失（整城全空），用同星期中位数
    dow_med = df.groupby(["城市名称", "星期"])["客运量(万人次)"].transform("median")
    df["客运量(万人次)"] = df["客运量(万人次)"].fillna(dow_med)
    df["客运量(万人次)"] = df["客运量(万人次)"].fillna(df.groupby("城市名称")["客运量(万人次)"].transform("median"))

    # 里程/站点数：前向填充（新线开通为阶跃，下降视为口径调整保留）
    df["里程(公里)"] = df.groupby("城市名称")["里程(公里)"].ffill().bfill()
    df["站点数"] = df.groupby("城市名称")["站点数"].ffill().bfill()

    # 异常检测：对 log(客运量) 做 STL（周周期 7）分解，稳健残差 MAD 判异常
    # 剔除法定节假日/周末的正常波动，避免误报
    from statsmodels.tsa.seasonal import STL

    df["星期"] = df["日期"].dt.dayofweek
    df["_dow"] = df["星期"]
    df["_hol"] = df["日期"].map(lambda x: cc.get_holiday_detail(x.date())[1] is not None).astype(int)
    out = []
    for city, g in df.groupby("城市名称"):
        g = g.sort_values("日期").copy()
        s = np.log1p(g["客运量(万人次)"].values)
        try:
            res = STL(pd.Series(s), period=7, robust=True).fit()
            resid = pd.Series(res.resid, index=g.index)
        except Exception:
            resid = pd.Series(np.zeros(len(g)), index=g.index)
        med = resid.median()
        mad = (resid - med).abs().median() * 1.4826 + 1e-9
        z = (resid - med) / mad
        # 正常日历波动：周末客流偏低、节假日偏低，不视为异常
        normal = (g["_dow"].isin([5, 6])) | (g["_hol"] == 1)
        anom = (z.abs() > 4.5) & ~normal.values
        for idx in g.index[anom]:
            row = df.loc[idx]
            # 里程/站点较前 30 天变化，用于事件归因
            gsub = g.loc[:idx]
            m_now = row["里程(公里)"]
            m_prev = gsub["里程(公里)"].iloc[-31] if len(gsub) > 31 else gsub["里程(公里)"].iloc[0]
            s_prev = gsub["站点数"].iloc[-31] if len(gsub) > 31 else gsub["站点数"].iloc[0]
            cause = "待判定"
            if row["客运量(万人次)"] <= 0.5:
                cause = "停运/疫情管控"
            elif m_now > m_prev * 1.15:
                cause = "新线开通(里程跃升)"
            elif row["天气类型"] in ("雪", "雨") and row["天气降水"] >= 10:
                cause = "极端天气"
            elif str(row["日期"])[:7] in ("2020-01", "2020-02", "2020-03", "2022-03", "2022-04", "2022-11"):
                cause = "疫情管控"
            if z[idx] > 0:
                cause = cause if cause != "待判定" else "异常增长(待核查)"
            out.append({
                "城市": city,
                "日期": str(row["日期"].date()),
                "客运量": round(float(row["客运量(万人次)"]), 1),
                "STL残差z": round(float(z[idx]), 2),
                "里程变化%": round((m_now / m_prev - 1) * 100, 1) if m_prev else 0,
                "站点变化": int(row["站点数"] - s_prev),
                "天气": row["天气类型"],
                "降水mm": float(row["天气降水"]),
                "归因": cause,
            })
    anomalies = pd.DataFrame(out)
    diag["异常数"] = len(anomalies)
    df = df.drop(columns=["_dow", "_hol"])
    return df, anomalies, diag


def save_json(obj, name):
    (ANALYSIS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_csv(df, name):
    df.to_csv(TABLES / name, index=False, encoding="utf-8-sig")
