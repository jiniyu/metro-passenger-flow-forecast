#!/usr/bin/env python3
"""数据准备：加载→清洗→特征工程→缓存。输出清洗诊断、异常表。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

def main():
    d1, d2, d3, d4, t1, t2 = C.load_all()
    df, anomalies, diag = C.clean_daily(d1, d2)
    df = C.add_calendar_features(df)
    df = C.add_event_features(df)
    df = C.add_static_features(df, d3, d4)
    # 缓存
    df.to_parquet(C.ANALYSIS / "clean_daily.parquet", index=False)
    d2.to_parquet(C.ANALYSIS / "monthly.parquet", index=False)
    d3.to_parquet(C.ANALYSIS / "opstart.parquet", index=False)
    d4.to_parquet(C.ANALYSIS / "pop.parquet", index=False)
    t1.to_parquet(C.ANALYSIS / "tpl_result1.parquet", index=False)
    t2.to_parquet(C.ANALYSIS / "tpl_result2.parquet", index=False)
    C.save_csv(anomalies, "q1_anomalies.csv")
    C.save_json({
        "诊断": diag,
        "清洗规则": [
            "客运量<=0 视为缺失（停运/漏报），按同城时间线性插值+同星期中位数兜底填补",
            "里程/站点数按城市前向填充，阶跃上升判为新线开通",
            "对 log(1+客运量) 做周期7的STL分解，稳健残差|z|>4.5判异常，剔除周末与法定节假日",
            "异常结合里程变化、站点变化、天气降水、疫情时点进行事件归因",
        ],
        "各城里程变化": df.groupby("城市名称").agg(
            首里程=("里程(公里)", "first"), 末里程=("里程(公里)", "last"),
            首站点=("站点数", "first"), 末站点=("站点数", "last")
        ).round(1).reset_index().to_dict("records"),
    }, "q1_cleaning.json")
    print("PREPARE OK", df.shape, "anomalies", len(anomalies), "diag", diag["异常数"])

if __name__ == "__main__":
    main()
