# 城市轨道交通客流数据分析与预测

面向城市轨道交通客流数据的完整分析 pipeline：异常识别、客流预测、城市趋势比较、聚类分型与稳健性检验。包含可复现的 Python 脚本、预生成结果表、LaTeX 论文源码与方法文档。

## 目录结构

```
├── src/                 # 分析与绘图脚本，run_all.py 为总入口
├── results/             # 预生成结果表 CSV 与中间结果 JSON
│   └── tables/          # q1–q5 各问题输出表
├── paper/               # LaTeX 报告源码与模板（report.tex / cumcmthesis.cls）
├── docs/                # 数据来源与方法说明
├── data/sample/            # 随仓库附带的练习数据与在线预览
└── requirements.txt
```

## 数据说明

输入为 4 份 Excel 附件（附件1–4）及附件5 结果模板，需放在项目根目录 `input_data/` 下；`src/common.py` 以自身位置推导项目根目录，输出写入项目根的 `tables/`、`figures/`、`analysis/`。

> **随仓库附带的练习数据已脱敏、合成或来自公开数据集，不含任何个人身份信息、密钥或隐私内容。** 数据来源、字段含义、文件格式与注意事项见 [`docs/DATA.md`](docs/DATA.md)，下载入口见下方「练习数据」。

## 练习数据 · 查看 / 下载

本仓库附带可直接用于练习的数据。在 GitHub 上点开 CSV 可**在线查看表格**，进入文件详情页后用 `Raw` 或 `Download` **下载**；也可以 `git clone` 整个仓库一次性取回。

| 文件 | 格式 | 规模 | 大小 | 性质 |
|---|---|---|---|---|
| [`data/sample/附件1.xlsx`](data/sample/附件1.xlsx) | XLSX | 67532 行 × 10 列 | 4722 KB | 竞赛附件（城市级聚合统计） |
| [`data/sample/附件1_preview.csv`](data/sample/附件1_preview.csv) | CSV | 200 行 × 10 列 | 13 KB | 在线预览（前 200 行） |
| [`data/sample/附件2.xlsx`](data/sample/附件2.xlsx) | XLSX | 3600 行 × 8 列 | 212 KB | 竞赛附件（城市级聚合统计） |
| [`data/sample/附件2_preview.csv`](data/sample/附件2_preview.csv) | CSV | 200 行 × 8 列 | 10 KB | 在线预览（前 200 行） |
| [`data/sample/附件3.xlsx`](data/sample/附件3.xlsx) | XLSX | 55 行 × 3 列 | 13 KB | 竞赛附件（城市级聚合统计） |
| [`data/sample/附件4.xlsx`](data/sample/附件4.xlsx) | XLSX | 55 行 × 8 列 | 13 KB | 竞赛附件（城市级聚合统计） |
| [`data/sample/附件5/result1.xlsx`](data/sample/附件5/result1.xlsx) | XLSX | 24 行 × 31 列 | 12 KB | 结果模板 |
| [`data/sample/附件5/result2.xlsx`](data/sample/附件5/result2.xlsx) | XLSX | 54 行 × 7 列 | 11 KB | 结果模板 |

清单与合规说明见 [`data/sample/README.md`](data/sample/README.md)，完整字段字典见 [`docs/DATA.md`](docs/DATA.md)。

[查看全部 6 个项目的数据总览 →](DATA_CATALOG.md)

### 放到脚本能读的位置

```bash
mkdir -p input_data/附件5
cp data/sample/附件*.xlsx input_data/
cp data/sample/附件5/*.xlsx input_data/附件5/
python src/run_all.py
```

## 运行 / 使用

### 环境准备

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 运行步骤

```bash
mkdir -p input_data
# 将附件1.xlsx ~ 附件4.xlsx、附件5/ 放入 input_data/
python src/run_all.py
# 亦可分步：prepare.py → solve_q1.py → solve_q2.py → solve_q3.py → solve_q4_q5.py
```

## 结果摘要

预生成结果见 `results/tables/`：q1 异常识别与归因、q2 预测与消融、q3 城市趋势与滚动回测、q4 PCA/聚类、q5 交叉建议与敏感性；完整论述见 `paper/report.tex`。

## 复现与注意事项

- 随机种子固定为 2026；中间结果以 parquet 缓存（不入库）。
- 脚本按附件中文表头读取，请勿改动原始附件结构；缺少附件时 `run_all.py` 会在读取阶段报错。
- 结果表 CSV 中的长数字为浮点数小数位（如 0.019995767131498143），不是身份标识。

## 许可

代码与文档采用 [MIT](LICENSE) 许可。原始数据权利归原提供方所有；第三方库与数据集请遵守各自许可与引用要求。
