# 练习数据 · 查看 / 下载

这里的文件可直接在 GitHub 页面上查看（CSV 会渲染成表格）；进入文件详情页后用 `Raw` 或 `Download` 下载，或 `git clone` 整个仓库一次性取回。

| 文件 | 格式 | 规模 | 大小 | 性质 |
|---|---|---|---|---|
| [`附件1.xlsx`](附件1.xlsx) | XLSX | 67532 行 × 10 列 | 4722 KB | 竞赛附件（城市级聚合统计） |
| [`附件1_preview.csv`](附件1_preview.csv) | CSV | 200 行 × 10 列 | 13 KB | 在线预览（前 200 行） |
| [`附件2.xlsx`](附件2.xlsx) | XLSX | 3600 行 × 8 列 | 212 KB | 竞赛附件（城市级聚合统计） |
| [`附件2_preview.csv`](附件2_preview.csv) | CSV | 200 行 × 8 列 | 10 KB | 在线预览（前 200 行） |
| [`附件3.xlsx`](附件3.xlsx) | XLSX | 55 行 × 3 列 | 13 KB | 竞赛附件（城市级聚合统计） |
| [`附件4.xlsx`](附件4.xlsx) | XLSX | 55 行 × 8 列 | 13 KB | 竞赛附件（城市级聚合统计） |
| [`附件5/result1.xlsx`](附件5/result1.xlsx) | XLSX | 24 行 × 31 列 | 12 KB | 结果模板 |
| [`附件5/result2.xlsx`](附件5/result2.xlsx) | XLSX | 54 行 × 7 列 | 11 KB | 结果模板 |

## 放到脚本能读的位置

```bash
mkdir -p input_data/附件5
cp data/sample/附件*.xlsx input_data/
cp data/sample/附件5/*.xlsx input_data/附件5/
python src/run_all.py
```

## 合规说明

- 所有文件已脱敏 / 合成 / 来自公开数据集，不含姓名、学号、手机号、身份证、邮箱、密钥、账号或本机路径。
- 仅供学习与练习，不得用于商业用途或作为真实业务结论。
- 完整字段含义、数据来源与许可见 [`../../docs/DATA.md`](../../docs/DATA.md)。
