# 结果文件

当前归档筛选条件为种子 42 的留出测试 Pearson r ≤ 0.90。其余配置的各次运行结果随配置保留。

## 主要文件

| 文件 | 说明 |
| --- | --- |
| `metrics.csv` | 288 组去重后的逐次预测结果 |
| `cases.csv` | 244 种模型配置及多种子归并结果 |
| `references.csv` | 349 条历史评分记录及重复引用关系 |
| `validation.csv` | 739 条训练阶段内部验证记录 |
| `predictions/` | 285 组有逐条预测的结果，按协议压缩 |
| `tables/` | 各实验目录中的原始评分表和核查表 |

## 指标

`pearson_r` 是真实 PCE 和预测 PCE 的 Pearson 相关系数。`mae` 和 `rmse` 的单位是 PCE 百分点。`r2` 是决定系数。`n` 是该次指标使用的样本数。

## 重复关系

同一测试集、真实值和预测向量重复出现时，在 `metrics.csv` 中只保留一个正式运行编号。重复记录仍保留在 `references.csv`，并通过 `canonical_run` 指向正式编号。

## 逐条预测

按 `run_id` 与 [metrics.csv](../results/metrics.csv) 关联。`row_id` 为归档时重新编号的样本标识，不能直接用作 Excel 行号。`fold` 仅在原记录提供折号时填写。空白的 r 表示常数预测导致相关系数无定义。未保存逐条预测的实验只保留可用汇总值。

## 检查

```bash
python3 -B tools/verify.py
```

检查内容包括：

- 结果行数
- 每个运行的样本数量
- 逐条预测中的重复样本
- Pearson r、MAE、RMSE 和 R² 的复算
- 每个结果文件与脚本入口的链接
- 模型清单中列出的权重文件
