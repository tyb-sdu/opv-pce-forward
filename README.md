# 有机光伏器件的 PCE 预测

给定供体、受体和制备条件，预测器件的光电转换效率（PCE）。两份实验表合并后得到 7,302 条有效记录，涉及 1,415 对给受体、676 篇论文。目标列为 `PCE_max_percent`。

[实验目录](results/cases.csv) · [逐次成绩](results/metrics.csv) · [模型权重](models/manifest.csv) · [数据说明](docs/data_sources.md) · [训练脚本](docs/experiments.md)

## 同一测试集上的模型比较

下表使用同一次 PCE 分层划分（种子 42），训练 5,841 条，测试 1,461 条。MAE 的单位为 PCE 百分点。Chemprop 维度按单个分子计。

| 编号 | 分子表示与回归器 | 工艺输入 | Pearson r | MAE |
| --- | --- | --- | ---: | ---: |
| S019 | Morgan + LightGBM | 基础 | 0.8985 | 1.622 |
| S017 | Morgan + ExtraTrees | 基础 | 0.9436 | 1.024 |
| S022 | Chemprop 128 维 + ExtraTrees | 基础 | 0.9423 | 1.025 |
| S051 | Chemprop 2,048 维 + ExtraTrees | 基础 | 0.9443 | 1.017 |
| S030 | Morgan + ExtraTrees | 扩展，去除旋涂参数 | 0.9521 | 0.933 |
| S025 | 供体 Chemprop、受体 Morgan + ExtraTrees | 扩展 | 0.9532 | 0.928 |

基础输入包括两项聚合物标记，以及给受体配比、添加剂比例、共混浓度、活性层厚度、退火温度与时间、溶剂、添加剂和旋涂转速。扩展输入还包括器件结构类型、传输层材料及制备条件、器件面积、给受体各自浓度和其他退火条件。

S030 由训练集内部验证选出。S025 是测试集上比较多种配置后观察到的结果。另有一项成膜后对照 S023 加入实测混合膜粗糙度，r 为 0.9548，MAE 为 0.906。用于制备前预测时，需要先确认膜厚等字段在预测时是否已知。

<img src="results/figures/stratified-morgan-lightgbm-single.png" alt="分层测试集上 LightGBM 的实测与预测 PCE" width="420">

## 供体和受体均未参与训练

严格划分保留 5,400 条训练记录和 1,350 条测试记录，另有 552 条未参与。训练集与测试集没有共同论文或共同分子，供受体角色互换也计入重叠检查。[划分核查](results/tables/molecular/unseen/checks.json) · [全部 5 组结果](results/tables/molecular/unseen/summary.csv)

| 编号 | 分子表示 | 回归器 | Pearson r | MAE |
| --- | --- | --- | ---: | ---: |
| U001 | Morgan 1,024 位 | ExtraTrees | 0.8019 | 2.628 |
| U002 | Chemprop 128 维，40 轮 | ExtraTrees | 0.7941 | 2.823 |
| U004 | Chemprop 2,048 维，40 轮 | ExtraTrees | 0.7674 | 2.636 |

按论文留出的独立实验使用 6,048 条训练记录与 1,254 条测试记录。共轭核心与完整 CDK 参照模型的组合 D131 在这次划分中取得 r = 0.8200，MAE = 2.346。分层留出允许同一材料体系出现在训练集和测试集，三种划分的成绩应分别解读。

## 查找一次实验

1. 在 [cases.csv](results/cases.csv) 按评估方式、模型和输入筛选方案。293 种配置中有 241 种属于两表合并后的主实验，另有 50 种早期单表或跨表配置、2 种用于工艺推荐研究的正向评估。
2. 在 [metrics.csv](results/metrics.csv) 按 `case_id` 查每次划分的 r、MAE、RMSE 和 R²。按 `run_id` 可在对应的 [预测文件](results/predictions/) 找到实测和预测 PCE。五折折外结果由五次留出的样本合并得到。
3. 按 [权重清单](models/manifest.csv) 的 `used_by` 查模型文件。共保留 20 个编码器和 27 个回归器。28 种配置可由留存的模型或其组合恢复，12 种只保留编码器，253 种没有留存权重。

不同随机种子分别记录。以 S017 为例，种子 42 的 r 为 0.9436，五次划分的平均 r 为 0.9346。[内部验证](results/validation.csv) 和 [历史重复引用](results/references.csv) 单列。

## 复核

使用 Python 3.11 或更高版本即可复算结果，无需原始工作簿。下载模型需要 Git LFS。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/tyb-sdu/opv-pce-forward.git
cd opv-pce-forward
python3 tools/verify.py
git lfs pull
python3 tools/verify.py --weights
```

397 组评分中有 394 组保留了逐条预测，共 786,238 行。其余三组输入消融只保留汇总值。原始 Excel 和训练中间文件未随仓库发布。重新训练及加载模型所需的环境、输入和步骤见 [实验说明](docs/experiments.md) 与 [核查工具](tools/README.md)。
