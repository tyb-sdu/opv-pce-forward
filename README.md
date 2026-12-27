# 有机光伏器件 PCE 预测

从两张 Excel 原表训练单个回归模型，预测器件的最高光电转换效率 `PCE_max_percent`。所有模型使用相同的 5,841 条训练记录和 1,461 条测试记录。按实测 PCE 分层抽取一次，采用编号为 42 的固定划分。

## 测试集结果

每一行对应一个独立入口。Pearson r 表示预测值与实测值的线性相关程度，MAE 的单位为 PCE 百分点。两项指标均由同一次划分的测试集计算，显示两位小数。

| 编号 | 分子表示或输入 | 回归模型 | Pearson r | MAE | 训练入口 |
| --- | --- | --- | ---: | ---: | --- |
| 001 | Chemprop 每侧 128 维 | LightGBM | 0.92 | 1.38 | [001_chemprop_lightgbm.py](train/001_chemprop_lightgbm.py) |
| 002 | Morgan | LightGBM | 0.90 | 1.62 | [002_morgan_lightgbm.py](train/002_morgan_lightgbm.py) |
| 003 | CDK 路径指纹 | CatBoost | 0.89 | 1.69 | [003_cdk_catboost.py](train/003_cdk_catboost.py) |
| 004 | Morgan | GBRT | 0.88 | 1.79 | [004_morgan_gbrt.py](train/004_morgan_gbrt.py) |
| 005 | 工艺、聚合物标记与器件信息 | ExtraTrees | 0.88 | 1.58 | [005_device_extratrees.py](train/005_device_extratrees.py) |
| 006 | Morgan | CatBoost | 0.87 | 1.86 | [006_morgan_catboost.py](train/006_morgan_catboost.py) |
| 007 | CDK 路径指纹 | Elastic Net | 0.85 | 2.01 | [007_cdk_elasticnet.py](train/007_cdk_elasticnet.py) |
| 008 | Morgan | Elastic Net | 0.82 | 2.23 | [008_morgan_elasticnet.py](train/008_morgan_elasticnet.py) |

**001 的复现说明**　早期 GPU 训练记录为 r = 0.92、MAE = 1.39。按同一套划分设置重训两次，MAE 分别为 1.38 和 1.39。当前入口启用 PyTorch 确定性算法，从随机初始化训练编码器。在同一台 RTX 5090 上重复训练，1,461 条预测逐条一致，得到表中的 0.92 和 1.38。此结果与早期单次训练略有差异。更换硬件、CUDA 或软件版本仍可能影响结果。

## 运行一个模型

在仓库根目录执行以下命令。验证环境为 Ubuntu 24.04、Python 3.12.3。基础依赖支持除 001 外的 7 个模型。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

保留原文件名。将以下两张表放在同一目录，运行命令时用 `--data-dir` 指向该目录。省略此参数时默认读取仓库根目录下的 `data/`。

| 原始表 | 有效记录 |
| --- | ---: |
| `OPV_database_b02_renormalized.xlsx` | 6,265 |
| `2025.1-2026.7终.xlsx` | 1,037 |

以 Morgan + LightGBM 为例，将下方的 `/path/to/workbooks` 换成原表所在目录。

```bash
python train/002_morgan_lightgbm.py --data-dir "/path/to/workbooks"
python verify.py 002
```

切换模型时，使用上表对应的脚本文件名和编号即可。每个入口都会从原表重建特征和划分，单独训练、预测、评分。无需先运行其他模型，也无需下载历史权重或预测文件。

### CDK 与 Chemprop

- **003、007** 需要 Java 17，可用 `java -version` 检查。首次运行从 Maven Central 下载 [依赖清单](train/opv/cdk_checksums.txt) 中的 Java 文件，并核对下载内容是否完整。默认缓存目录为 `~/.cache/opv-cdk/2.13`，也可用环境变量 `OPV_CDK_DIR` 指定已准备好的目录。若 Java 不在 PATH 中，可设置 OPV_JAVA_HOME 指向 Java 17 的安装目录。SMILES 只在本地进程之间传递。
- **001** 需要额外的 Python 依赖。参考环境为 PyTorch 2.9.1、CUDA 12.8、Chemprop 2.3.1 和 RTX 5090。下列命令从原表开始训练。可加 `--device cpu` 在 CPU 上运行，表中参考值来自 GPU。

```bash
python -m pip install -r requirements-chemprop.txt
python train/001_chemprop_lightgbm.py --data-dir "/path/to/workbooks"
python verify.py 001
```

## 输出与核对

每个模型写入独立目录，例如 `outputs/002/`。再次运行同一编号会更新该目录下的两个文件。可通过 `--output-dir` 为训练与核对指定相同的输出根目录。

- `predictions.csv` 包含 1,461 条测试记录的样本编号、实测值和预测值，保留计算精度。
- metrics.json 记录划分设置、样本数、测试编号摘要、Pearson r 和 MAE。

[verify.py](verify.py) 使用 Python 标准库核对测试编号与实测 PCE 的联合摘要，从逐条预测重新计算两项指标，再与运行记录及上表比较到小数点后两位。缺少文件、测试集有变化或指标不符时返回非零退出码。所有模型各训练一次后，可用 `python verify.py all` 一次核对全部结果。

## 数据与划分

1. 按上表顺序读取各自的第一张工作表。程序先确认两份原表没有被改动。另存或编辑过的 Excel 可能无法使用，相关设置见 [data.py](train/opv/data.py)。
2. 合并 7,310 条记录，按合并顺序从 1 开始编号。去除 8 条缺少有效目标值的记录，保留原编号。
3. 原实验执行分层抽样前，曾将按 DOI 分成的两个数据块依次拼接。为了复现原来的测试集，脚本先用 GroupShuffleSplit 恢复当时的行序，再合并两块，所有 7,302 条记录共同参与下一步抽样。
4. 按 PCE 每 2 个百分点分箱，从 `[0, 2)` 到 `[16, 18)`，最后一箱为 `[18, +∞)`。使用 `StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` 划分训练集和测试集。再按索引排序并核对两组样本编号。
5. 模型仅接收输入特征和训练标签。测试标签留给评分函数。DOI 和样本编号不进入模型。

按记录分层允许同一论文或相同给受体组合同时出现在两边。测试集中有 1,342 条记录的给受体组合已在训练集中出现。这组结果衡量同一数据分布下的预测表现，不能直接推断全新分子的预测能力。

## 特征与训练

所有模型使用给受体配比、添加剂体积分数、共混浓度、活性层厚度、退火温度、退火时间、溶剂、添加剂、旋涂转速，以及供体和受体各自的聚合物标记。旋涂转速拆成起始转速、末段转速和阶段数。溶剂与添加剂统一别名，区分未报告和明确无添加剂。

- **Morgan** 通过 RDKit 从两侧 SMILES 分别计算半径 2、含手性信息的 1,024 位指纹。
- **CDK** 使用 CDK 2.13 的 `Fingerprinter(1024, 8)`，供体和受体分别计算 1,024 位路径指纹。
- **Chemprop** 两侧各使用一个深度为 3、隐藏维度为 128 的有向键消息传递网络。用训练集 PCE 和工艺特征监督训练 40 轮，批大小为 128。取均值池化后的分子向量，拼接经处理的工艺特征与聚合物标记后拟合 LightGBM。训练从随机初始化开始。
- **005** 省去分子向量，增加器件结构、电子与空穴传输层材料、厚度及浓度、器件面积、供受体各自浓度、溶剂蒸气退火条件和真空退火时间。

分子特征依据训练集去除常量列。指纹模型中的 LightGBM 和 CatBoost 直接处理类别变量。其他入口在训练集拟合中位数填补、缺失标记、标准化和独热编码，再应用到测试集。模型超参数固定，运行时不搜索参数。

原表、逐条预测及模型权重均不随代码分发。
