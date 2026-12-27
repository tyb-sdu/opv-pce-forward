# 有机光伏器件 PCE 预测

用两张实验表中的材料和工艺信息预测有机光伏器件的最高光电转换效率 `PCE_max_percent`。将 7,302 条有效记录按实测 PCE 分层，一次划分为 80% 的训练集和 20% 的测试集。8 个模型使用相同的 5,841 条训练记录和 1,461 条测试记录。

## 测试集结果

Pearson r 衡量预测值与实测值的线性相关程度。MAE 表示预测值平均偏离实测值多少个 PCE 百分点。

| 编号 | 分子表示或输入 | 回归模型 | Pearson r | MAE | 训练脚本 |
| --- | --- | --- | ---: | ---: | --- |
| 001 | Chemprop 供体和受体各 128 维 | LightGBM | 0.92 | 1.38 | [001_chemprop_lightgbm.py](train/001_chemprop_lightgbm.py) |
| 002 | Morgan | LightGBM | 0.90 | 1.62 | [002_morgan_lightgbm.py](train/002_morgan_lightgbm.py) |
| 003 | CDK 路径指纹 | CatBoost | 0.89 | 1.69 | [003_cdk_catboost.py](train/003_cdk_catboost.py) |
| 004 | Morgan | GBRT | 0.88 | 1.79 | [004_morgan_gbrt.py](train/004_morgan_gbrt.py) |
| 005 | 工艺、聚合物标记与器件信息 | ExtraTrees | 0.88 | 1.58 | [005_device_extratrees.py](train/005_device_extratrees.py) |
| 006 | Morgan | CatBoost | 0.87 | 1.86 | [006_morgan_catboost.py](train/006_morgan_catboost.py) |
| 007 | CDK 路径指纹 | Elastic Net | 0.85 | 2.01 | [007_cdk_elasticnet.py](train/007_cdk_elasticnet.py) |
| 008 | Morgan | Elastic Net | 0.82 | 2.23 | [008_morgan_elasticnet.py](train/008_morgan_elasticnet.py) |

**模型 001 的复现结果**　Chemprop 在 RTX 5090 上启用 PyTorch 确定性算法，重复训练得到相同的逐条预测。早期实验的 MAE 为 1.39，本版为 1.38。更换硬件、CUDA 或软件版本，结果可能略有不同。

## 准备数据

在仓库根目录新建 `data/`，放入以下两张 Excel 原表。请保留文件名和原始内容，编辑或另存后程序可能无法识别。

| 文件名 | 有效记录 |
| --- | ---: |
| `OPV_database_b02_renormalized.xlsx` | 6,265 |
| `2025.1-2026.7终.xlsx` | 1,037 |

也可以把原表留在原处，运行训练脚本时加上 `--data-dir "/path/to/workbooks"`，将路径换成两张表所在的目录。

## 训练与复核

以下命令在仓库根目录执行，测试环境为 Ubuntu 24.04 和 Python 3.12.3。每个脚本都从原表开始训练，无需其他模型的输出、预训练权重或额外实验数据。

### 以 002 Morgan + LightGBM 为例

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train/002_morgan_lightgbm.py
python verify.py 002
```

训练完成后，`outputs/002/predictions.csv` 保存测试集每条记录的编号、实测值和预测值，`outputs/002/metrics.json` 保存样本数、Pearson r 和 MAE。再次运行同一个模型会更新这两个文件。若要保留多次结果，可在训练和复核命令中用 `--output-dir` 指定相同的新目录。

### 运行其他模型

将上例中的脚本名和编号换成表中对应的内容。以下三个模型还需要额外的软件。

- **001 Chemprop + LightGBM** 使用 Chemprop 2.3.1 和 PyTorch 2.9.1，参考结果使用 CUDA 12.8。运行前安装 [Chemprop 依赖](requirements-chemprop.txt)。没有可用的 NVIDIA GPU 时可在训练命令后加 `--device cpu`。
- **003、007 CDK 路径指纹** 需要 Java 17。可用 `java -version` 检查，或将 `OPV_JAVA_HOME` 指向 Java 17 的安装目录。首次运行会从 Maven Central 下载 [Java 依赖](train/opv/cdk_checksums.txt)。指纹在运行脚本的机器上计算，原表和 SMILES 不会上传。

```bash
python -m pip install -r requirements-chemprop.txt
python train/001_chemprop_lightgbm.py
python verify.py 001
```

### 一次运行全部模型

安装上述依赖并准备好 Java 17 后，在 Bash 中执行以下命令。

```bash
(
    set -e
    for model in train/00[1-8]_*.py; do
        python "$model"
    done
    python verify.py all
)
```

[verify.py](verify.py) 先确认测试样本、顺序和实测 PCE 与原实验一致，再根据逐条预测重算 Pearson r 和 MAE，并与上表及运行结果核对到小数点后两位。

## 数据划分

1. 依次读取两张原表的第一张工作表，合并后得到 7,310 条记录。按合并顺序编号，去掉 8 条缺少有效 PCE 的记录，保留其余记录的原编号。
2. 行顺序会影响抽样结果。[数据处理脚本](train/opv/data.py) 通过 DOI 恢复原实验分层前的行顺序，随后对全部 7,302 条记录统一抽样。
3. 每 2 个 PCE 百分点划为一组，从 `[0, 2)` 到 `[16, 18)`，最后一组为 `[18, +∞)`。各组约 80% 的记录用于训练，剩余约 20% 用于测试。划分参数已写入脚本，每次运行都使用相同的样本。
4. 训练时只使用输入特征和训练集标签。测试集 PCE 用于评分，DOI 和样本编号不参与预测。

测试集的 1,461 条记录中，有 1,342 条使用的给受体组合也出现在训练集中。因此，表中成绩主要反映模型对已知材料组合的预测表现，不能直接用于判断全新分子的预测能力。

## 特征与训练

所有模型使用给受体配比、添加剂体积分数、共混浓度、活性层厚度、退火温度、退火时间、溶剂、添加剂、旋涂转速，以及供体和受体各自的聚合物标记。旋涂转速拆成起始转速、末段转速和阶段数。溶剂与添加剂统一别名，区分未报告和明确无添加剂。

- **Morgan** 通过 RDKit 从两侧 SMILES 分别计算半径 2、含手性信息的 1,024 位指纹。
- **CDK** 使用 CDK 2.13 的 `Fingerprinter(1024, 8)`，供体和受体分别计算 1,024 位路径指纹。
- **Chemprop** 两侧各使用一个深度为 3、隐藏维度为 128 的有向键消息传递网络。用训练集 PCE 和工艺特征监督训练 40 轮，批大小为 128。取均值池化后的分子向量，拼接经处理的工艺特征与聚合物标记后拟合 LightGBM。训练从头开始。
- **005** 省去分子向量，增加器件结构、电子与空穴传输层材料、厚度及浓度、器件面积、供受体各自浓度、溶剂蒸气退火条件和真空退火时间。

训练集中取值相同的分子特征列会被删除。指纹模型中的 LightGBM 和 CatBoost 直接处理类别变量。其他入口在训练集拟合中位数填补、缺失标记、标准化和独热编码，再应用到测试集。模型超参数固定，运行时不搜索参数。
