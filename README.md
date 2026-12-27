# 有机光伏器件 PCE 预测

将 7,302 条有效记录按实测 PCE 分层，一次划分为 80% 的训练集和 20% 的测试集。8 个模型使用相同的 5,841 条训练记录和 1,461 条测试记录。

## 测试集结果

Pearson r 衡量预测值与实测值的线性相关程度。MAE 表示预测值平均偏离实测值多少个 PCE 百分点。

<table>
  <thead>
    <tr><th>编号</th><th>分子表示或输入</th><th>回归模型</th><th>Pearson r</th><th>MAE</th><th>训练脚本</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>001</td>
      <td>Chemprop 供体和受体各 128 维</td>
      <td>LightGBM</td>
      <td align="right">0.92</td>
      <td align="right">1.38</td>
      <td><a href="train/001_chemprop_lightgbm.py">001_chemprop_lightgbm.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>002</td>
      <td>Morgan</td>
      <td>LightGBM</td>
      <td align="right">0.90</td>
      <td align="right">1.62</td>
      <td><a href="train/002_morgan_lightgbm.py">002_morgan_lightgbm.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>003</td>
      <td>CDK 路径指纹</td>
      <td>CatBoost</td>
      <td align="right">0.89</td>
      <td align="right">1.69</td>
      <td><a href="train/003_cdk_catboost.py">003_cdk_catboost.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>004</td>
      <td>Morgan</td>
      <td>GBRT</td>
      <td align="right">0.88</td>
      <td align="right">1.79</td>
      <td><a href="train/004_morgan_gbrt.py">004_morgan_gbrt.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>005</td>
      <td>工艺、聚合物标记与器件信息</td>
      <td>ExtraTrees</td>
      <td align="right">0.88</td>
      <td align="right">1.58</td>
      <td><a href="train/005_device_extratrees.py">005_device_extratrees.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>006</td>
      <td>Morgan</td>
      <td>CatBoost</td>
      <td align="right">0.87</td>
      <td align="right">1.86</td>
      <td><a href="train/006_morgan_catboost.py">006_morgan_catboost.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>007</td>
      <td>CDK 路径指纹</td>
      <td>Elastic Net</td>
      <td align="right">0.85</td>
      <td align="right">2.01</td>
      <td><a href="train/007_cdk_elasticnet.py">007_cdk_elasticnet.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>008</td>
      <td>Morgan</td>
      <td>Elastic Net</td>
      <td align="right">0.82</td>
      <td align="right">2.23</td>
      <td><a href="train/008_morgan_elasticnet.py">008_morgan_elasticnet.py</a></td>
    </tr>
  </tbody>
</table>

## 准备数据

在仓库根目录新建 `data/`，放入以下两张 Excel 原表。请保留文件名和原始内容，编辑或另存后程序可能无法识别。

<table>
  <thead>
    <tr><th>文件名</th><th>有效记录</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>OPV_database_b02_renormalized.xlsx</td>
      <td align="right">6,265</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>2025.1-2026.7终.xlsx</td>
      <td align="right">1,037</td>
    </tr>
  </tbody>
</table>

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

## 特征与训练

所有模型使用给受体配比、添加剂体积分数、共混浓度、活性层厚度、退火温度、退火时间、溶剂、添加剂、旋涂转速，以及供体和受体各自的聚合物标记。旋涂转速拆成起始转速、末段转速和阶段数。溶剂与添加剂统一别名，区分未报告和明确无添加剂。

- **Morgan** 通过 RDKit 从两侧 SMILES 分别计算半径 2、含手性信息的 1,024 位指纹。
- **CDK** 使用 CDK 2.13 的 `Fingerprinter(1024, 8)`，供体和受体分别计算 1,024 位路径指纹。
- **Chemprop** 两侧各使用一个深度为 3、隐藏维度为 128 的有向键消息传递网络。用训练集 PCE 和工艺特征监督训练 40 轮，批大小为 128。取均值池化后的分子向量，拼接经处理的工艺特征与聚合物标记后拟合 LightGBM。训练从头开始。
- **005** 省去分子向量，增加器件结构、电子与空穴传输层材料、厚度及浓度、器件面积、供受体各自浓度、溶剂蒸气退火条件和真空退火时间。
