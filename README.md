# 有机光伏器件 PCE 预测

将 7,302 条有效记录按实测 PCE 分层，一次划分为 80% 的训练集和 20% 的测试集。12 个模型使用相同的 5,841 条训练记录和 1,461 条测试记录。

## 测试集结果

Pearson r 衡量预测值与实测值的线性相关程度。MAE 表示预测值平均偏离实测值多少个 PCE 百分点。

### Chemprop

供体和受体各编码为 128 维向量，与工艺参数、聚合物标记拼接后，分别训练以下六种回归模型。[查看代码](train/chemprop_models) · [结果汇总](train/chemprop_models/results.csv)

<table>
  <thead>
    <tr><th>编号</th><th>回归模型</th><th>Pearson r</th><th>MAE</th><th>训练脚本</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>001</td>
      <td>LightGBM</td>
      <td align="right">0.92</td>
      <td align="right">1.38</td>
      <td><a href="train/chemprop_models/001_chemprop_lightgbm.py">001_chemprop_lightgbm.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>008</td>
      <td>Lasso</td>
      <td align="right">0.83</td>
      <td align="right">2.10</td>
      <td><a href="train/chemprop_models/008_chemprop_lasso.py">008_chemprop_lasso.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>009</td>
      <td>ElasticNet</td>
      <td align="right">0.84</td>
      <td align="right">2.08</td>
      <td><a href="train/chemprop_models/009_chemprop_elasticnet.py">009_chemprop_elasticnet.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>010</td>
      <td>Linear Regression</td>
      <td align="right">0.86</td>
      <td align="right">1.88</td>
      <td><a href="train/chemprop_models/010_chemprop_linear_regression.py">010_chemprop_linear_regression.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>011</td>
      <td>Decision Tree</td>
      <td align="right">0.87</td>
      <td align="right">1.73</td>
      <td><a href="train/chemprop_models/011_chemprop_decision_tree.py">011_chemprop_decision_tree.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>012</td>
      <td>Huber 回归</td>
      <td align="right">0.85</td>
      <td align="right">1.89</td>
      <td><a href="train/chemprop_models/012_chemprop_huber.py">012_chemprop_huber.py</a></td>
    </tr>
  </tbody>
</table>

Huber 回归在第 300 次迭代时仍未收敛，表中列出的是该次迭代结束时的测试结果。

### Morgan 和 CDK 分子指纹

<table>
  <thead>
    <tr><th>编号</th><th>分子指纹</th><th>回归模型</th><th>Pearson r</th><th>MAE</th><th>训练脚本</th></tr>
  </thead>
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
      <td>Morgan</td>
      <td>CatBoost</td>
      <td align="right">0.87</td>
      <td align="right">1.86</td>
      <td><a href="train/005_morgan_catboost.py">005_morgan_catboost.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>006</td>
      <td>CDK 路径指纹</td>
      <td>Elastic Net</td>
      <td align="right">0.85</td>
      <td align="right">2.01</td>
      <td><a href="train/006_cdk_elasticnet.py">006_cdk_elasticnet.py</a></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td>007</td>
      <td>Morgan</td>
      <td>Elastic Net</td>
      <td align="right">0.82</td>
      <td align="right">2.23</td>
      <td><a href="train/007_morgan_elasticnet.py">007_morgan_elasticnet.py</a></td>
    </tr>
  </tbody>
</table>

## 准备数据

在仓库根目录新建 `data/`，放入以下两张 Excel 原表。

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

## 训练

以下命令在仓库根目录执行，测试环境为 Ubuntu 24.04 和 Python 3.12.3。每个模型都有独立的训练脚本，选用相应的脚本即可从两张原表开始训练。

### 创建运行环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 运行 Chemprop 模型

安装 [Chemprop 依赖](requirements-chemprop.txt) 后，运行所选模型的脚本。以下以 008 Lasso 为例。

```bash
python -m pip install -r requirements-chemprop.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python train/chemprop_models/008_chemprop_lasso.py
```

运行 001 或 009–012 时，将最后一行的脚本名换成 [Chemprop 结果表](#chemprop) 中对应的文件名。测试环境使用 Chemprop 2.3.1、PyTorch 2.9.1 和 CUDA 12.8。使用 CPU 时，在命令末尾加上 `--device cpu`。

### 运行 Morgan 模型

002、004、005 和 007 使用基础环境即可运行。以下以 002 LightGBM 为例。

```bash
python train/002_morgan_lightgbm.py
```

### 运行 CDK 模型

003 和 006 需要 Java 17。可用 `java -version` 检查，或将 `OPV_JAVA_HOME` 指向 Java 17 的安装目录。首次运行会从 Maven Central 下载 [Java 依赖](train/opv/cdk_checksums.txt)。指纹在运行脚本的机器上计算，原表和 SMILES 不会上传。

```bash
python train/003_cdk_catboost.py
python train/006_cdk_elasticnet.py
```

### 一次运行全部模型

安装上述依赖并准备好 Java 17 后，在 Bash 中执行以下命令。

```bash
(
    set -e
    for model in train/chemprop_models/[0-9]*.py train/[0-9]*.py; do
        python "$model"
    done
)
```

### 查看结果

每个模型的输出按编号分别保存。以 008 Lasso 为例，`outputs/008/metrics.json` 记录样本数、Pearson r 和 MAE，`outputs/008/predictions.csv` 记录每个测试样本的编号、实测值和预测值。再次运行同一模型会更新这两个文件。

## 数据划分

1. 依次读取两张原表的第一张工作表，合并后得到 7,310 条记录。按合并顺序编号，去掉 8 条缺少有效 PCE 的记录，保留其余记录的原编号。
2. [数据处理脚本](train/opv/data.py) 先恢复原实验的记录顺序，再对全部 7,302 条记录按实测 PCE 分层抽样。
3. 每 2 个 PCE 百分点划为一组，从 `[0, 2)` 到 `[16, 18)`，最后一组为 `[18, +∞)`。各组约 80% 的记录用于训练，剩余约 20% 用于测试。每次运行使用相同的样本。
4. 训练时只使用输入特征和训练集标签。测试集 PCE 用于评分，文献标识和样本编号不参与预测。

## 特征与训练

所有模型使用给受体配比、添加剂体积分数、共混浓度、活性层厚度、退火温度、退火时间、溶剂、添加剂、旋涂转速，以及供体和受体各自的聚合物标记。旋涂转速拆成起始转速、末段转速和阶段数。溶剂与添加剂统一别名，区分未报告和明确无添加剂。

- **Morgan** 通过 RDKit 从两侧 SMILES 分别计算半径 2、含手性信息的 1,024 位指纹。
- **CDK** 使用 CDK 2.13 的 `Fingerprinter(1024, 8)`，供体和受体分别计算 1,024 位路径指纹。
- **Chemprop** 为供体和受体各训练一个深度为 3、隐藏维度为 128 的有向键消息传递网络。训练时结合工艺参数和聚合物标记，以训练集 PCE 为目标，从头训练 40 轮，每批 128 条记录。均值池化后拼接两侧分子向量，移除训练集中取值相同的列，再与工艺特征和聚合物标记合并。Lasso、ElasticNet、Linear Regression 和 Huber 回归使用训练集的均值和标准差对训练集、测试集进行标准化。
