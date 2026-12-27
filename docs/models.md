# 模型文件

## 清单

`manifest.csv` 是模型文件的唯一索引，包含：

- 文件路径
- 模型类型
- 字节数
- SHA-256
- 使用该模型的实验编号
- 训练时生成的文件位置（训练入口见 [逐次记录](../results/metrics.csv)）

## 文件分组

### holdout

按论文留出的七个调优模型：

- Ridge
- ElasticNet
- ExtraTrees
- GBRT
- LightGBM
- CatBoost
- XGBoost

### stratified/base

PCE 分层留出的基础 Chemprop 128 维编码器和 ExtraTrees 回归器。

### stratified/dimensions

Chemprop 每个分子 64、128、256、300、512、1024 和 2048 维的两套训练规则。每套包含编码器和 ExtraTrees 回归器。

### stratified/expanded

工艺特征扩展实验保留了单独训练的编码器。相关方案的下游回归器没有留存。

### unseen

供体和受体都未出现在训练集的 Morgan、Chemprop 128 维和 Chemprop 2048 维模型。

## 加载原则

- `.joblib` 保存回归器和工艺特征变换器。
- `.pt` 保存 Chemprop 编码器参数和网络尺寸。
- 读取权重后要检查 `manifest.csv` 的 SHA-256。
- 预测时必须使用同一划分、同一特征列和同一缺失值处理方式。
- 不同测试集的分数不能直接横向比较，先看 `results/metrics.csv` 的 `protocol` 和 `n`。

模型文件使用 Git LFS 管理，克隆仓库后需要执行 `git lfs pull`。
