# 实验脚本

这里保存训练和特征处理的脚本快照。目录名按评估协议和模型类型重新整理，原始结果表统一放在 `results/tables/`。

## 入口

| 任务 | 脚本 |
| --- | --- |
| 合并表和折外预测 | `experiments/train_pooled.py` |
| 按论文留出 | `experiments/holdout/train_holdout.py` |
| 固定配置调优和重拟合 | `experiments/holdout/tuning/search.py`、`refit.py` |
| 传统模型比较 | `experiments/holdout/estimators/compare.py` |
| CDK 指纹 | `experiments/holdout/cdk/compare_cdk.py` |
| PCE 分层重复划分 | `experiments/holdout/stratified/compare_stratified.py` |
| Morgan 和 CDK 配对 | `experiments/holdout/fingerprint_comparison/compare_morgan.py` |
| Chemprop 编码 | `experiments/molecular/run_chemprop.py` |
| Chemprop 维度比较 | `experiments/molecular/dimensions/compare.py` |
| 双新分子测试 | `experiments/molecular/unseen/fit.py`、`evaluate.py` |
| 扩展工艺特征 | `experiments/molecular/featureset/score.py` |
| 联合推荐中的 PCE 正向评分 | `experiments/molecular/transfer/forward.py` |

## 注意

脚本保留了原实验中的输入列、划分和随机种子。仓库没有打包原始工作簿，重新训练前需要按 `docs/data_sources.md` 准备数据，并检查脚本中的输入路径。保存的结果可直接用 `tools/verify.py` 复核，不需要重新训练。
