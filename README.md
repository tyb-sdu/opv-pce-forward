# 有机光伏器件的 PCE 预测

给定供体、受体和制备条件，预测器件的光电转换效率（PCE）。两份实验表合并后得到 7,302 条有效记录，涉及 1,415 对给受体、676 篇论文。目标列为 `PCE_max_percent`。

[实验目录](results/cases.csv) · [逐次成绩](results/metrics.csv) · [模型权重](models/manifest.csv) · [数据说明](#数据与输入特征) · [训练脚本](#训练与评估脚本)

当前归档保留 245 种配置。此前已按种子 42 的留出测试成绩移除 Pearson r 超过 0.90 的配置。本次单独加入 Chemprop 128 维 + LightGBM（S053）。所有成绩指标统一显示两位小数，逐条预测保留原始精度供复算。

## 同一测试集上的模型比较

下表使用同一次 PCE 分层划分（种子 42），训练 5,841 条，测试 1,461 条。MAE 的单位为 PCE 百分点。

| 编号 | 模型 | 工艺输入 | Pearson r | MAE |
| --- | --- | --- | ---: | ---: |
| S053 | Chemprop 128 维 + LightGBM | 基础 | 0.92 | 1.39 |
| S019 | Morgan + LightGBM | 基础 | 0.90 | 1.62 |
| S005 | CDK + CatBoost | 基础 | 0.89 | 1.69 |
| S003 | Morgan + GBRT | 基础 | 0.88 | 1.79 |
| S038 | ExtraTrees | 工艺与器件信息 | 0.88 | 1.58 |
| S006 | Morgan + CatBoost | 基础 | 0.87 | 1.86 |
| S007 | CDK + Elastic Net | 基础 | 0.85 | 2.01 |
| S016 | Morgan + Elastic Net | 基础 | 0.82 | 2.23 |

S053 沿用原训练集拟合的 Chemprop 编码器，给体和受体各 128 维。训练和测试使用与 S019 相同的记录，仅分子表示和对应回归模型不同。[S053 成绩](results/tables/molecular/chemprop_lightgbm/test_scores.csv) · [训练设置](results/tables/molecular/chemprop_lightgbm/protocol.json)

基础输入包括两项聚合物标记，以及给受体配比、添加剂比例、共混浓度、活性层厚度、退火温度与时间、溶剂、添加剂和旋涂转速。S038 使用工艺和器件信息，未加入分子向量。

<img src="results/figures/stratified-chemprop-lightgbm-single.png" alt="Chemprop + LightGBM 在分层测试集上的实测与预测 PCE" width="420">

<img src="results/figures/stratified-morgan-lightgbm-single.png" alt="分层测试集上 LightGBM 的实测与预测 PCE" width="420">
<img src="results/figures/stratified-morgan-catboost-single.png" alt="分层测试集上 CatBoost 的实测与预测 PCE" width="420">

## 供体和受体均未参与训练

严格划分保留 5,400 条训练记录和 1,350 条测试记录，另有 552 条未参与。训练集与测试集没有共同论文或共同分子，供受体角色互换也计入重叠检查。[划分核查](results/tables/molecular/unseen/checks.json) · [全部 5 组结果](results/tables/molecular/unseen/summary.csv)

| 编号 | 分子表示 | 回归器 | Pearson r | MAE |
| --- | --- | --- | ---: | ---: |
| U001 | Morgan 1,024 位 | ExtraTrees | 0.80 | 2.63 |
| U002 | Chemprop 128 维，40 轮 | ExtraTrees | 0.79 | 2.82 |
| U004 | Chemprop 2,048 维，40 轮 | ExtraTrees | 0.77 | 2.64 |

按论文留出的独立实验使用 6,048 条训练记录与 1,254 条测试记录。共轭核心与完整 CDK 参照模型的组合 D131 在这次划分中取得 r = 0.82，MAE = 2.35。分层留出允许同一材料体系出现在训练集和测试集，三种划分的成绩应分别解读。

## 仓库结构

| 目录 / 文件 | 内容 |
| --- | --- |
| [experiments/](experiments/) | 数据准备、特征编码、模型训练和评估脚本 |
| [models/](models/) | 已保存的模型权重与清单 |
| [results/](results/) | 评估成绩、预测记录、验证表和散点图 |
| [tools/](tools/) | 结果复算与权重核查工具 |
| [dataset_sources.json](dataset_sources.json) | 原始数据文件名、有效记录数与归档哈希 |

## 数据与输入特征

| 原始表格 | 有效 PCE 记录 |
| --- | ---: |
| OPV_database_b02_renormalized.xlsx | 6,265 |
| 2025.1-2026.7终.xlsx | 1,037 |
| **合计** | **7,302** |

两张表统一参与主实验。预测目标为 `PCE_max_percent`。供体和受体分别编码，聚合物标记作为独立特征。基础工艺字段见首页模型对比，扩展输入还包括器件结构、传输层材料及制备条件、器件面积、给受体各自浓度和其他退火条件。部分早期对照包含二维分子描述符、器件特征和相似度核模型，具体输入见 [cases.csv](results/cases.csv)。Chemprop 编码器从训练集开始训练，未使用预训练权重。

原始工作簿需自行准备。Git 仓库忽略 Excel 文件。训练前应核对原始文件哈希、所需列与缺失值处理，并按具体脚本要求配置文件位置。例如 [Chemprop 数据准备](experiments/molecular/prepare.py) 读取脚本旁的 `data/normalized.xlsx` 和 `data/recent.xlsx`。

<details>
<summary>原始文件与实验快照校验</summary>

| 文件 | SHA-256 |
| --- | --- |
| 表 1 的归档哈希 | `8e9fc1f8a933cddad21e1b3678d633343cc8cb81dabd1f29ec0a08aa06de3c83` |
| 表 2 | `bf9f3aea1fbd9a4156f93a9f77e729cece3a62ddb86da34efa5ecf4b5dfc8f0b` |
| 表 1 的归一化输入快照 | `97d88653ebe3a13f86ab968175de77ede7c2b960f94e77c36e843ea81210e138` |

表 1 的归一化快照用于 Chemprop 实验的准备阶段。两张表的归档信息亦见 [dataset_sources.json](dataset_sources.json)。

</details>

## 实验配置与评估协议

245 种配置中，193 种属于两表合并后的主实验，50 种属于早期单表或跨表实验，2 种用于工艺推荐研究中的正向预测。

| 协议 | 配置数 |
| --- | ---: |
| 按论文留出 | 145 |
| PCE 分层留出 | 8 |
| 按论文五折折外 | 31 |
| 早期分表留出 | 22 |
| 早期单表折外 | 17 |
| 年份留出 | 11 |
| 划分与剔除对照 | 4 |
| 给受体均未见 | 5 |
| 联合推荐中的正向评分 | 2 |

不同随机种子的结果分别记录。例如 S019 在种子 42 的 Pearson r 为 0.90，五次划分的平均值为 0.89。五折折外评估由各折的留出预测合并得到。

<details>
<summary>全部模型名称及配置数量</summary>

下列名称沿用 `cases.csv` 的 `model` 字段。

- Chemprop 128 维 + LightGBM（1 种配置）

- CatBoost（12 种配置）
- Ridge（8 种配置）
- GBRT（8 种配置）
- ExtraTrees（8 种配置）
- XGBoost（8 种配置）
- ElasticNet（7 种配置）
- LightGBM（7 种配置）
- Blend（4 种配置）
- Tanimoto_KRR（4 种配置）
- Blend_diverse（3 种配置）
- Blend_device（3 种配置）
- XGB_2D_device（3 种配置）
- XGB_2D_device_recent_weight（3 种配置）
- Cat_2D_device（3 种配置）
- Blend_baseline（3 种配置）
- Cat_2D_device_ID（3 种配置）
- Cat_2D（3 种配置）
- HistGBR（2 种配置）
- RandomForest（2 种配置）
- Fixed_average_with_previous_best（2 种配置）
- LightGBM_imputed_aux（2 种配置）
- LightGBM_imputed（2 种配置）
- XGBoost_imputed（2 种配置）
- Ridge_blended_imputation（2 种配置）
- Ridge_imputed（2 种配置）
- Chemprop 128 维（2 种配置）
- Chemprop 2048 维（2 种配置）
- LightGBM（Morgan）（2 种配置）
- Median（2 种配置）
- Base_XGBoost（2 种配置）
- GBRT_original_Morgan（1 种配置）
- CatBoost_CDK（1 种配置）
- CatBoost_Morgan（1 种配置）
- ElasticNet_CDK（1 种配置）
- process_only_QMLACV_none（1 种配置）
- BayesianRidge（1 种配置）
- MLP（1 种配置）
- AdaBoost（1 种配置）
- exactRidge_morgan_cdk8_450（1 种配置）
- poly_ridge_350（1 种配置）
- radius3_XGBoost（1 种配置）
- count3_LightGBM（1 种配置）
- radius3_LightGBM（1 种配置）
- wide_direct_CatBoost（1 种配置）
- identity_CatBoost_morgan（1 种配置）
- MLP_multi（1 种配置）
- MLP_cdk（1 种配置）
- Global_blend（1 种配置）
- Coverage_blend（1 种配置）
- Process_coverage_blend（1 种配置）
- Calibrated_blend（1 种配置）
- New_and_prior_blend（1 种配置）
- Equal_blend_with_previous_best（1 种配置）
- New_blend（1 种配置）
- DOI_XGBoost_0_40（1 种配置）
- DOI_LightGBM_1_40（1 种配置）
- DOI_LightGBM_1_12（1 种配置）
- bilinear_cdk8_32（1 种配置）
- bilinear_morgan_cdk8_32（1 种配置）
- DOI_bilinear_8_16（1 种配置）
- cdk_additive（1 种配置）
- XGBoost_roles_residual（1 种配置）
- CatBoost_roles_residual（1 种配置）
- multi_additive（1 种配置）
- LightGBM_roles_residual（1 种配置）
- Average_with_previous_best（1 种配置）
- multi_adaptive_scale（1 种配置）
- Role_ensemble（1 种配置）
- multi_with_pair（1 种配置）
- multi_robust（1 种配置）
- LightGBM_roles（1 种配置）
- multi_paper_adjusted（1 种配置）
- morgan_additive（1 种配置）
- XGBoost_roles_shallow（1 种配置）
- CatBoost_roles（1 种配置）
- LightGBM_roles_shallow（1 种配置）
- XGBoost_roles（1 种配置）
- Unfolded_Ridge_exact_id_r2（1 种配置）
- Unfolded_with_previous（1 种配置）
- Unfolded_XGBoost_r2（1 种配置）
- Unfolded_Ridge_exact_id_r3（1 种配置）
- Unfolded_LightGBM_r2（1 种配置）
- Unfolded_Ridge_r2（1 种配置）
- Unfolded_Ridge_r3（1 种配置）
- Unfolded_train_selected_average（1 种配置）
- Unfolded_XGBoost_r3（1 种配置）
- Unfolded_Ridge_binary_r3（1 种配置）
- Unfolded_LightGBM_r3（1 种配置）
- Unfolded_LightGBM_binary_r3（1 种配置）
- Graph_residual_conservative（1 种配置）
- Fixed_CDK_graph_blend（1 种配置）
- Graph_and_CDK（1 种配置）
- Graph_residual（1 种配置）
- Graph_only（1 种配置）
- rank0_weight0_alpha280（1 种配置）
- rank0_weight0_alpha160（1 种配置）
- Contrast_and_CDK_equal_blend（1 种配置）
- Train_selected_average（1 种配置）
- rank0_weight1_alpha160（1 种配置）
- rank0_weight1_alpha280（1 种配置）
- rank0_weight3_alpha160（1 种配置）
- rank0_weight3_alpha280（1 种配置）
- rank0_weight8_alpha160（1 种配置）
- rank0_weight8_alpha280（1 种配置）
- rank12_weight0_alpha280（1 种配置）
- rank12_weight0_alpha160（1 种配置）
- rank12_weight1_alpha280（1 种配置）
- rank12_weight1_alpha160（1 种配置）
- rank12_weight3_alpha280（1 种配置）
- rank12_weight3_alpha160（1 种配置）
- rank12_weight8_alpha280（1 种配置）
- rank12_weight8_alpha160（1 种配置）
- Fixed_average_with_reference（1 种配置）
- Whole_CDK_smooth_2（1 种配置）
- Core3_ridge_smooth（1 种配置）
- Core1_full_smooth（1 种配置）
- Whole_CDK_smooth_5（1 种配置）
- Training_selected_ensemble（1 种配置）
- Core1_ridge_smooth（1 种配置）
- LightGBM_core1（1 种配置）
- LightGBM_core3（1 种配置）
- XGBoost_core3_full（1 种配置）
- XGBoost_core1_full（1 种配置）
- LightGBM_core1_full（1 种配置）
- molecule_fingerprints_plus_exact_ids（1 种配置）
- molecules_plus_process_availability_and_polymer_flags（1 种配置）
- process_and_polymer_flags（1 种配置）
- Morgan 1024 位（1 种配置）
- Ensemble（1 种配置）
- CatBoost_Extended（1 种配置）
- CatBoost_Extended_ID（1 种配置）
- XGBoost_Extended（1 种配置）
- CatBoost_Molecule_Only（1 种配置）
- CatBoost_Process_Only（1 种配置）
- Refined_Ensemble_with_Bands（1 种配置）
- Refined_Ensemble（1 种配置）
- CatBoost_DOI_Weighted（1 种配置）
- CatBoost_Refined（1 种配置）
- MultiKernel_SVR（1 种配置）
- MultiKernel_Ridge（1 种配置）
- CatBoost_PCE_Bands（1 种配置）
- XGBoost_Refined（1 种配置）
- Ensemble_with_Analogues（1 种配置）
- CatBoost_with_Analogues（1 种配置）
- Nearest_Experimental_Analogues（1 种配置）
- LightGBM_regularized（1 种配置）
- CatBoost_depth7（1 种配置）
- LinearSVR（1 种配置）
- PLSRegression（1 种配置）
- row_plain（1 种配置）
- doi_size_matched（1 种配置）
- doi_purge（1 种配置）
- pair_purge（1 种配置）
- Base_CatBoost（1 种配置）
- Base_CatBoost 校准后（1 种配置）
- Base_XGBoost 校准后（1 种配置）
- Cat_2D_device 校准后（1 种配置）
- Blend_diverse 校准后（1 种配置）

</details>

## 训练与评估脚本

训练脚本保存原实验的输入列、参数、划分与随机种子。部分历史实验的代码也用于复现后续方案。本仓库的当前归档成绩以 `results/cases.csv` 和 `results/metrics.csv` 为准。

| 任务 | 脚本 |
| --- | --- |
| 合并表和折外预测 | [experiments/train_pooled.py](experiments/train_pooled.py) |
| 按论文留出 | [experiments/holdout/train_holdout.py](experiments/holdout/train_holdout.py) |
| 固定配置调优和重拟合 | [experiments/holdout/tuning/search.py](experiments/holdout/tuning/search.py)、[experiments/holdout/tuning/refit.py](experiments/holdout/tuning/refit.py) |
| 传统模型比较 | [experiments/holdout/estimators/compare.py](experiments/holdout/estimators/compare.py) |
| CDK 指纹 | [experiments/holdout/cdk/compare_cdk.py](experiments/holdout/cdk/compare_cdk.py) |
| PCE 分层重复划分 | [experiments/holdout/stratified/compare_stratified.py](experiments/holdout/stratified/compare_stratified.py) |
| Morgan 和 CDK 配对 | [experiments/holdout/fingerprint_comparison/compare_morgan.py](experiments/holdout/fingerprint_comparison/compare_morgan.py) |
| Chemprop + LightGBM | [experiments/molecular/fit_chemprop_lightgbm.py](experiments/molecular/fit_chemprop_lightgbm.py) |
| Chemprop 编码 | [experiments/molecular/run_chemprop.py](experiments/molecular/run_chemprop.py) |
| Chemprop 维度比较 | [experiments/molecular/dimensions/compare.py](experiments/molecular/dimensions/compare.py) |
| 双新分子测试 | [experiments/molecular/unseen/fit.py](experiments/molecular/unseen/fit.py)、[experiments/molecular/unseen/evaluate.py](experiments/molecular/unseen/evaluate.py) |
| 扩展工艺特征 | [experiments/molecular/featureset/score.py](experiments/molecular/featureset/score.py) |
| 联合推荐中的 PCE 正向评分 | [experiments/molecular/transfer/forward.py](experiments/molecular/transfer/forward.py) |

重新训练前需要准备原始工作簿，核对脚本中的输入路径及对应数据版本。仅核查已保存的成绩可直接运行 `tools/verify.py`。

## 结果文件与查找方法

| 文件 | 说明 |
| --- | --- |
| [metrics.csv](results/metrics.csv) | 289 组去重后的逐次预测结果 |
| [cases.csv](results/cases.csv) | 245 种模型配置及多种子归并结果 |
| [references.csv](results/references.csv) | 350 条历史评分记录及重复引用关系 |
| [validation.csv](results/validation.csv) | 739 条训练阶段内部验证记录 |
| [predictions/](results/predictions/) | 286 组有逐条预测的结果，按协议压缩 |
| [tables/](results/tables/) | 各实验目录中的原始评分表和核查表 |
| [figures/](results/figures/) | 实测与预测 PCE 散点图 |

- `case_id` 标识实验配置，`run_id` 标识一次评估。先在 `cases.csv` 查配置，再在 `metrics.csv` 通过 `case_id` 查看各次结果。
- `pearson_r` 为真实与预测 PCE 的 Pearson 相关系数，`mae` 和 `rmse` 的单位为 PCE 百分点，`r2` 为决定系数，`n` 为该次评估样本数。
- 同一测试集、真实值和预测向量重复出现时，`metrics.csv` 保存一个正式运行编号。历史记录通过 `references.csv` 的 `canonical_run` 对应正式编号。
- `predictions/` 中的压缩 CSV 使用 `run_id` 与成绩关联。 `row_id` 是归档时重新编号的样本标识，`fold` 记录原实验提供的折号。空白的 Pearson r 表示常数预测使相关系数无定义。

289 组评分中有 286 组保留逐条预测，共 628,450 行。其余三组输入消融只保留汇总值。

## 模型权重

[models/manifest.csv](models/manifest.csv) 记录权重路径、类型、字节数、SHA-256、对应实验编号（`used_by`）和原训练输出位置。

目前保留 5 个编码器和 13 个回归器，共 18 个权重文件。14 种配置可由留存的模型或其组合恢复。

| 类型 | 配置数 |
| --- | ---: |
| no-weights | 231 |
| estimator | 8 |
| encoder+estimator | 5 |
| ensemble | 1 |

| 模型目录 | 内容 |
| --- | --- |
| [models/holdout/](models/holdout/) | 按论文留出的 Ridge、ElasticNet、ExtraTrees、GBRT、LightGBM、CatBoost、XGBoost |
| [models/stratified/chemprop128_lightgbm/](models/stratified/chemprop128_lightgbm/) | Chemprop 128 维编码器与 LightGBM 回归器（S053） |
| [models/unseen/](models/unseen/) | 供受体均未见过的 Morgan、Chemprop 128 维和 2048 维模型 |

`.joblib` 保存回归器及工艺特征变换器，`.pt` 保存 Chemprop 编码器的网络参数和尺寸。加载时先检查权重哈希，再按原实验的特征列和缺失值处理方式生成输入。模型文件通过 Git LFS 管理。权重复核需使用受信任的原训练目录及中间输入，可参考 [tools/README.md](tools/README.md)。

## 运行环境

实验在 NVIDIA GeForce RTX 5090 服务器上训练。主要环境版本如下。

| 包 | 版本 |
| --- | --- |
| Python | 3.12 |
| PyTorch | 2.9.1 |
| Chemprop | 2.3.1 |
| Lightning | 2.6.6 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.6 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |
| LightGBM | 4.7.0 |
| CatBoost | 1.2.10 |
| XGBoost CPU | 3.4.1 |
| RDKit | 传统模型 2026.9.3，Chemprop 环境 2026.9.2 |
| openpyxl | 3.1.5 |

CDK 实验使用 Java 17 和 CDK 2.13。重复运行 Chemprop 时，按对应环境配置 RDKit 2026.9.2、PyTorch 及 GPU 环境。只复算已归档的成绩时，Python 3.11 或更高版本的标准库即可。

<details>
<summary>Python 依赖版本清单</summary>

以下为训练环境中记录的固定版本。复跑时，可将相应依赖写入本地 requirements 文件进行安装。

```text
numpy==2.5.3
pandas==3.0.6
scipy==1.18.1
joblib==1.6.0
scikit-learn==1.9.1
lightgbm==4.7.0
catboost==1.2.10
xgboost-cpu==3.4.1
rdkit==2026.9.3
openpyxl==3.1.5
torch==2.9.1
chemprop==2.3.1
lightning==2.6.6
matplotlib==3.11.2
pillow==10.2.0
```

</details>

## 复核

只下载代码和结果时可以先跳过 Git LFS 权重。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/tyb-sdu/opv-pce-forward.git
cd opv-pce-forward
python3 tools/verify.py
```

下载权重并检查文件哈希。

```bash
git lfs pull
python3 tools/verify.py --weights
```

核查工具会检查结果行数、每次评估的样本数量、逐条预测的重复样本、Pearson r、MAE、RMSE 和 R² 的复算、文件与脚本入口的引用，以及模型权重清单。更多用法见 [tools/README.md](tools/README.md)。
