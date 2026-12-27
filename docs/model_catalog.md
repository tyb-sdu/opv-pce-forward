# 模型目录

完整的配置列表在 results/cases.csv。results/metrics.csv 保留每次种子和分块结果，models/manifest.csv 保留有权重的模型文件。

共 293 种实验配置。28 种留有完整的估计器或可组合权重，12 种只留有编码器，253 种仅有代码与结果。文件与实验编号的对应关系见 [权重清单](../models/manifest.csv)。

## 按评估协议

| 协议 | 配置数 |
| --- | ---: |
| 按论文留出 | 145 |
| PCE分层留出 | 52 |
| 按论文五折折外 | 31 |
| 早期分表留出 | 22 |
| 早期单表折外 | 17 |
| 年份留出 | 11 |
| 划分与剔除对照 | 8 |
| 给受体均未见 | 5 |
| 联合推荐中的正向评分 | 2 |

## 权重类型

| 类型 | 配置数 |
| --- | ---: |
| no-weights | 253 |
| encoder+estimator | 19 |
| encoder-only | 12 |
| estimator | 8 |
| ensemble | 1 |

## 模型家族

以下名称直接取自结果台账，保持与原实验一致。
- CatBoost（13种配置）
- Ridge（9种配置）
- ExtraTrees（9种配置）
- LightGBM（8种配置）
- GBRT（8种配置）
- XGBoost（8种配置）
- ElasticNet（7种配置）
- Chemprop 128 维（4种配置）
- Chemprop 2048 维（4种配置）
- Blend（4种配置）
- Tanimoto_KRR（4种配置）
- HistGBR（3种配置）
- RandomForest（3种配置）
- Blend_diverse（3种配置）
- Blend_device（3种配置）
- XGB_2D_device（3种配置）
- XGB_2D_device_recent_weight（3种配置）
- Cat_2D_device（3种配置）
- Blend_baseline（3种配置）
- Cat_2D_device_ID（3种配置）
- Cat_2D（3种配置）
- Chemprop 64 维（2种配置）
- Chemprop 256 维（2种配置）
- Chemprop 300 维（2种配置）
- Chemprop 512 维（2种配置）
- Chemprop 1024 维（2种配置）
- Fixed_average_with_previous_best（2种配置）
- LightGBM_imputed_aux（2种配置）
- LightGBM_imputed（2种配置）
- XGBoost_imputed（2种配置）
- Ridge_blended_imputation（2种配置）
- Ridge_imputed（2种配置）
- LightGBM（Morgan）（2种配置）
- Median（2种配置）
- Base_XGBoost（2种配置）
- CDK_role_ridge（1种配置）
- CDK_selected_ensemble（1种配置）
- GBRT_original_Morgan（1种配置）
- XGBoost_tuned_Morgan（1种配置）
- CatBoost_CDK（1种配置）
- CatBoost_Morgan（1种配置）
- ElasticNet_CDK（1种配置）
- ExtraTrees_CDK（1种配置）
- HistGBR_CDK（1种配置）
- LightGBM_CDK（1种配置）
- RandomForest_CDK（1种配置）
- Train_only_blend（1种配置）
- RoleRidge（1种配置）
- Chemprop+ExtraTrees（1种配置）
- Joint_QMLACVR_none（1种配置）
- Chemprop_QMLACVR_none（1种配置）
- ChemD_MorganA_QMLACV_none（1种配置）
- Joint22_QMLACV_none（1种配置）
- Morgan_QMLACVR_none（1种配置）
- Joint_QMLACV_none（1种配置）
- Joint_QMLACV_spin（1种配置）
- Morgan_QMLACV_spin（1种配置）
- Morgan_QMLACV_none（1种配置）
- Chemprop_QMLACV_none（1种配置）
- BothChem_QMLACV_none（1种配置）
- Chemprop_QMLAV_none（1种配置）
- Chemprop22_QMLACV_none（1种配置）
- MorganD_ChemA_QMLACV_none（1种配置）
- Joint_base_none（1种配置）
- process_only_QMLACV_none（1种配置）
- BayesianRidge（1种配置）
- MLP（1种配置）
- AdaBoost（1种配置）
- exactRidge_morgan_cdk8_450（1种配置）
- poly_ridge_350（1种配置）
- radius3_XGBoost（1种配置）
- count3_LightGBM（1种配置）
- radius3_LightGBM（1种配置）
- wide_direct_CatBoost（1种配置）
- identity_CatBoost_morgan（1种配置）
- MLP_multi（1种配置）
- MLP_cdk（1种配置）
- Global_blend（1种配置）
- Coverage_blend（1种配置）
- Process_coverage_blend（1种配置）
- Calibrated_blend（1种配置）
- New_and_prior_blend（1种配置）
- Equal_blend_with_previous_best（1种配置）
- New_blend（1种配置）
- DOI_XGBoost_0_40（1种配置）
- DOI_LightGBM_1_40（1种配置）
- DOI_LightGBM_1_12（1种配置）
- bilinear_cdk8_32（1种配置）
- bilinear_morgan_cdk8_32（1种配置）
- DOI_bilinear_8_16（1种配置）
- cdk_additive（1种配置）
- XGBoost_roles_residual（1种配置）
- CatBoost_roles_residual（1种配置）
- multi_additive（1种配置）
- LightGBM_roles_residual（1种配置）
- Average_with_previous_best（1种配置）
- multi_adaptive_scale（1种配置）
- Role_ensemble（1种配置）
- multi_with_pair（1种配置）
- multi_robust（1种配置）
- LightGBM_roles（1种配置）
- multi_paper_adjusted（1种配置）
- morgan_additive（1种配置）
- XGBoost_roles_shallow（1种配置）
- CatBoost_roles（1种配置）
- LightGBM_roles_shallow（1种配置）
- XGBoost_roles（1种配置）
- Unfolded_Ridge_exact_id_r2（1种配置）
- Unfolded_with_previous（1种配置）
- Unfolded_XGBoost_r2（1种配置）
- Unfolded_Ridge_exact_id_r3（1种配置）
- Unfolded_LightGBM_r2（1种配置）
- Unfolded_Ridge_r2（1种配置）
- Unfolded_Ridge_r3（1种配置）
- Unfolded_train_selected_average（1种配置）
- Unfolded_XGBoost_r3（1种配置）
- Unfolded_Ridge_binary_r3（1种配置）
- Unfolded_LightGBM_r3（1种配置）
- Unfolded_LightGBM_binary_r3（1种配置）
- Graph_residual_conservative（1种配置）
- Fixed_CDK_graph_blend（1种配置）
- Graph_and_CDK（1种配置）
- Graph_residual（1种配置）
- Graph_only（1种配置）
- rank0_weight0_alpha280（1种配置）
- rank0_weight0_alpha160（1种配置）
- Contrast_and_CDK_equal_blend（1种配置）
- Train_selected_average（1种配置）
- rank0_weight1_alpha160（1种配置）
- rank0_weight1_alpha280（1种配置）
- rank0_weight3_alpha160（1种配置）
- rank0_weight3_alpha280（1种配置）
- rank0_weight8_alpha160（1种配置）
- rank0_weight8_alpha280（1种配置）
- rank12_weight0_alpha280（1种配置）
- rank12_weight0_alpha160（1种配置）
- rank12_weight1_alpha280（1种配置）
- rank12_weight1_alpha160（1种配置）
- rank12_weight3_alpha280（1种配置）
- rank12_weight3_alpha160（1种配置）
- rank12_weight8_alpha280（1种配置）
- rank12_weight8_alpha160（1种配置）
- Fixed_average_with_reference（1种配置）
- Whole_CDK_smooth_2（1种配置）
- Core3_ridge_smooth（1种配置）
- Core1_full_smooth（1种配置）
- Whole_CDK_smooth_5（1种配置）
- Training_selected_ensemble（1种配置）
- Core1_ridge_smooth（1种配置）
- LightGBM_core1（1种配置）
- LightGBM_core3（1种配置）
- XGBoost_core3_full（1种配置）
- XGBoost_core1_full（1种配置）
- LightGBM_core1_full（1种配置）
- molecule_fingerprints_plus_exact_ids（1种配置）
- molecules_plus_process_availability_and_polymer_flags（1种配置）
- process_and_polymer_flags（1种配置）
- Morgan 1024 位（1种配置）
- Ensemble（1种配置）
- CatBoost_Extended（1种配置）
- CatBoost_Extended_ID（1种配置）
- XGBoost_Extended（1种配置）
- CatBoost_Molecule_Only（1种配置）
- CatBoost_Process_Only（1种配置）
- Refined_Ensemble_with_Bands（1种配置）
- Refined_Ensemble（1种配置）
- CatBoost_DOI_Weighted（1种配置）
- CatBoost_Refined（1种配置）
- MultiKernel_SVR（1种配置）
- MultiKernel_Ridge（1种配置）
- CatBoost_PCE_Bands（1种配置）
- XGBoost_Refined（1种配置）
- Ensemble_with_Analogues（1种配置）
- CatBoost_with_Analogues（1种配置）
- Nearest_Experimental_Analogues（1种配置）
- LightGBM_regularized（1种配置）
- CatBoost_depth7（1种配置）
- LinearSVR（1种配置）
- PLSRegression（1种配置）
- row_plain（1种配置）
- doi_size_matched（1种配置）
- doi_purge（1种配置）
- doi_random_same_count_and_PCE（1种配置）
- pair_purge（1种配置）
- pair_random_same_count_and_PCE（1种配置）
- exact_input_purge（1种配置）
- exact_input_random_same_count_and_PCE（1种配置）
- Base_CatBoost（1种配置）
- Base_CatBoost 校准后（1种配置）
- Base_XGBoost 校准后（1种配置）
- Cat_2D_device 校准后（1种配置）
- Blend_diverse 校准后（1种配置）

## 读取顺序

1. 先按 protocol、n 和 features 选定可比较的测试集。
2. 再按 model 和 seed_or_block 查看每次运行。
3. 需要加载权重时，在 models/manifest.csv 查找对应文件和 SHA-256。
4. 需要确认模型是否和原预测一致时，运行 tools/checkpoints.py。
