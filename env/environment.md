# 环境

## 版本记录

模型在 5090 服务器环境中训练。主要版本如下：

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

[requirements.lock](requirements.lock) 记录主要依赖。复算结果表只需 Python 标准库。复跑 Chemprop 需按对应环境准备 RDKit 和 PyTorch。CDK 实验使用 Java 17 和 CDK 2.13。
