# 核查工具

## verify.py

检查结果台账、逐条预测、结果文件链接和模型清单。默认不读取模型权重内容：

```bash
python3 -B tools/verify.py
```

加上 `--weights` 后会读取每个模型文件并重新计算 SHA-256：

```bash
python3 -B tools/verify.py --weights
```

## checkpoints.py

重新加载保存的回归器和 Chemprop 编码器，检查其输出与归档预测是否一致。需要原实验目录中的输入快照：

```bash
python3 -B tools/checkpoints.py holdout /path/to/fixed_80_20_20261215_01
python3 -B tools/checkpoints.py molecular /path/to/chemprop_80_20_20261223
```

融合模型按原训练脚本的双精度计算。核查时，先从受信任的实验目录读取输入与中间向量，再用清单中对应的回归器复算。编码器检查参数名称和形状。原始训练目录及中间向量需另行提供。
