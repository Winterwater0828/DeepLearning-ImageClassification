# 深度学习图像分类姓名学习：MobileNetV2 微调与 LoRA 对比

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![MindSpore](https://img.shields.io/badge/MindSpore-2.6.0-red.svg)](https://www.mindspore.cn/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

> 基于MindSpore的垃圾分类图像分类实验 | 对比冻结微调、全量微调、LoRA微调三种方法

## 📖 项目简介

本项目以**垃圾分类识别**为应用场景，基于华为MindSpore深度学习框架和MobileNetV2轻量级网络，系统完成了图像分类任务的完整实验流程，并对比了多种迁移学习方法的性能。

### 核心实验对比

| 实验方法 | 参数量 | 准确率 | 特点 |
|---------|--------|--------|------|
| 从头训练 | ~350万 | 80.86% | 无预训练，收敛慢 |
| 冻结微调 | ~2万 | 85.16% | 仅训练分类头，防止过拟合 |
| 全量微调 | ~350万 | 82.03% | 易过拟合，效果不佳 |
| LoRA微调 (r=8) | ~2万 | 81.54% | 参数高效，初版效果 |
| LoRA微调 (r=32) | ~4万 | **91.09%** | 最优配置，超过冻结微调 |

## 📁 项目结构

```
HW_3/
├── train.py                 # 从头训练/冻结微调/全量微调
├── eval.py                  # 评估脚本
├── train_lora.py            # LoRA微调训练
├── eval_lora.py             # LoRA评估脚本
├── check_data.py            # 数据检查工具
├── test.py                  # 测试脚本
├── src/
│   ├── lora.py              # LoRA层实现（LoRALinear）
│   ├── mobilenetV2.py       # MobileNetV2网络结构
│   ├── dataset.py           # 数据集加载与预处理
│   ├── config.py            # 配置管理
│   ├── args.py              # 命令行参数解析
│   ├── models.py            # 网络定义与权重加载
│   ├── utils.py             # 工具函数
│   └── lr_generator.py      # 学习率调度
├── pretrain_checkpoint/     # 预训练权重目录
├── ckpt_0/                  # 训练保存的模型
└── data/                    # 数据集（train/eval）
```

## 🚀 快速开始

### 环境要求

```bash
# 创建conda环境（Python 3.9~3.11）
conda create -n mindspore python=3.9
conda activate mindspore

# 安装MindSpore 2.6.0 (CPU版本)
pip install https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.6.0/MindSpore/cpu/x86_64/mindspore-2.6.0-cp39-cp39-win_amd64.whl
```

### 数据集准备

数据集目录结构：
```
data/
├── train/
│   ├── class_1/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── class_2/
│   └── ...
└── eval/
    ├── class_1/
    └── ...
```

### 运行实验

```bash
# 1. 从头训练
python train.py --dataset_path ./data --epoch_size 20 --num_classes 26

# 2. 冻结微调（冻结backbone，训练分类头）
python train.py --dataset_path ./data --pretrain_ckpt ./pretrain_checkpoint/mobilenetv2_cpu_gpu.ckpt --freeze_layer backbone --epoch_size 32 --num_classes 26

# 3. 全量微调
python train.py --dataset_path ./data --pretrain_ckpt ./pretrain_checkpoint/mobilenetv2_cpu_gpu.ckpt --epoch_size 30 --num_classes 26

# 4. LoRA微调
python train_lora.py --dataset_path ./data --pretrain_ckpt ./pretrain_checkpoint/mobilenetv2_cpu_gpu.ckpt --num_classes 26

# 5. 评估模型
python eval.py --dataset_path ./data --pretrain_ckpt ./ckpt_0/mobilenetv2-32_82.ckpt --num_classes 26
```

## 🔬 LoRA 技术原理

LoRA（Low-Rank Adaptation）通过低秩分解减少可训练参数：

### 数学原理

$$h = W_0 x + \Delta W x = W_0 x + BA x$$

- $W_0 \in \mathbb{R}^{d \times k}$：预训练权重（冻结）
- $B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times k}$：低秩矩阵（可训练）
- $r \ll \min(d, k)$：秩
- 缩放因子：$\frac{\alpha}{r}$

### 代码实现

```python
class LoRALinear(nn.Cell):
    def __init__(self, in_features, out_features, r=8, alpha=16, dropout=0.1):
        super().__init__()
        # 原始权重（冻结）
        self.linear = nn.Dense(in_features, out_features, has_bias=True)
        self.linear.weight.requires_grad = False
        
        # LoRA低秩参数
        self.lora_A = nn.Dense(in_features, r, has_bias=False)
        self.lora_B = nn.Dense(r, out_features, has_bias=False)
        self.scale = alpha / r
```

## 📊 实验结果

### LoRA 参数调优过程

| 配置 | r | α | batch_size | epoch | 准确率 |
|------|---|---|------------|-------|--------|
| 初始 | 8 | 16 | 64 | 50 | 81.54% |
| 优化1 | 32 | 64 | 64 | 50 | 84.23% |
| 优化2 | 32 | 64 | 64 | 80 | 91.09% |

### 实验结论

1. **迁移学习有效**：使用ImageNet预训练权重进行微调，准确率（85.16%）显著高于从头训练（80.86%）

2. **冻结微调最优**：在小样本（约2600张图片）任务中，冻结backbone仅训练分类头是最佳策略

3. **LoRA参数高效**：仅训练约4万参数达到91.09%准确率，验证了低秩适配的有效性

4. **参数敏感性**：LoRA效果高度依赖r和alpha的选择，合理配置是关键

## ⚠️ 常见问题与解决

### 问题1：数据集路径报错
- **原因**：文件夹名含空格（如"Banana Peel"）
- **解决**：将空格改为下划线（如"Banana_Peel"）

### 问题2：LoRA训练梯度爆炸
- **原因**：scale设置不合理或学习率过高
- **解决**：使用r=32, α=64 (scale=2)，lr_max=0.01

### 问题3：全量微调准确率低
- **原因**：小数据集上参数量过大导致过拟合
- **解决**：改用冻结微调或LoRA

## 📝 实验总结

| 方法 | 优点 | 缺点 |
|------|------|------|
| 从头训练 | 实现简单 | 收敛慢，准确率低 |
| 冻结微调 | 防止过拟合，训练快 | 表达能力受限 |
| 全量微调 | 更新全部参数 | 易过拟合，资源消耗大 |
| LoRA | 参数高效，准确率高 | 超参数敏感 |

## 🔧 改进方向

- [ ] 使用网格搜索/贝叶斯优化自动搜索超参数
- [ ] 增加数据增强（RandomCrop、ColorJitter等）
- [ ] 探索在backbone多层中应用LoRA
- [ ] 尝试其他PEFT方法（Adapter、Prefix Tuning等）

## 📚 参考文献

- Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*.
- Sandler, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR 2018*.
- MindSpore官方文档：https://www.mindspore.cn/

