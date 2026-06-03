# src/lora.py
import mindspore.nn as nn
from mindspore import Tensor
import numpy as np

class LoRALinear(nn.Cell):
    """LoRA 线性层"""
    def __init__(self, in_features, out_features, r=8, alpha=16, dropout=0.1):
        super(LoRALinear, self).__init__()
        # 原始权重（冻结）
        self.linear = nn.Dense(in_features, out_features, has_bias=True)
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False
        
        # LoRA 低秩参数
        self.lora_A = nn.Dense(in_features, r, has_bias=False)
        self.lora_B = nn.Dense(r, out_features, has_bias=False)
        
        # 关键修复：使用 alpha / r 作为 scale
        self.scale = alpha / r   # 例如 r=8, alpha=16 → scale=2
        
        # Dropout
        if dropout > 0:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None

        # 初始化 LoRA 参数
        a_weight = np.random.normal(0, 0.01, (r, in_features)).astype(np.float32)
        self.lora_A.weight.set_data(Tensor(a_weight))
        b_weight = np.zeros((out_features, r), dtype=np.float32)
        self.lora_B.weight.set_data(Tensor(b_weight))
    
    def construct(self, x):
        original_out = self.linear(x)
        lora_out = self.lora_B(self.lora_A(x)) * self.scale
        if self.dropout is not None:
            lora_out = self.dropout(lora_out)
        return original_out + lora_out