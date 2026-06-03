# eval_lora.py

import os
import mindspore as ms
from mindspore import nn, Model
from mindspore.common import dtype as mstype
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from src.config import set_config
from src.args import eval_parse_args
from src.utils import set_context

from train_lora import MobileNetV2WithLoRA, create_lora_dataset


def eval_lora(args_opt, config):
    """评估 LoRA 模型"""
    
    # 创建网络（使用相同的 LoRA 配置）
    net = MobileNetV2WithLoRA(
        num_classes=config.num_classes,
        r=32,
        alpha=64
    )
    
    # 加载训练好的权重
    print(f"加载模型: {args_opt.pretrain_ckpt}")
    param_dict = load_checkpoint(args_opt.pretrain_ckpt)
    load_param_into_net(net, param_dict)
    
    # 创建验证数据集
    dataset = create_lora_dataset(args_opt.dataset_path, config, is_training=False)
    step_size = dataset.get_dataset_size()
    print(f"验证集批次数量: {step_size}")
    
    # 评估
    net.set_train(False)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    model = Model(net, loss_fn=loss, metrics={'acc'})
    
    res = model.eval(dataset)
    print(f"\n========== 评估结果 ==========")
    print(f"result: {res}")
    print(f"pretrain_ckpt = {args_opt.pretrain_ckpt}")
    print(f"=============================\n")


if __name__ == '__main__':
    args_opt = eval_parse_args()
    config = set_config(args_opt)
    set_context(config)
    
    eval_lora(args_opt, config)