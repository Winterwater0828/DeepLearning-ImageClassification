# train_lora.py

import os
import time
import numpy as np

from mindspore import nn
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as C
import mindspore.dataset.transforms.c_transforms as C2
from mindspore import Tensor, Model, context
from mindspore.nn import Momentum, SoftmaxCrossEntropyWithLogits, WithLossCell, TrainOneStepCell
from mindspore.common import dtype as mstype
from mindspore.common import set_seed
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net

from src.lora import LoRALinear
from src.config import set_config
from src.args import train_parse_args
from src.utils import context_device_init
from src.models import load_ckpt
from src.mobilenetV2 import MobileNetV2Backbone
from src.mobilenetV2 import GlobalAvgPooling 
set_seed(1)


class MobileNetV2WithLoRA(nn.Cell):
    """
    带 LoRA 的 MobileNetV2 网络
    
    原理：
    1. 加载预训练的 Backbone（冻结）
    2. 替换原分类头为 LoRA 版本
    3. 只训练 LoRA 参数
    """
    def __init__(self, num_classes=26, r=4, alpha=32):
        super(MobileNetV2WithLoRA, self).__init__()
        
        # 加载预训练 Backbone（冻结）
        self.backbone = MobileNetV2Backbone()
        self.backbone_out_channels = self.backbone.out_channels
        
        # 可选：打印网络结构
        print(f"Backbone 输出通道数: {self.backbone_out_channels}")
        
        # 替换分类头为 LoRA 版本
        # 原分类头：GlobalAvgPooling -> Dense(1280, num_classes)
        # LoRA 版本：GlobalAvgPooling -> LoRALinear(1280, num_classes)
        self.global_pool = GlobalAvgPooling()
        self.classifier = LoRALinear(
            in_features=self.backbone_out_channels,
            out_features=num_classes,
            r=32,
            alpha=64,
            dropout=0.1 
        )
        
    def construct(self, x):
        x = self.backbone(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x
    
    def get_trainable_params(self):
        """获取可训练参数（只返回 LoRA 参数）"""
        trainable_params = []
        for param in self.get_parameters():
            if "lora_A" in param.name or "lora_B" in param.name:
                param.requires_grad = True
                trainable_params.append(param)
            else:
                param.requires_grad = False
        return trainable_params
    
    def print_trainable_params(self):
        """打印可训练参数信息"""
        print("\n========== 可训练参数（LoRA） ==========")
        for param in self.get_parameters():
            if param.requires_grad:
                print(f"  {param.name}: {param.shape}")
        print(f"总可训练参数量: {sum(p.size for p in self.get_parameters() if p.requires_grad):,}")
        print("========================================\n")


def create_lora_dataset(dataset_path, config, is_training=True):
    data_path = os.path.join(dataset_path, "train" if is_training else "eval")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据路径不存在: {data_path}")
    
    print(f"从 {data_path} 加载数据...")
    dataset = ds.ImageFolderDataset(data_path, shuffle=is_training)
    
    print(f"总图片数: {dataset.get_dataset_size()}")
    print(f"类别数: {len(dataset.get_class_indexing())}")
    
    # 数据预处理
    decode_op = C.Decode()
    resize_op = C.Resize((config.image_height, config.image_width))
    normalize_op = C.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
    change_swap_op = C.HWC2CHW()
    type_cast_op = C2.TypeCast(mstype.int32)
    
    if is_training:
        random_flip_op = C.RandomHorizontalFlip(prob=0.5)
        trans = [decode_op, random_flip_op, resize_op, normalize_op, change_swap_op]
    else:
        trans = [decode_op, resize_op, normalize_op, change_swap_op]

    dataset = dataset.map(operations=trans, input_columns="image")
    dataset = dataset.map(operations=type_cast_op, input_columns="label")
    dataset = dataset.batch(config.batch_size, drop_remainder=False)
    
    return dataset


def load_pretrained_backbone(net, pretrain_ckpt_path):
    """加载预训练权重到 Backbone"""
    print(f"加载预训练模型: {pretrain_ckpt_path}")
    
    # 获取预训练模型的参数
    param_dict = load_checkpoint(pretrain_ckpt_path)
    print(f"预训练模型中的参数数量: {len(param_dict)}")
    
    # 只加载 backbone 部分的参数
    loaded_params = []
    missing_params = []
    for name, param in net.backbone.parameters_and_names():
        if name in param_dict:
            param.set_data(param_dict[name])
            loaded_params.append(name)
        else:
            missing_params.append(name)
    
    print(f"成功加载 {len(loaded_params)} 个 backbone 参数")
    print(f"未加载的参数数量: {len(missing_params)}")
    
    # 打印前5个未加载的参数名（如果有）
    if missing_params:
        print(f"未加载的参数示例: {missing_params[:5]}")


def train_lora(args_opt, config):
    """LoRA 微调主函数"""
    print("\n" + "="*50)
    print("LoRA 微调模式")
    print("="*50)
    
    # 创建带 LoRA 的网络
    net = MobileNetV2WithLoRA(
        num_classes=config.num_classes,
        r=32,        # 秩
        alpha=64   # 缩放因子，scale = 16/8 = 2
    )
    
    # 加载预训练权重到 Backbone
    if args_opt.pretrain_ckpt:
        load_pretrained_backbone(net, args_opt.pretrain_ckpt)
    
    # 打印可训练参数
    net.print_trainable_params()
    
    # 创建数据集
    dataset = create_lora_dataset(args_opt.dataset_path, config, is_training=True)
    step_size = dataset.get_dataset_size()
    print(f"批次大小: {config.batch_size}, 批次数量: {step_size}")
    
    if step_size == 0:
        raise ValueError("step_size is zero!")
    
    # 定义损失函数
    if config.label_smooth > 0:
        from src.models import CrossEntropyWithLabelSmooth
        loss = CrossEntropyWithLabelSmooth(
            smooth_factor=config.label_smooth, 
            num_classes=config.num_classes
        )
    else:
        loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    
    # 学习率调度
    from src.lr_generator import get_lr
    epoch_size = config.epoch_size
    
    lr = Tensor(get_lr(
        global_step=0,
        lr_init=config.lr_init,
        lr_end=config.lr_end,
        lr_max=config.lr_max,
        warmup_epochs=config.warmup_epochs,
        total_epochs=epoch_size,
        steps_per_epoch=step_size
    ))
    
    # 优化器：只优化 LoRA 参数
    trainable_params = net.get_trainable_params()
    opt = Momentum(
        trainable_params, 
        lr, 
        config.momentum, 
        config.weight_decay
    )
    
    # 训练网络
    network = WithLossCell(net, loss)
    network = TrainOneStepCell(network, opt)
    network.set_train()
    
    print("\n============== 开始 LoRA 微调训练 ==============")
    start_time = time.time()
    
    for epoch in range(epoch_size):
        epoch_start = time.time()
        losses = []
        
        for i, data in enumerate(dataset.create_dict_iterator()):
            image = data["image"]
            label = data["label"]
            
            loss_val = network(image, label)
            losses.append(loss_val.asnumpy())
            
            if (i + 1) % 20 == 0:
                print(f"epoch[{epoch+1}/{epoch_size}], step[{i+1}/{step_size}], loss: {loss_val.asnumpy():.4f}")
        
        epoch_mseconds = (time.time() - epoch_start) * 1000
        per_step_mseconds = epoch_mseconds / step_size
        avg_loss = np.mean(np.array(losses))
        print(f"epoch[{epoch+1}/{epoch_size}], cost: {epoch_mseconds:.3f}ms, "
              f"per step: {per_step_mseconds:.3f}ms, avg loss: {avg_loss:.4f}")
        
        # 保存模型
        if (epoch + 1) % config.save_checkpoint_epochs == 0:
            save_checkpoint(net, f"lora_mobilenetv2_{epoch+1}.ckpt")
            print(f"保存模型: lora_mobilenetv2_{epoch+1}.ckpt")
    
    total_time = time.time() - start_time
    print(f"\n============== 训练完成 ==============")
    print(f"总耗时: {total_time:.4f} 秒")
    
    # 保存最终模型
    save_checkpoint(net, f"lora_mobilenetv2_final.ckpt")
    print(f"保存最终模型: lora_mobilenetv2_final.ckpt")


if __name__ == '__main__':
    # 解析参数
    args_opt = train_parse_args()
    config = set_config(args_opt)
    
    print(f"train args: {args_opt}")
    print(f"cfg: {config}")
    
    # 初始化设备上下文
    context_device_init(config)
    
    # 运行 LoRA 微调
    train_lora(args_opt, config)