# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Train mobilenetV2 on ImageNet."""

import os
import time
import numpy as np

from mindspore import nn  # 添加这一行
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as C
import mindspore.dataset.transforms.c_transforms as C2

from mindspore import Tensor
from mindspore.nn import WithLossCell, TrainOneStepCell
from mindspore.nn.optim.momentum import Momentum
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.common import dtype as mstype
from mindspore.train.model import Model
from mindspore.train.loss_scale_manager import FixedLossScaleManager
from mindspore.train.serialization import save_checkpoint
from mindspore.common import set_seed

from src.lr_generator import get_lr
from src.config import set_config
from src.args import train_parse_args
from src.utils import context_device_init, switch_precision, config_ckpoint
from src.models import CrossEntropyWithLabelSmooth, define_net, load_ckpt

set_seed(1)

if __name__ == '__main__':
    args_opt = train_parse_args()
    config = set_config(args_opt)
    start = time.time()

    print(f"train args: {args_opt}\ncfg: {config}")

    # set context and device init
    context_device_init(config)

    # define network
    backbone_net, head_net, net = define_net(config, args_opt.is_training)

    # 加载预训练模型（如果需要）
    if args_opt.pretrain_ckpt:
        if args_opt.freeze_layer == "backbone":
            load_ckpt(backbone_net, args_opt.pretrain_ckpt, trainable=False)
        else:
            load_ckpt(backbone_net, args_opt.pretrain_ckpt)
    
    # 创建数据集
    train_data_path = os.path.join(args_opt.dataset_path, "train")
    if not os.path.exists(train_data_path):
        raise FileNotFoundError(f"训练数据路径不存在: {train_data_path}")
    
    print(f"从 {train_data_path} 加载训练数据...")
    dataset = ds.ImageFolderDataset(train_data_path, shuffle=True)
    
    print(f"总图片数: {dataset.get_dataset_size()}")
    print(f"类别数: {len(dataset.get_class_indexing())}")
    
    # 数据预处理
    decode_op = C.Decode()
    resize_op = C.Resize((config.image_height, config.image_width))
    normalize_op = C.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
    change_swap_op = C.HWC2CHW()
    type_cast_op = C2.TypeCast(mstype.int32)
    
    trans = [decode_op, resize_op, normalize_op, change_swap_op]
    dataset = dataset.map(operations=trans, input_columns="image")
    dataset = dataset.map(operations=type_cast_op, input_columns="label")
    dataset = dataset.batch(config.batch_size, drop_remainder=False)
    
    step_size = dataset.get_dataset_size()
    print(f"批次大小: {config.batch_size}, 批次数量: {step_size}")

    if step_size == 0:
        raise ValueError("The step_size of dataset is zero. Check if the images' count of train dataset is more than batch_size in config.py")

    # Currently, only Ascend support switch precision.
    switch_precision(net, mstype.float16, config)

    # define loss
    if config.label_smooth > 0:
        loss = CrossEntropyWithLabelSmooth(
            smooth_factor=config.label_smooth, num_classes=config.num_classes)
    else:
        loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

    epoch_size = config.epoch_size

    # get learning rate
    lr = Tensor(get_lr(global_step=0,
                       lr_init=config.lr_init,
                       lr_end=config.lr_end,
                       lr_max=config.lr_max,
                       warmup_epochs=config.warmup_epochs,
                       total_epochs=epoch_size,
                       steps_per_epoch=step_size))

    # 判断是否是微调模式（冻结backbone）
    is_finetune = (args_opt.pretrain_ckpt != "" and args_opt.freeze_layer == "backbone")
    
    if not is_finetune:
        # 直接训练模式（从头训练或全参数微调）
        loss_scale = FixedLossScaleManager(config.loss_scale, drop_overflow_update=False)
        opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), lr, config.momentum, \
            config.weight_decay, config.loss_scale)
        model = Model(net, loss_fn=loss, optimizer=opt, loss_scale_manager=loss_scale)

        cb = config_ckpoint(config, lr, step_size)
        print("============== Starting Training ==============")
        model.train(epoch_size, dataset, callbacks=cb)
        print("============== End Training ==============")

    else:
        # 微调模式：冻结 backbone，训练 head
        print("============== 微调模式：冻结 backbone，训练分类头 ==============")
        
        # 创建完整的网络（backbone + head）
        # 但只训练 head 的参数
        class FinetuneNetwork(nn.Cell):
            def __init__(self, backbone, head):
                super(FinetuneNetwork, self).__init__()
                self.backbone = backbone
                self.head = head
                
            def construct(self, x):
                x = self.backbone(x)
                x = self.head(x)
                return x
        
        finetune_net = FinetuneNetwork(backbone_net, head_net)
        
        # 只优化 head 的参数
        opt = Momentum(filter(lambda x: x.requires_grad, head_net.get_parameters()), 
                       lr, config.momentum, config.weight_decay)
        
        # 定义损失网络
        network = WithLossCell(finetune_net, loss)
        network = TrainOneStepCell(network, opt)
        network.set_train()
        
        print("============== 开始微调训练 ==============")
        for epoch in range(epoch_size):
            epoch_start = time.time()
            losses = []
            for i, data in enumerate(dataset.create_dict_iterator()):
                image = data["image"]
                label = data["label"]
                loss_val = network(image, label)
                losses.append(loss_val.asnumpy())
                if (i + 1) % 10 == 0:
                    print(f"epoch[{epoch+1}/{epoch_size}], step[{i+1}/{step_size}], loss: {loss_val.asnumpy():.4f}")
            
            epoch_mseconds = (time.time() - epoch_start) * 1000
            per_step_mseconds = epoch_mseconds / step_size
            avg_loss = np.mean(np.array(losses))
            print(f"epoch[{epoch+1}/{epoch_size}], cost: {epoch_mseconds:.3f}ms, per step: {per_step_mseconds:.3f}ms, avg loss: {avg_loss:.4f}")
            
            if (epoch + 1) % config.save_checkpoint_epochs == 0:
                save_checkpoint(finetune_net, f"finetune_mobilenetv2_{epoch+1}.ckpt")
        
        print(f"total cost {time.time() - start:.4f} s")