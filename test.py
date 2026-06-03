import os
from mindspore.dataset import ImageFolderDataset

# 使用正确的路径
train_path = r"C:\P&T_AI\HW_3\data\train"

print(f"检查路径: {train_path}")
print(f"路径存在: {os.path.exists(train_path)}")

# 创建数据集
dataset = ImageFolderDataset(train_path, shuffle=True)

# 获取信息
total_images = dataset.get_dataset_size()
num_classes = len(dataset.get_class_indexing())

print(f"总图片数: {total_images}")
print(f"类别数: {num_classes}")

# 测试 batch
batch_size = 32
ds_batch = dataset.batch(batch_size, drop_remainder=False)
num_batches = ds_batch.get_dataset_size()

print(f"batch_size={batch_size}, drop_remainder=False")
print(f"批次数量: {num_batches}")
print(f"预期批次数量: {total_images // batch_size + (1 if total_images % batch_size != 0 else 0)}")

if num_batches > 0:
    print("\n✓ 数据集配置正确，可以开始训练！")
else:
    print("\n✗ 数据集配置有问题")