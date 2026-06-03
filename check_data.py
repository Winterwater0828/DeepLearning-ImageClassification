import mindspore.dataset as ds

dataset = ds.ImageFolderDataset("./data/train")
print(f"数据集样本数: {dataset.get_dataset_size()}")