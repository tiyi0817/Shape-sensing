import numpy as np
from pathlib import Path


class FiberDatasetSplitter:
    def __init__(
            self,
            data_source,  # 可以是 .npy 文件路径，也可以是直接传入的 numpy 数组/列表
            output_dir,
            dataset_name="within_flexure",  # 用于组织输出目录
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            seed=42
    ):
        self.output_dir = Path(output_dir) / dataset_name
        self.dataset_name = dataset_name

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

        # 确保比例总和为 1
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "划分比例之和必须为 1.0"

        # 统一数据源加载逻辑
        if isinstance(data_source, (str, Path)):
            data_path = Path(data_source)
            if not data_path.exists():
                raise FileNotFoundError(f"数据文件不存在: {data_path}")
            print(f"正在加载数据: {data_path}")
            self.data = np.load(data_path, allow_pickle=True)
        else:
            self.data = np.array(data_source)

    def split_and_save(self):
        """核心切片与保存逻辑"""
        # 设置随机种子并打乱数据索引 (避免直接在原数据上 shuffle 导致不可预期的内存问题)
        np.random.seed(self.seed)
        indices = np.random.permutation(len(self.data))
        shuffled_data = self.data[indices]

        # 计算切片断点
        total = len(shuffled_data)
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)

        # 数组切片
        splits = {
            "train": shuffled_data[:train_end],
            "val": shuffled_data[train_end:val_end],
            "test": shuffled_data[val_end:]
        }

        # 创建输出目录并保存为独立的 .npy 文件
        self.output_dir.mkdir(parents=True, exist_ok=True)
        result_stats = {}

        print("\n====== 数据集划分结果 ======")
        for split_name, subset in splits.items():
            save_path = self.output_dir / f"{split_name}.npy"
            np.save(save_path, subset, allow_pickle=True)
            result_stats[split_name] = len(subset)
            print(f"[{split_name.upper()}] 集已保存: {save_path} (样本数: {len(subset)})")

        return result_stats