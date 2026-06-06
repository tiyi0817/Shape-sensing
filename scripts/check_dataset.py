import numpy as np
from pathlib import Path


class FiberDatasetChecker:
    def __init__(
            self,
            data_source,  # 可以是 .npy 文件路径，或者直接传入 np.array 数据
            verbose=True
    ):
        self.verbose = verbose

        # 兼容直接传路径或传内存数据的两种方式
        if isinstance(data_source, (str, Path)):
            self.data_path = Path(data_source)
            if not self.data_path.exists():
                raise FileNotFoundError(f"数据文件不存在: {self.data_path}")

            if self.verbose:
                print(f"正在加载数据: {self.data_path} ...")
            self.data = np.load(self.data_path, allow_pickle=True)
        else:
            self.data = data_source
            self.data_path = "Memory Array"

    def run(self):
        results = {
            "total_samples": len(self.data),
            "missing_keys": [],  # 缺失必要字段的样本索引
            "nan_samples": [],  # 包含 NaN (非数字) 的样本索引
            "inf_samples": [],  # 包含 Inf (无限大) 的样本索引
            "shape_mismatch": []  # 形状/维度不匹配的样本索引
        }

        # 我们 Pipeline 规定的标准键值
        required_keys = ["strain", "s", "coord", "r"]

        for idx, sample in enumerate(self.data):
            # 1. 检查缺失字段 (字典是否完整)
            missing = [k for k in required_keys if k not in sample]
            if missing:
                results["missing_keys"].append({"index": idx, "missing": missing})
                continue  # 核心字段缺失，跳过后续检查

            # 提取数据并转为 array 以防万一
            strain = np.asarray(sample["strain"])
            s = np.asarray(sample["s"])
            coord = np.asarray(sample["coord"])
            r = np.asarray(sample["r"])

            # 2. 检查 NaN (Not a Number) 和 Inf (Infinity)
            for key, arr in zip(required_keys, [strain, s, coord, r]):
                if np.isnan(arr).any():
                    results["nan_samples"].append({"index": idx, "key": key})
                if np.isinf(arr).any():
                    results["inf_samples"].append({"index": idx, "key": key})

            # 3. 检查物理长度是否一致 (点数 N 必须相同)
            N_strain = strain.shape[0] if len(strain.shape) > 0 else 0
            N_s = s.shape[0] if len(s.shape) > 0 else 0
            N_coord = coord.shape[0] if len(coord.shape) > 0 else 0

            if not (N_strain == N_s == N_coord):
                results["shape_mismatch"].append({
                    "index": idx,
                    "msg": "长度不一致",
                    "shapes": {"strain": strain.shape, "s": s.shape, "coord": coord.shape}
                })

            # 4. 检查 s 是否已经完成了维度对齐 (N, 1)
            if len(s.shape) != 2 or s.shape[1] != 1:
                results["shape_mismatch"].append({
                    "index": idx,
                    "msg": f"s 的形状应该是 (N, 1)，当前是 {s.shape}",
                    "key": "s"
                })

        # 打印总结报告
        if self.verbose:
            self._print_summary(results)

        return results

    def _print_summary(self, results):
        print(f"\n====== 数据集检查报告 ({self.data_path}) ======")
        print(f"总样本数: {results['total_samples']}")

        # 检查是否有任何异常记录
        has_error = any([
            results["missing_keys"],
            results["nan_samples"],
            results["inf_samples"],
            results["shape_mismatch"]
        ])

        if not has_error:
            print("✅ 完美！数据集非常健康，无 NaN/Inf，张量维度对齐正确。")
        else:
            print("⚠️ 发现异常！详情如下：")
            if results["missing_keys"]:
                print(f"  - 缺失核心字段的样本数: {len(results['missing_keys'])}")
            if results["nan_samples"]:
                print(f"  - 包含 NaN 的样本数: {len(results['nan_samples'])}")
            if results["inf_samples"]:
                print(f"  - 包含 Inf (无限大) 的样本数: {len(results['inf_samples'])}")
            if results["shape_mismatch"]:
                print(f"  - 张量形状异常的样本数: {len(results['shape_mismatch'])}")
            print("\n💡 提示: 打印 run() 的返回值可查看具体的错误索引(index)。")