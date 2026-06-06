# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

"""
root_dir:数据集根目录
sample_points:重采样点数
"""


class FiberDataset(Dataset):
    def __init__(self, root_dir, multi, sample_points=128):
        self.root_dir = root_dir
        self.sample_points = sample_points
        self.samples = sorted(os.listdir(root_dir))
        self.multi = multi

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path = os.path.join(self.root_dir, self.samples[idx])

        # === 1. 读取 strain ===
        strain_df = pd.read_csv(os.path.join(sample_path, "strain.csv"))
        s = strain_df["s"].values.astype(np.float32)
        strain = (strain_df[["ε1", "ε2", "ε3"]].values * self.multi).astype(np.float32)

        # === 2. 读取 coord ===
        coord_df = pd.read_csv(os.path.join(sample_path, "coord.csv"))
        coord = coord_df[["x", "y", "z"]].values.astype(np.float32)

        # === 3. 读取 meta ===
        with open(os.path.join(sample_path, "meta.json"), "r") as f:
            meta = json.load(f)

        if "core_positions" in meta:
            r = np.array(meta["core_positions"]).flatten().astype(np.float32)
        else:
            r = np.array(meta["r"]).astype(np.float32)

        # === 4. 均匀采样（无插值）===
        N = len(s)

        idx_sample = np.linspace(0, N - 1, self.sample_points).astype(int)

        s_sample = s[idx_sample]
        coord_sample = coord[idx_sample]
        strain_sample = strain[idx_sample]

        return {
            "strain": torch.tensor(strain_sample),  # (K, 3)
            "s": torch.tensor(s_sample).unsqueeze(-1),  # (K, 1)
            "coord": torch.tensor(coord_sample),  # (K, 3)
            "r": torch.tensor(r)  # (?)
        }


class FiberDatasetFast(Dataset):
    def __init__(self, npy_path):
        self.path = npy_path
        self.data = np.load(npy_path, allow_pickle=True)
        self.r_scale = 6.0

        # 核心修改：针对 5~15mm 的采样距离，将物理坐标缩小 10 倍送入位置编码
        # 这样等效的 Δs 变成了 0.5 ~ 1.5，处于正弦函数的黄金激活区间！
        self.s_scale = 0.1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        return {
            # 加上 .float() 强制转换为 PyTorch 默认的 float32
            "strain": torch.from_numpy(item["strain"]).float(),
            "s": torch.from_numpy(item["s"]).float() * self.s_scale,
            "coord": torch.from_numpy(item["coord"]).float(),
            "r": torch.from_numpy(item["r"]).float() / self.r_scale,
        }


def pad_fiber_collate_fn(batch):
    """
    专门为 FiberDatasetFast 编写的动态补零打包器
    """
    strains, ss, coords, rs = [], [], [], []
    lengths = []

    for item in batch:
        strains.append(item["strain"])
        # 注意：这里的 item["s"] 因为在 dataset 里已经是一维的，如果 shape 是 (N,)
        # 需要确保它是二维 (N, 1) 才能正常使用 pad_sequence。
        # 如果您的 s 出来已经是 (N, 1) 则不需要 reshape。
        s_val = item["s"] if item["s"].ndim == 2 else item["s"].unsqueeze(1)
        ss.append(s_val)

        coords.append(item["coord"])
        rs.append(item["r"])
        lengths.append(len(item["s"]))

    # 1. 动态对齐当前 Batch 到最大长度，不足的补 0.0
    padded_strains = pad_sequence(strains, batch_first=True, padding_value=0.0)
    padded_ss = pad_sequence(ss, batch_first=True, padding_value=0.0)
    padded_coords = pad_sequence(coords, batch_first=True, padding_value=0.0)
    stacked_rs = torch.stack(rs)

    # 2. 生成 Padding Mask，形状 (B, Max_L)
    # 比如样本真实长度 200，Max_L 为 600，则 [0:200] 为 False，[200:600] 为 True
    max_len = padded_strains.size(1)
    lengths_tensor = torch.tensor(lengths)
    padding_mask = torch.arange(max_len).expand(len(batch), max_len) >= lengths_tensor.unsqueeze(1)

    return {
        "strain": padded_strains,
        "s": padded_ss,
        "coord": padded_coords,
        "r": stacked_rs,
        "padding_mask": padding_mask  # 把 Mask 送进流水线
    }
