# -*- coding: utf-8 -*-

import os
from unittest.mock import inplace

import pandas as pd
import numpy as np
import json
# 下次再打包要加入编号
RAW_DIR = "D:/20225225/fiber_data/dpf_dataset/fixed_distance_r"
# 修改输出目录为上一级，直接保存为一个 total 文件
OUT_DIR = "D:/20225225/Transformer_MLP/data/origin"
OUT_FILE = os.path.join(OUT_DIR, "fixed_distance_r.npy")

os.makedirs(OUT_DIR, exist_ok=True)


def process_one_case(case_path):
    """
    处理一个case，返回该case下所有合法的样本字典列表
    """
    samples_list = []

    # === 读取 meta.json (每个case只需读一次) ===
    meta_src = os.path.join(case_path, "meta.json")
    r_val = None
    if os.path.exists(meta_src):
        with open(meta_src, "r") as f:
            meta = json.load(f)

        # 提前提取出 r (全局 token 变量)，方便后续 Dataset 直接使用
        if "core_positions" in meta:
            r_val = np.array(meta["core_positions"]).flatten().astype(np.float32)
        elif "r" in meta:
            r_val = np.array(meta["r"]).astype(np.float32)

    for file in os.listdir(case_path):
        if not file.endswith(".csv"):
            continue

        file_path = os.path.join(case_path, file)

        try:
            df = pd.read_csv(file_path, encoding='utf-8-sig', sep="\t")
            df = df.interpolate(method='linear', limit_direction='both')
        except Exception as e:
            print(f"❌ 读取失败: {file_path}")
            continue

        # === 提取数据 ===
        try:
            # df[["f1", "f2", "f3"]] = df[["f1", "f2", "f3"]].sub(df["center"], axis=0)
            # print("已修正轴向干扰")
            coords = df[["X", "Y", "Z"]].values.astype(np.float32)
            strain = df[["f1", "f2", "f3", "center"]].values.astype(np.float32)
            core_coords = df[["X_f1","Y_f1","Z_f1","X_f2","Y_f2","Z_f2","X_f3","Y_f3","Z_f3"]].values.astype(np.float32)
            s = df["S"].values.astype(np.float32)
        except:
            print(f"❌ 列错误: {file_path}")
            continue

        # === 排序 ===
        idx_sort = np.argsort(s)
        s = s[idx_sort]
        coords = coords[idx_sort]
        strain = strain[idx_sort]

        # === 组装单个样本字典 ===
        sample_dict = {
            "strain": strain,
            "s": s[:, None],  # 增加一个维度变为 (N, 1)，适配网络的位置编码输入
            "coord": coords,
            "core_coords": core_coords,
            "r": r_val if r_val is not None else np.zeros(9, dtype=np.float32)  # 防御性回退
        }

        samples_list.append(sample_dict)

    return samples_list


def main():
    all_samples = []

    for dp in os.listdir(RAW_DIR):
        dp_path = os.path.join(RAW_DIR, dp)

        if not os.path.isdir(dp_path):
            continue

        for case in os.listdir(dp_path):
            case_path = os.path.join(dp_path, case)

            if not os.path.isdir(case_path):
                continue

            case_samples = process_one_case(case_path)
            all_samples.extend(case_samples)

            if len(case_samples) > 0:
                print(f"成功提取 {len(case_samples)} 个样本 <- {case_path}")

    print(f"\n====== 核心数据提取完毕 ======")
    print(f"总计保留样本数: {len(all_samples)}")

    print(f"正在打包写入至 {OUT_FILE} ...")
    # allow_pickle=True 是保存 Python 字典列表必须的参数
    np.save(OUT_FILE, np.array(all_samples, dtype=object), allow_pickle=True)
    print("🎉 保存成功！")


if __name__ == "__main__":
    main()
