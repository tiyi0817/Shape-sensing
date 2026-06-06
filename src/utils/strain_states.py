import numpy as np
import matplotlib.pyplot as plt
import os
import json


def process_eval_data(raw_npy_path, limit, mean, std, save_path=None):
    data = np.load(raw_npy_path, allow_pickle=True)
    processed = []

    if save_path is None:
        save_path = raw_npy_path

    for item in data:
        # 1. 同样要剔除物理极值/传感器噪点
        if np.max(np.abs(item["strain"])) > limit:
            continue

        # 2. 继承训练集的参数进行归一化
        new_item = item.copy()
        new_item["strain"] = (new_item["strain"] - mean) / std
        processed.append(new_item)

    if save_path:
        import os
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        np.save(save_path, processed, allow_pickle=True)
        print(f"✅ 清洗并归一化后的验证/测试集已安全落地至: {save_path}")

    return np.array(processed)


def compute_score_per_sample(data):
    """
    🌟 新增/修改：计算逐样本的代表分数 (三芯综合应变能 L2 Norm)
    解决单一芯 max 无法表征整体弯曲/拉伸姿态的问题。
    """
    scores = []
    for sample in data:
        strain = np.array(sample["strain"])
        # 计算每个时间步的综合应变能： sqrt(s1^2 + s2^2 + s3^2)
        energy_curve = np.sqrt(np.sum(strain ** 2, axis=-1))
        # 取整条曲线中能量最大的一瞬，作为该样本的代表分数
        scores.append(np.max(energy_curve))

    score_list = np.array(scores)
    return score_list


def plot_histogram(score_list, log_scale=False, bins=100):
    """绘制分数直方图"""

    plt.figure(figsize=(10, 5))
    plt.hist(score_list + 1e-8, bins=bins, edgecolor='black', alpha=0.7)
    if log_scale:
        plt.yscale("log")
        plt.title("Sample Deformation Energy Distribution (Log Scale)")
        plt.ylabel("Log Frequency")
    else:
        plt.title("Sample Deformation Energy Distribution")
        plt.ylabel("Frequency")
    plt.xlabel("Max Energy Score (L2 Norm)")
    plt.show()


# 整个工程中最为基础的类，负责数据集的统计、清洗、归一化
# 后续细化代码时，应当建立三个类以细化功能，1.数据结构类，负责数据的读取
# 2.统计类，负责数据集的统计，并将信息发送给后面的处理类
# 3.处理类，负责数据集的清洗、归一化等等功能
class StrainStats:
    def __init__(self, npy_path, start=0, end=None, score_type="L2"):
        """
        初始化：读取数据
        npy_path: 数据文件路径
        start: 剔除开头的节点数量 (默认0)
        end: 截取到结尾的节点位置 (支持负数，例如 -50 表示剔除结尾50个点)
        """
        self.npy_path = npy_path
        self.score_type = score_type
        self.start = start
        self.end = end
        self.data = None
        # 🌟 修改：不再叫 max_list，改叫 score_list，代表综合变形能量分数
        self.score_list = None
        self.strain_mean = None
        self.strain_std = None

        self.load_data()

    def load_data(self):
        # 重新加载数据，保证每次运行 load_data 都是对原始数据切片
        data = np.load(self.npy_path, allow_pickle=True)
        processed_data = []

        for sample in data:
            start = self.start
            # 处理 end 边界
            if self.end is None:
                end = len(sample["s"])
            else:
                end = self.end

            # 1. 截取有效的信号段
            sample["strain"] = sample["strain"][start:end]
            sample["s"] = sample["s"][start:end]
            sample["coord"] = sample["coord"][start:end]

            # 删除训练中不需要的 core_coords 键值对，释放内存
            if "core_coords" in sample:
                # 提取截断后的真实起点三芯坐标，赋给 r
                sample["r"] = sample["core_coords"][start]
                del sample["core_coords"]

            processed_data.append(sample)

        self.data = np.array(processed_data)
        print(f"数据加载完成：已按索引 [start={self.start}, end={self.end}] 剔除两端约束跳变。")
        print("已提取三芯起点坐标至 'r'，并从样本中移除了 'core_coords' 数据。")

    def compute_score_per_sample(self):  # 后续应当加入控制单通道统计或多通道统计的变量
        """
        🌟 新增/修改：计算逐样本的代表分数 (三芯综合应变能 L2 Norm)
        解决单一芯 max 无法表征整体弯曲/拉伸姿态的问题。
        """
        if self.score_type == "L2":
            print("按照 L2 Norm 进行样本统计")
            scores = []
            for sample in self.data:
                strain = np.array(sample["strain"])
                # 计算每个时间步的综合应变能： sqrt(s1^2 + s2^2 + s3^2)
                energy_curve = np.sqrt(np.sum(strain ** 2, axis=-1))
                # 取整条曲线中能量最大的一瞬，作为该样本的代表分数
                scores.append(np.max(energy_curve))

            self.score_list = np.array(scores)
        elif self.score_type == "strain":
            print("按照应变进行样本统计")
            self.score_list = np.array([np.max(np.abs(np.array(sample["strain"]))) for sample in self.data])
        elif self.score_type == "distance":
            print("按照节点位移大小进行样本统计")
            scores = []
            for sample in self.data:
                coords = np.array(sample["coord"][:, [0, 2]])
                # 计算每个时间步的位移
                movement = np.sqrt(np.sum(coords ** 2, axis=-1))
                # 取整条曲线中位移最大的一瞬，作为该样本的代表分数
                scores.append(np.max(movement))

            self.score_list = np.array(scores)
        elif self.score_type == "curvature":
            print("按照离散几何外接圆曲率进行样本统计")
            scores = []
            for sample in self.data:
                coords = np.array(sample["coord"])  # 假设 shape 为 (N, 3)

                # 如果坐标点少于3个，无法计算曲率
                if len(coords) < 3:
                    scores.append(0.0)
                    continue

                # 提取相邻的三个点集合 A, B, C
                A = coords[:-2]
                B = coords[1:-1]
                C = coords[2:]

                # 计算边向量
                AB = B - A
                BC = C - B
                AC = C - A

                # 计算三边长度
                a = np.linalg.norm(AB, axis=-1)
                b = np.linalg.norm(BC, axis=-1)
                c = np.linalg.norm(AC, axis=-1)

                # 计算叉乘 ||AB x BC|| (即三角形面积的 2 倍)
                cross_prod = np.cross(AB, BC)
                cross_norm = np.linalg.norm(cross_prod, axis=-1)

                # 计算离散曲率 kappa
                # 加上 1e-12 防止完全重合的异常点导致除零
                kappa = (2.0 * cross_norm) / (a * b * c + 1e-12)

                # 取整条曲线中曲率最大的一点
                scores.append(np.max(kappa))

            self.score_list = np.array(scores)

        return self.score_list

    def summary_stats(self, percentiles=None):
        """打印评分统计信息和分位数"""
        if percentiles is None:
            percentiles = [50, 75, 90, 95, 99, 100]
        if self.score_list is None:
            self.compute_score_per_sample()

        print("===== 每条样本综合形变能量(L2 Norm)统计 =====")
        print(f"min:  {self.score_list.min():.6f}")
        print(f"max:  {self.score_list.max():.6f}")
        print(f"mean: {self.score_list.mean():.6f}")
        print(f"std:  {self.score_list.std():.6f}")

        values = np.percentile(self.score_list, percentiles)
        print("\n===== 能量分数分位数 =====")
        for p, v in zip(percentiles, values):
            print(f"{p}% : {v:.6f}")

    def plot_histogram(self, log_scale=False, bins=100):
        """绘制分数直方图"""
        if self.score_list is None:
            self.compute_score_per_sample()

        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['font.size'] = 16
        plt.rcParams['axes.linewidth'] = 1.2
        plt.rcParams['xtick.direction'] = 'in'
        plt.rcParams['ytick.direction'] = 'in'

        plt.figure(figsize=(7, 5))
        plt.hist(self.score_list + 1e-8, bins=bins, edgecolor='black', alpha=0.7)
        if log_scale:
            plt.yscale("log")
            plt.title("Sample Deformation Energy Distribution (Log Scale)")
            plt.ylabel("Log Frequency")
        else:
            plt.title("Sample Deformation Energy Distribution")
            plt.ylabel("Frequency")
        plt.xlabel("Max Curvature (mm$^{-1}$)")
        plt.tight_layout()
        plt.savefig(f'dataset{log_scale}.svg', dpi=600, bbox_inches='tight')
        plt.show()

    import os
    import numpy as np

    def remove_extremes(self, limit=350.0, save_path=None, extreme_save_path=None):
        """
        物理剔除极端异常值 (噪声/仿真奇异点)，并将罕见/异常集独立保存

        参数:
            limit (float): 判定异常的物理上限阈值
            save_path (str): 纯净版数据集的保存路径
            extreme_save_path (str): 罕见/异常数据集的保存路径
        """
        if self.score_list is None:
            self.compute_score_per_sample()

        # 🌟 修改：同时获取正常索引和罕见(异常)索引
        valid_idx = np.where(self.score_list <= limit)[0]
        extreme_idx = np.where(self.score_list > limit)[0]

        original_size = len(self.data)
        cleaned_size = len(valid_idx)
        removed_count = len(extreme_idx)

        print(f"\n====== 极端值清洗 (物理上限阈值: {limit}) ======")
        print(f"清洗前总样本数: {original_size}")
        print(f"分离出罕见/异常数据: {removed_count} (占比: {removed_count / original_size:.2%})")
        print(f"剩余纯净样本数: {cleaned_size}")

        if cleaned_size == 0:
            raise ValueError("所有数据均超出了 limit，请检查阈值设置！")

        # 🌟 关键步骤：在覆盖 self.data 之前，先把罕见集提取出来
        extreme_data = self.data[extreme_idx]

        # 更新内存中的数据为纯净集
        self.data = self.data[valid_idx]
        self.score_list = self.score_list[valid_idx]

        # 1. 保存纯净集 (正常样本)
        if save_path:
            parent_dir = os.path.dirname(save_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            np.save(save_path, self.data, allow_pickle=True)
            print(f"✅ 纯净版总数据集已安全落地至: {save_path}")

        # 2. 🌟 保存罕见集 (异常/极端样本)
        if extreme_save_path:
            if removed_count > 0:
                ext_parent_dir = os.path.dirname(extreme_save_path)
                if ext_parent_dir:
                    os.makedirs(ext_parent_dir, exist_ok=True)
                np.save(extreme_save_path, extreme_data, allow_pickle=True)
                print(f"🚨 罕见集(异常数据)已安全隔离至: {extreme_save_path}")
            else:
                print("✨ 本次清洗未发现罕见/异常数据，无需保存罕见集。")

        return self.data

    def extract_balanced_data(
            self,
            lower_limit=None,  # 🌟 修改：默认为 None
            upper_limit=None,  # 🌟 修改：默认为 None
            target_size=None,
            mapping_mode="density",  # 🌟 修改：默认推荐改为 'density' (密度均衡)，也可选 'poly', 'exp'
            alpha=20.0,
            power=2.0,
            normalize=True,
            external_mean=None,
            external_std=None,
            save=False,
    ):
        """核心方法：丢弃极端数据 -> 加权抽取 -> 归一化"""
        if self.score_list is None:
            self.compute_score_per_sample()

        # 🌟 修改：动态计算上下限
        if lower_limit is None:
            lower_limit = np.min(self.score_list)
            print(f"自动设置 lower_limit = {lower_limit:.6f}")

        if upper_limit is None:
            upper_limit = np.max(self.score_list)
            print(f"自动设置 upper_limit = {upper_limit:.6f}")

        # --- 第一步：上下限截断 ---
        valid_idx = np.where((self.score_list >= lower_limit) & (self.score_list <= upper_limit))[0]
        valid_data = self.data[valid_idx]
        valid_score_list = self.score_list[valid_idx]

        print("\n===== 数据清洗与重采样 =====")
        print(f"原始数据量: {len(self.data)}")
        print(f"有效数据量: {len(valid_data)} (剔除了 {len(self.data) - len(valid_data)} 个越界样本)")

        if len(valid_data) == 0:
            raise ValueError("过滤后没有有效数据，请检查上下限设置！")

        # --- 第二步：计算抽样权重 ---
        if mapping_mode == "density":
            # 🌟 新增：反比例密度加权 (追求直方图绝对平坦)
            # 将数据分为 50 个区间，计算每个区间的样本数
            counts, bin_edges = np.histogram(valid_score_list, bins=50)
            # 找到每个样本所属的区间索引
            bin_indices = np.digitize(valid_score_list, bin_edges) - 1
            bin_indices = np.clip(bin_indices, 0, len(counts) - 1)
            # 权重为区间样本数的倒数 (加上 1e-6 防止除以零)
            weights = 1.0 / (counts[bin_indices] + 1e-6)

        else:
            # 原有的多项式/指数映射 (追求强化极值)
            norm_amps = valid_score_list / upper_limit
            if mapping_mode == "poly":
                weights = 1.0 + alpha * (norm_amps ** power)
            elif mapping_mode == "exp":
                weights = np.exp(alpha * norm_amps)
            elif mapping_mode is None:
                print("不采用重采样")
            else:
                raise ValueError("mapping_mode 必须是 'density', 'poly' 或 'exp'")

        # --- 第三步：加权有放回重采样 ---
        if target_size is None:
            target_size = len(valid_data)

        if mapping_mode is not None:
            probabilities = weights / np.sum(weights)
            sampled_indices = np.random.choice(
                len(valid_data),
                size=target_size,
                replace=True,
                p=probabilities
            )
            resampled_data = valid_data[sampled_indices]
            print(f"采用 [{mapping_mode}] 策略重采样完成，最终产出样本量: {len(resampled_data)}")
        else:
            resampled_data = valid_data
            print(f"不重采样，最终产出样本量: {len(resampled_data)}")

        # --- 第四步：归一化 ---
        if normalize:
            if external_mean is not None and external_std is not None:
                # 🌟 外部传入的也应当是一个统一的标量，而非数组
                self.strain_mean = np.float32(external_mean)
                self.strain_std = np.float32(external_std)
                print(
                    f"🌟 使用外部传入的参数进行全局统一归一化: Mean={self.strain_mean:.4f}, Std={self.strain_std:.4f}")
            else:
                all_valid_strains = np.concatenate([d["strain"] for d in valid_data], axis=0)

                # 🌟 核心修正：去掉 axis=0，对展平后的所有通道计算全局唯一标量
                self.strain_mean = np.mean(all_valid_strains)
                self.strain_std = np.std(all_valid_strains) + 1e-10
                print(f"🌟 自动计算全局统一归一化参数: Mean={self.strain_mean:.4f}, Std={self.strain_std:.4f}")

            processed_data = []
            for item in resampled_data:
                new_item = item.copy()
                # 这里的 strain 减去和除以的都是单一标量，完美保留了多通道间的物理差值
                new_item["strain"] = (new_item["strain"] - self.strain_mean) / self.strain_std
                processed_data.append(new_item)

            print(f"已执行多通道共享参数的全局 Z-Score 归一化。")
            final_data = np.array(processed_data)
        else:
            final_data = resampled_data

        if save:
            save_path = self.npy_path
            parent_dir = os.path.dirname(save_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            np.save(save_path, final_data, allow_pickle=True)
            print(f"✅ 平衡并归一化后的数据集已保存至: {save_path}")

        return final_data

    def save_norm_params(self, json_path):
        """保存归一化参数"""
        if self.strain_mean is None or self.strain_std is None:
            raise ValueError("尚未计算均值和标准差！请先执行 extract_balanced_data(normalize=True)")

        parent_dir = os.path.dirname(json_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        params = {
            "strain_mean": self.strain_mean.tolist(),
            "strain_std": self.strain_std.tolist()
        }

        with open(json_path, 'w') as f:
            json.dump(params, f, indent=4)

        print(f"✅ 归一化参数已安全保存至: {json_path}")

    def summary_stats_per_channel(self, percentiles=None, channel_names=None):
        """
        新增：独立统计每个应变通道的全局所有节点数据（不仅限于最大值）
        """
        if percentiles is None:
            percentiles = [50, 75, 90, 95, 99, 100]
        if channel_names is None:
            # 默认假设有四列应变：f1, f2, f3, center
            channel_names = ["Core 1 (f1)", "Core 2 (f2)", "Core 3 (f3)", "Center"]

        # 将所有样本的 strain 数据在序列维度（节点维度）上拼接起来
        # 结果 shape: (总节点数, 通道数)
        all_strains = np.concatenate([sample["strain"] for sample in self.data], axis=0)
        num_channels = all_strains.shape[1]

        print("===== 全局逐点应变统计 (独立通道) =====")
        print(f"数据总点数: {len(all_strains)} points")

        for i in range(num_channels):
            ch_data = all_strains[:, i]
            name = channel_names[i] if i < len(channel_names) else f"Channel {i + 1}"

            print(f"\n--- {name} ---")
            print(f"min:  {ch_data.min():.6f}")
            print(f"max:  {ch_data.max():.6f}")
            print(f"mean: {ch_data.mean():.6f}")
            print(f"std:  {ch_data.std():.6f}")

            values = np.percentile(ch_data, percentiles)
            for p, v in zip(percentiles, values):
                print(f"{p}% : {v:.6f}")

    def plot_histogram_per_channel(self, bins=100, log_scale=False, channel_names=None):
        """
        新增：分通道绘制全局所有节点数据的直方图 (纵向排列子图)
        """
        import matplotlib.pyplot as plt

        if channel_names is None:
            channel_names = ["Core 1 (f1)", "Core 2 (f2)", "Core 3 (f3)", "Center"]

        # 同样，拼接所有的点
        all_strains = np.concatenate([sample["strain"] for sample in self.data], axis=0)
        num_channels = all_strains.shape[1]

        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['font.size'] = 16
        plt.rcParams['axes.linewidth'] = 1.2
        plt.rcParams['xtick.direction'] = 'in'
        plt.rcParams['ytick.direction'] = 'in'

        # 根据通道数动态创建纵向排列的画布
        fig, axes = plt.subplots(num_channels, 1, figsize=(10, 3 * num_channels))
        if num_channels == 1:
            axes = [axes]

        for i in range(num_channels):
            ch_data = all_strains[:, i]
            name = channel_names[i] if i < len(channel_names) else f"Channel {i + 1}"

            # 绘制直方图，给不同通道分配不同的颜色（C0, C1, C2... 是 matplotlib 默认色环）
            axes[i].hist(ch_data, bins=bins, edgecolor='black', alpha=0.7, color=f'C{i}')

            if log_scale:
                axes[i].set_yscale("log")
                axes[i].set_ylabel("Log Frequency")
            else:
                axes[i].set_ylabel("Frequency")

            axes[i].set_title(f"Point-wise Strain Distribution: {name}")
            axes[i].set_xlabel("Strain Value")

        plt.tight_layout()
        plt.savefig(f'dataset_channels_log{log_scale}.svg', dpi=600, bbox_inches='tight')
        plt.show()

    def plot_histogram_per_channel_plotly(self, bins=100, log_scale=False, channel_names=None):
        """
        使用 Plotly 分通道绘制全局所有节点数据的直方图 (纵向排列子图)，并开启交互式鼠标虚线
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        import numpy as np

        if channel_names is None:
            channel_names = ["Core 1 (f1)", "Core 2 (f2)", "Core 3 (f3)", "Center"]

        # 拼接所有的点
        all_strains = np.concatenate([sample["strain"] for sample in self.data], axis=0)
        num_channels = all_strains.shape[1]

        # 动态生成子图标题
        titles = [
            f"Point-wise Strain Distribution: {channel_names[i] if i < len(channel_names) else f'Channel {i + 1}'}"
            for i in range(num_channels)]

        # 创建纵向子图 (指定行数、列数和标题)
        fig = make_subplots(rows=num_channels, cols=1, subplot_titles=titles, vertical_spacing=0.08)

        # 默认颜色循环 (类似 matplotlib 的 C0, C1, C2...)
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        for i in range(num_channels):
            ch_data = all_strains[:, i]
            name = channel_names[i] if i < len(channel_names) else f"Channel {i + 1}"
            color = colors[i % len(colors)]

            # 添加直方图 Trace
            fig.add_trace(
                go.Histogram(
                    x=ch_data,
                    nbinsx=bins,
                    name=name,
                    marker_color=color,
                    opacity=0.75,
                    marker=dict(line=dict(color='black', width=0.5))  # 给每个柱子加上黑色细边框
                ),
                row=i + 1, col=1
            )

            # 配置 Y 轴 (对数/线性)
            y_label = "Log Frequency" if log_scale else "Frequency"
            fig.update_yaxes(title_text=y_label, row=i + 1, col=1)
            if log_scale:
                fig.update_yaxes(type="log", row=i + 1, col=1)

            # 配置 X 轴
            fig.update_xaxes(title_text="Strain Value", row=i + 1, col=1)

            # 🌟 开启鼠标交互虚线 (Spikelines)
            # spikemode="across" 代表虚线贯穿整个绘图区
            fig.update_xaxes(
                showspikes=True, spikemode="across", spikethickness=1, spikedash="dash", spikecolor="#555555", showgrid=False,
                row=i + 1, col=1
            )
            fig.update_yaxes(
                showspikes=True, spikemode="across", spikethickness=1, spikedash="dash", spikecolor="#555555", showgrid=False,
                row=i + 1, col=1
            )

        # 全局布局设置
        fig.update_layout(
            height=300 * num_channels,  # 根据通道数动态调整总高度
            width=700,
            showlegend=False,
            font=dict(family="Times New Roman", size=15),
            hovermode="closest",  # 配合虚线，悬停时显示最近的数据点信息
            plot_bgcolor='white',  # 纯白背景
            margin=dict(l=60, r=40, t=60, b=40)
        )

        # 加上类似 Matplotlib 的全包围黑色边框
        fig.update_xaxes(showline=True, linewidth=1.5, linecolor='black', mirror=True, gridcolor='#E5E5E5')
        fig.update_yaxes(showline=True, linewidth=1.5, linecolor='black', mirror=True, gridcolor='#E5E5E5')

        config = {
            'toImageButtonOptions': {
                'format': 'svg',  # 设置下载格式为 svg
                'filename': f'dataset_channels_log{log_scale}',  # 默认文件名
                'height': 300 * num_channels,
                'width': 700,  # 保持与 layout 一致的比例
                'scale': 1  # 对于矢量图(SVG)，scale 通常设为 1 即可，因为它本身就是坐标描述
            },
            'displaylogo': False,  # 可选：隐藏 Plotly 官方 logo，让工具栏更清爽
            'responsive': True  # 让图表随窗口大小自适应
        }

        # 在 Jupyter 中显示
        fig.show(config=config)

        # # 尝试保存为 SVG (Plotly 导出静态图需要 kaleido 库)
        # try:
        #     fig.write_image(f'dataset_channels_log{log_scale}.svg')
        #     print(f"✅ SVG 图片已保存为: dataset_channels_log{log_scale}.svg")
        # except ValueError:
        #     print("⚠️ 提示: Plotly 保存 SVG 需要安装 kaleido。请在终端运行: pip install -U kaleido")
