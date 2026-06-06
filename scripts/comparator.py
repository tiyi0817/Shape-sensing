import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class StrainResultComparator:
    def __init__(self, ref_dir, comp_dir, zero_pad=2, tolerance=1e-6,start=None, end=None, apply_hampel=False, hampel_window=5,
                 hampel_n_sigmas=3.0):
        """
        初始化对比类
        :param ref_dir: Reference数据文件夹路径 (例如作为基准的 fine mesh 结果)
        :param comp_dir: Compare待对比数据文件夹路径 (例如粗网格结果)
        :param zero_pad: 过零点附近采样点的消除数量
        :param tolerance: 误差容许度
        :param start: 起始点索引
        :param end: 结尾索引
        :param apply_hampel: 是否开启 Hampel 滤波器剔除异常值 (默认 False)
        :param hampel_window: Hampel滤波器的窗口半宽，实际窗口大小为 2*window + 1
        :param hampel_n_sigmas: 判别异常值的 sigma 倍数，通常设为 3.0
        """
        self.ref_dir = ref_dir
        self.comp_dir = comp_dir
        self.start = start
        self.end = end
        self.zero_pad = zero_pad
        self.tolerance = tolerance
        self.ref_name = self.ref_dir.split("/")[-1]
        self.comp_name = self.comp_dir.split("/")[-1]
        # 滤波器参数
        self.apply_hampel = apply_hampel
        self.hampel_window = hampel_window
        self.hampel_n_sigmas = hampel_n_sigmas

        # 直接加载原始数据 (若 apply_hampel=True 会在加载时自动剔除异常值)
        self.ref_data = self._load_data(self.ref_dir, "基准组(Ref)")
        self.comp_data = self._load_data(self.comp_dir, "对比组(Comp)")

        # 检查数据长度是否一致
        self._check_consistency()

    def _read_csv(self, filepath):
        """按不同编码尝试读取CSV"""
        try:
            return pd.read_csv(filepath, encoding="gb2312", sep="\t")
        except UnicodeDecodeError:
            return pd.read_csv(filepath, encoding="utf-8-sig", sep="\t")

    def _hampel_filter(self, data_array, log_prefix=""):
        """
        基于1阶微分的 Hampel 滤波器与插值修复
        :param data_array: 1D numpy array
        :return: 剔除异常点并插值修复后的 1D numpy array
        """
        s = pd.Series(data_array)
        window_size = 2 * self.hampel_window + 1

        # 1. 计算1阶微分 (前后两点的差分)
        # 使用 bfill() 填充首个元素的 NaN，确保长度一致
        ds = s.diff().bfill()

        # 2. 在1阶微分上计算局部滚动中位数
        rolling_median_ds = ds.rolling(window=window_size, center=True, min_periods=1).median()

        # 3. 在1阶微分上计算局部绝对中位差 (MAD)
        abs_dev_ds = np.abs(ds - rolling_median_ds)
        rolling_mad_ds = abs_dev_ds.rolling(window=window_size, center=True, min_periods=1).median()

        # 4. 计算阈值 (正态分布下 MAD 转换为标准差的缩放系数约为 1.4826)
        # 加上 1e-6 是为了防止数据绝对平滑时 MAD 为 0 导致极其微小的波动被误判
        threshold_ds = np.maximum(self.hampel_n_sigmas * 1.4826 * rolling_mad_ds, 1e-6)

        # 5. 判断异常点：1阶微分的绝对偏差大于阈值
        # 注意：对于一个孤立的毛刺点 i，其跃升差分 ds[i] 和回落差分 ds[i+1] 都会超标，
        # 因此算法会自动将毛刺相关的连续 1~2 个受污染点都标记为 True，非常利于插值。
        outlier_idx = abs_dev_ds > threshold_ds

        # 6. 将异常点设为 NaN，并使用插值进行顺滑修复
        s_filtered = s.copy()
        s_filtered[outlier_idx] = np.nan

        # 使用线性插值 (linear) 填补 NaN
        # 结尾的 bfill() 和 ffill() 用于兜底处理如果异常点恰好在曲线最边缘的情况
        s_filtered = s_filtered.interpolate(method='linear').bfill().ffill()

        num_outliers = outlier_idx.sum()
        if num_outliers > 0:
            print(f"[{log_prefix}] 1阶微分Hampel滤波识别并插值修复了 {num_outliers} 个异常数据点。")

        return s_filtered.values

    def _load_data(self, dir_path, label):
        """读取ANSYS导出的原始文件，提取所需列"""
        data = {}

        # 1. 读取应变数据
        for i, name in enumerate(['纤芯1', '纤芯2', '纤芯3']):
            file_path = os.path.join(dir_path, f"{name}.csv")
            df = self._read_csv(file_path)

            # 提取应变列
            strain_vals = df.iloc[:, 4].values

            # 【应用 Hampel 滤波器】
            if self.apply_hampel:
                strain_vals = self._hampel_filter(strain_vals, log_prefix=f"{label} - {name}")

            if self.start is None:
                self.start = 0

            if self.end is None:
                self.end = len(strain_vals)

            data[f'strain{i + 1}'] = strain_vals[self.start:self.end]

            # 顺便获取弧长 S
            if 's' not in data:
                data['s'] = df.iloc[:, 0].values[self.start:self.end]

        # 2. 读取坐标数据
        for name, col_key in zip(['X', 'Y', 'Z'], ['LOC_DEFX', 'LOC_DEFY', 'LOC_DEFZ']):
            file_path = os.path.join(dir_path, f"{name}.csv")
            df = self._read_csv(file_path)

            target_col = [c for c in df.columns if col_key in c.upper()]
            if target_col:
                data[name.lower()] = df[target_col[0]].values[self.start:self.end]
            else:
                data[name.lower()] = df.iloc[:, 1].values[self.start:self.end]

        return data

    def _check_consistency(self):
        """检查两组数据采样数量是否一致"""
        len_ref = len(self.ref_data['s'])
        len_comp = len(self.comp_data['s'])
        if len_ref != len_comp:
            raise ValueError(f"采样数量不一致! Reference长度: {len_ref}, Compare长度: {len_comp}。")

    import numpy as np

    def _calc_percent_error(self, val_comp, val_ref, threshold=1e-6):
        """
        计算百分比误差：(Comp - Ref) / Ref * 100%

        参数:
        val_comp (np.ndarray): 对比值数组
        val_ref (np.ndarray): 基准值数组
        threshold (float): 绝对值截断阈值，防止“双小”数值噪声
        zero_pad (int): 当检测到过零点时，前后各自需要置零的点的数量（默认前后各2个点）
        """
        # 确保输入是 numpy 数组
        val_comp = np.asarray(val_comp)
        val_ref = np.asarray(val_ref)

        with np.errstate(divide='ignore', invalid='ignore'):
            # 1. 计算绝对误差、百分比误差
            abs_err = np.abs(val_comp - val_ref)
            perc_err = np.where(val_ref != 0, (abs_err / np.abs(val_ref)) * 100, 0.0)

            # 2. 核心修改：若绝对误差小于容许度，则将百分比误差置零
            perc_err[abs_err < self.tolerance] = 0.0

            # --- 3. 新增逻辑：处理过零点附近的插值爆炸 ---
            # 使用 np.sign 提取符号 (-1, 0, 1)，再用 np.diff 计算相邻差异
            # 只要 diff 不为 0，说明在 index 和 index+1 之间发生了过零或符号突变
            signs = np.sign(val_ref)
            crossings = np.where(np.diff(signs) != 0)[0]

            # 创建一个和误差数组等长的布尔掩码
            cross_mask = np.zeros_like(perc_err, dtype=bool)

            for idx in crossings:
                # idx 是过零点发生前的那一个点的索引。过零发生在 idx 和 idx+1 之间。
                # 向前包含 zero_pad 个点，向后包含 zero_pad 个点
                # 使用 max 和 min 防止索引越界
                start_idx = max(0, idx - self.zero_pad + 1)
                end_idx = min(len(perc_err), idx + self.zero_pad + 1)

                cross_mask[start_idx:end_idx] = True

            # 将过零点前后的区域强制抹平为 0
            perc_err[cross_mask] = 0.0

        return perc_err

    def analyze(self):
        """计算绝对误差与百分比误差，并打印统计指标"""
        ref = self.ref_data
        comp = self.comp_data

        # ====== 坐标中心线误差 ======
        dx = comp['x'] - ref['x']
        dy = comp['y'] - ref['y']
        dz = comp['z'] - ref['z']
        self.dist_error = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        print("\n====== 坐标误差统计 ======")
        print(f"位置误差 RMSE: {np.sqrt(np.mean(self.dist_error ** 2)):.6f} mm")
        print(f"位置误差 Max:  {np.max(self.dist_error):.6f} mm\n")

        # ====== 应变误差 ======
        self.strain_errors = {}
        self.strain_perc_errors = {}

        for i in range(1, 4):
            key = f'strain{i}'
            err = comp[key] - ref[key]
            perc_err = self._calc_percent_error(comp[key], ref[key])

            self.strain_errors[key] = err
            self.strain_perc_errors[key] = perc_err

            print(f"====== {key} 误差统计 ======")
            print(f"绝对误差 RMSE: {np.sqrt(np.mean(err ** 2)):.6e}")
            print(f"绝对误差 Max:  {np.max(np.abs(err)):.6e}")
            print(f"百分比误差 Max: {np.max(np.abs(perc_err)):.6f} %")
            print(f"百分比误差 均值(绝对值): {np.mean(np.abs(perc_err)):.6f} %\n")

    def plot_results(self):
        """使用 Plotly 可视化误差对比、百分比图以及原始数据图 (交互式)"""
        s = self.ref_data['s']

        # 创建 3行2列 的子图布局
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                f"Strain Data ({getattr(self, 'ref_name', 'Reference')})",
                f"Strain Data ({getattr(self, 'comp_name', 'Compare')})",
                "Centerline Position Error",
                "Filtered Strain1 Profile Comparison",
                "Strain Absolute Error (Post-filter)",
                "Strain Percentage Error (%) (Post-filter)"
            ),
            horizontal_spacing=0.08,
            vertical_spacing=0.1
        )

        # --- 第一行 左：基准组数据 ---
        fig.add_trace(
            go.Scatter(x=s, y=self.ref_data['strain1'], name='Ref Core1', mode='lines', line=dict(color='blue')), row=1,
            col=1)
        fig.add_trace(
            go.Scatter(x=s, y=self.ref_data['strain2'], name='Ref Core2', mode='lines', line=dict(color='orange')),
            row=1, col=1)
        fig.add_trace(
            go.Scatter(x=s, y=self.ref_data['strain3'], name='Ref Core3', mode='lines', line=dict(color='green')),
            row=1, col=1)

        # --- 第一行 右：对比组数据 ---
        fig.add_trace(go.Scatter(x=s, y=self.comp_data['strain1'], name='Comp Core1', mode='lines',
                                 line=dict(color='blue', dash='dash')), row=1, col=2)
        fig.add_trace(go.Scatter(x=s, y=self.comp_data['strain2'], name='Comp Core2', mode='lines',
                                 line=dict(color='orange', dash='dash')), row=1, col=2)
        fig.add_trace(go.Scatter(x=s, y=self.comp_data['strain3'], name='Comp Core3', mode='lines',
                                 line=dict(color='green', dash='dash')), row=1, col=2)

        # --- 第二行 左：中心线误差 ---
        fig.add_trace(
            go.Scatter(x=s, y=self.dist_error, name='Position Error', mode='lines', line=dict(color='purple')), row=2,
            col=1)

        # --- 第二行 右：修复后的单根纤芯对比 ---
        fig.add_trace(go.Scatter(x=s, y=self.ref_data['strain1'], name='Ref Strain1 (Filtered)', mode='lines',
                                 line=dict(color='blue')), row=2, col=2)
        fig.add_trace(go.Scatter(x=s, y=self.comp_data['strain1'], name='Comp Strain1 (Filtered)', mode='lines',
                                 line=dict(color='red', dash='dash')), row=2, col=2)

        # --- 第三行 左：修复后的绝对误差 ---
        fig.add_trace(go.Scatter(x=s, y=self.strain_errors['strain1'], name='Strain1 Abs Error', mode='lines'), row=3,
                      col=1)
        fig.add_trace(go.Scatter(x=s, y=self.strain_errors['strain2'], name='Strain2 Abs Error', mode='lines'), row=3,
                      col=1)
        fig.add_trace(go.Scatter(x=s, y=self.strain_errors['strain3'], name='Strain3 Abs Error', mode='lines'), row=3,
                      col=1)

        # --- 第三行 右：百分比误差 ---
        fig.add_trace(go.Scatter(x=s, y=self.strain_perc_errors['strain1'], name='Strain1 % Error', mode='lines'),
                      row=3, col=2)
        fig.add_trace(go.Scatter(x=s, y=self.strain_perc_errors['strain2'], name='Strain2 % Error', mode='lines'),
                      row=3, col=2)
        fig.add_trace(go.Scatter(x=s, y=self.strain_perc_errors['strain3'], name='Strain3 % Error', mode='lines'),
                      row=3, col=2)

        # --- 设置坐标轴标签 ---
        fig.update_xaxes(title_text="Arc Length (mm)")
        fig.update_yaxes(title_text="Strain", row=1, col=1)
        fig.update_yaxes(title_text="Strain", row=1, col=2)
        fig.update_yaxes(title_text="Absolute Error (mm)", row=2, col=1)
        fig.update_yaxes(title_text="Strain", row=2, col=2)
        fig.update_yaxes(title_text="Error Value", row=3, col=1)
        fig.update_yaxes(title_text="Percentage Error (%)", row=3, col=2)

        # --- 布局更新与开启鼠标划线 (十字准星与统一悬停) ---
        fig.update_layout(
            height=1200,
            # width=1600,
            title_text="Strain Analysis Results",
            # 统一 x 轴的悬停提示，鼠标移过时会出现竖线并同时显示该位置所有的 Y 值
            hovermode="x unified",
            # 图例设置：将其放在右上角或者顶部，防止挡住图表
            # legend=dict(
            #     orientation="v",
            #     yanchor="top",
            #     y=1,
            #     xanchor="left",
            #     x=1.02
            # )
        )

        # 开启 X、Y 轴的 spike (尖峰线/十字准星)，增强鼠标划线体验
        fig.update_xaxes(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            showline=True,
            showgrid=True
        )
        fig.update_yaxes(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            showline=True,
            showgrid=True
        )

        # 渲染出图 (如果是 Jupyter Notebook 会直接显示互动部件，如果是脚本会打开浏览器)
        fig.show()
