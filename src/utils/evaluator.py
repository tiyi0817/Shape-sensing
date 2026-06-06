import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
# from IPython.display import clear_output
from IPython.display import display, clear_output
import ipywidgets as widgets


class FiberEvaluator:
    def __init__(self, predictor=None, trad_predictor=None, test_path=None):
        """
        test_path: 可以是一个指向多个样本的 .npy 文件路径，
                   也可以是一个包含多个 CSV 文件夹的目录路径。
        """
        self.predictor = predictor
        self.trad_predictor = trad_predictor
        self.test_path = test_path
        self.is_npy = test_path.endswith('.npy')

    def data_generator(self):
        """
        【核心数据流引擎】使用 yield 实现的生成器。
        无论底层是 NPY 还是 CSV，对外统一输出: (样本ID, 原始数据, 预测坐标, S轴, 真实坐标)
        """
        # ==========================================
        # 模式 A：流水线加载 .npy 文件
        # ==========================================
        trad_coord = None
        if self.is_npy:
            data_array = np.load(self.test_path, allow_pickle=True)
            for idx, item in enumerate(data_array):
                # 1. 组装字典
                raw_data = {
                    "strain": item["strain"],
                    "s": item["s"],
                    "r": item.get("r", np.zeros(9, dtype=np.float32))
                }

                # 2. 推理 (NPY 应变已归一化，传入 True)
                pred_coord = self.predictor.predict_one(raw_data, strain_already_norm=True)
                pred_s = raw_data["s"].flatten()
                if self.trad_predictor is not None:
                    trad_coord = self.trad_predictor.predict_single(raw_data['strain'], pred_s, raw_data['r'])
                    print('求解完成')

                real_coord = item["coord"]

                # 每次吐出一个样本，暂停等待
                yield f"NPY_Sample_{idx}", raw_data, pred_coord, pred_s, real_coord, trad_coord

        # ==========================================
        # 模式 B：流水线加载 CSV 文件夹目录
        # ==========================================
        else:
            samples = sorted(os.listdir(self.test_path))
            for sample_name in samples:
                sample_path = os.path.join(self.test_path, sample_name)
                if not os.path.isdir(sample_path): continue

                # 1. 提取原始数据
                raw_data = self.predictor.load_one(sample_path)

                # 2. 推理 (CSV 应变未归一化，传入 False)
                pred_coord = self.predictor.predict_one(raw_data, strain_already_norm=False)
                pred_s = raw_data["s"].flatten()

                # 3. 提取真实坐标 (兼容大小写列名)
                coord_df = pd.read_csv(os.path.join(sample_path, "coord.csv"))
                if "X" in coord_df.columns:
                    real_coord = coord_df[["X", "Y", "Z"]].values
                else:
                    real_coord = coord_df[["x", "y", "z"]].values

                # 每次吐出一个样本，暂停等待
                yield sample_name, raw_data, pred_coord, pred_s, real_coord, trad_coord

    def run_slideshow(self, enhance=False, sleep_time=6):
        """
        开启自动播放模式，评估整个测试集
        它从 data_generator 不断索取数据并送入绘图函数
        """

        # 这里的 for 循环就是在疯狂压榨 yield 生成器
        for sample_id, raw_data, pred_coord, pred_s, real_coord in self.data_generator():
            clear_output(wait=True)
            if enhance:
                self._draw_detailed_diagnostics(sample_id, raw_data, pred_coord, pred_s, real_coord)
            else:
                self._draw_sample(sample_id, raw_data, pred_coord, pred_s, real_coord)
            time.sleep(sleep_time)

    def run_interactive_slideshow(self, enhance=False):
        """
        开启交互播放模式，使用按钮按键换页
        """
        # 1. 将生成器转换为迭代器，以便我们可以手动调用 next()
        data_iterator = iter(self.data_generator())

        # 2. 创建 UI 组件：一个按钮和一个专用的输出区域
        btn_next = widgets.Button(
            description="下一页 (Next) ⏭️",
            button_style="info",  # 可以是 'success', 'info', 'warning', 'danger'
            tooltip="点击查看下一个样本"
        )
        out_area = widgets.Output()

        # 3. 定义按钮点击后的回调函数
        def on_button_clicked(b):
            with out_area:
                # 清除之前的图像 (wait=True 可以避免闪烁)
                clear_output(wait=True)
                try:
                    # 获取下一个样本
                    sample_id, raw_data, pred_coord, pred_s, real_coord, trad_coord = next(data_iterator)

                    # 绘制图像
                    if enhance:
                        self._draw_detailed_diagnostics(sample_id, raw_data, pred_coord, pred_s, real_coord)
                    else:
                        # self._draw_sample(sample_id, raw_data, pred_coord, pred_s, real_coord, trad_coord)
                        self._draw_sample(sample_id, raw_data, pred_coord, pred_s, real_coord, trad_coord)

                except StopIteration:
                    # 如果生成器耗尽，提示结束并禁用按钮
                    print("✅ 测试集已全部浏览完毕！")
                    btn_next.disabled = True
                    btn_next.description = "已结束"

        # 4. 绑定点击事件
        btn_next.on_click(on_button_clicked)

        # 5. 显示按钮和输出区域
        display(btn_next, out_area)

        # 6. 自动触发一次点击，显示第一张图
        on_button_clicked(None)

    def evaluate_single_csv(self, sample_name, enhance=False):
        """(辅助功能) 仅用于在 CSV 模式下，指定评估某一个特定文件夹"""
        if self.is_npy:
            print("❌ NPY 模式无法通过文件夹名单独评估，请使用 run_slideshow()。")
            return

        sample_path = os.path.join(self.test_path, sample_name)
        raw_data = self.predictor.load_one(sample_path)
        pred_coord = self.predictor.predict_one(raw_data, strain_already_norm=False)
        pred_s = raw_data["s"].flatten()

        if self.trad_predictor is not None:
            trad_coord = self.trad_predictor.predict_single(raw_data['strain'], pred_s, raw_data['r'])
        else:
            trad_coord = None

        coord_df = pd.read_csv(os.path.join(sample_path, "coord.csv"))
        real_coord = coord_df[["X", "Y", "Z"]].values if "X" in coord_df.columns else coord_df[["x", "y", "z"]].values

        if enhance:
            self._draw_detailed_diagnostics(sample_name, raw_data, pred_coord, pred_s, real_coord)
        else:
            self._draw_sample(sample_name, raw_data, pred_coord, pred_s, real_coord, trad_coord)

    # ==========================================
    # 以下为纯净的绘图引擎 (只负责渲染，不碰文件系统)
    # ==========================================
    def _draw_sample(self, sample_id, raw_data, pred_coord, pred_s, real_coord, trad_coord):
        """标准的 左3D 右误差 面板"""
        import numpy as np
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        # 假设前面的代码已经定义了 pred_coord, real_coord, pred_s, sample_id
        min_len = min(len(pred_coord), len(real_coord))
        pred_coord_matched = pred_coord[:min_len]
        real_coord_matched = real_coord[:min_len]

        if trad_coord is not None:
            trad_coord_matched = trad_coord[:min_len]

        # 🛡️ 确保 plot_s 是一维数组 (N,)，防止与坐标矩阵运算时发生广播错误
        plot_s = pred_s[:min_len].flatten()

        # --- 1. 计算绝对位置误差 (Point-to-Point Error) ---
        # 欧氏距离: sqrt((x_real - x_pred)^2 + (y_real - y_pred)^2 + (z_real - z_pred)^2)
        distance = np.linalg.norm(real_coord_matched - pred_coord_matched, axis=1)

        # --- 2. 🌟 计算真实的物理形变位移 (对齐 Loss 函数) ---
        # 光纤在未变形时的初始状态是沿 Y 轴的直线，其各点理论坐标为 (0, s, 0)
        real_x = real_coord_matched[:, 0]
        real_y = real_coord_matched[:, 1]
        real_z = real_coord_matched[:, 2]

        # 实际变形量 = 变形后当前坐标 - 初始直线坐标 (0, s, 0)
        displacement = np.sqrt(real_x ** 2 + (real_y - plot_s) ** 2 + real_z ** 2)

        # --- 3. 计算相对误差 ---
        relative_error = distance / (displacement + 1.0)

        # 3. 创建 1x3 的子图画布
        fig = make_subplots(
            rows=1, cols=3,
            specs=[[{"type": "scene"}, {"type": "xy"}, {"type": "xy"}]],
            subplot_titles=(
                "3D Centerline Reconstruction",
                f"Direct Error along Arc Length",
                f"Relative Error along Arc Length"
            ),
            # 调整列宽：给 3D 图留 40% 的空间，两张 2D 图各占 30%
            column_widths=[0.4, 0.3, 0.3]
        )

        # --- 列 1: 3D 轨迹图 ---
        fig.add_trace(go.Scatter3d(x=real_coord_matched[:, 0], y=real_coord_matched[:, 1], z=real_coord_matched[:, 2],
                                   mode='lines', line=dict(width=5, color='royalblue'), name='Real Line'), row=1, col=1)
        fig.add_trace(go.Scatter3d(x=pred_coord_matched[:, 0], y=pred_coord_matched[:, 1], z=pred_coord_matched[:, 2],
                                   mode='lines', line=dict(width=5, color='red'), name='DP'), row=1, col=1)

        if trad_coord is not None:
            fig.add_trace(
                go.Scatter3d(x=trad_coord_matched[:, 0], y=trad_coord_matched[:, 1], z=trad_coord_matched[:, 2],
                             mode='lines', line=dict(width=5, color='orange'), name='Trad'), row=1, col=1)

        # --- 列 2: 绝对误差图 ---
        fig.add_trace(go.Scatter(x=plot_s, y=distance, mode='lines', marker=dict(size=4),
                                 line=dict(width=2, color='teal'), name='Absolute Error', showlegend=False,
                                 fill='tozeroy', fillcolor='rgba(0, 128, 128, 0.2)'), row=1, col=2)

        # --- 列 3: 相对误差图 ---
        # 使用了深橙色以区分绝对误差的蓝绿色
        fig.add_trace(go.Scatter(x=plot_s, y=relative_error, mode='lines', marker=dict(size=4),
                                 line=dict(width=2, color='darkorange'), name='Relative Error', showlegend=False,
                                 fill='tozeroy', fillcolor='rgba(255, 140, 0, 0.2)'), row=1, col=3)

        # --- 更新布局 ---
        fig.update_layout(
            title_text=f"Sample Assessment: <b>{sample_id}</b>",
            height=500,
            width=1300,  # 增加了总宽度，防止三张图挤在一起
            showlegend=True,
            font=dict(family="Times New Roman", size=14),
            legend=dict(orientation="h", yanchor="top", y=1.16, xanchor="left", x=0.01)  # 稍微调高了 y，防止挡住新加的子图标题
        )

        # 更新 3D 坐标轴
        fig.update_scenes(xaxis_title="X/mm", yaxis_title="Y/mm", zaxis_title="Z/mm", aspectmode='auto', row=1, col=1)

        # 更新 列 2 坐标轴
        fig.update_xaxes(title_text='Arc Length 𝑠 / mm', row=1, col=2)
        fig.update_yaxes(title_text="Absolute Error /mm", range=[0, max(30, 50)], row=1, col=2)

        # 更新 列 3 坐标轴
        fig.update_xaxes(title_text='Arc Length 𝑠 / mm', row=1, col=3)
        fig.update_yaxes(title_text="Relative Error", range=[0, 0.3], row=1, col=3)

        # 定义下载配置
        config = {
            'toImageButtonOptions': {
                'format': 'svg',  # 设置下载格式为 svg
                'filename': f'Result_{sample_id}',  # 默认文件名
                'height': 500,
                'width': 1300,  # 保持与 layout 一致的比例
                'scale': 1  # 对于矢量图(SVG)，scale 通常设为 1 即可，因为它本身就是坐标描述
            },
            'displaylogo': False,  # 可选：隐藏 Plotly 官方 logo，让工具栏更清爽
            'responsive': True  # 让图表随窗口大小自适应
        }

        # 显示图表
        fig.show(config=config)

        # fig.show()

    def _draw_sample_mat(self, sample_id, raw_data, pred_coord, pred_s, real_coord, trad_coord):
        """标准的 左3D 右误差 面板"""
        import numpy as np
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        # 假设前面的代码已经定义了 pred_coord, real_coord, pred_s, sample_id
        min_len = min(len(pred_coord), len(real_coord))
        pred_coord_matched = pred_coord[:min_len]
        real_coord_matched = real_coord[:min_len]

        if trad_coord is not None:
            trad_coord_matched = trad_coord[:min_len]

        # 🛡️ 确保 plot_s 是一维数组 (N,)，防止与坐标矩阵运算时发生广播错误
        plot_s = pred_s[:min_len].flatten()

        # --- 1. 计算绝对位置误差 (Point-to-Point Error) ---
        # 欧氏距离: sqrt((x_real - x_pred)^2 + (y_real - y_pred)^2 + (z_real - z_pred)^2)
        distance = np.linalg.norm(real_coord_matched - pred_coord_matched, axis=1)

        rmse = np.sqrt(np.mean(distance ** 2))
        max_err = distance.max()

        # --- 2. 🌟 计算真实的物理形变位移 (对齐 Loss 函数) ---
        # 光纤在未变形时的初始状态是沿 Y 轴的直线，其各点理论坐标为 (0, s, 0)
        real_x = real_coord_matched[:, 0]
        real_y = real_coord_matched[:, 1]
        real_z = real_coord_matched[:, 2]

        # 实际变形量 = 变形后当前坐标 - 初始直线坐标 (0, s, 0)
        # displacement = sqrt(X^2 + (Y-s)^2 + Z^2)
        displacement = np.sqrt(real_x ** 2 + (real_y - plot_s) ** 2 + real_z ** 2)

        # --- 3. 计算相对误差 ---
        # 这里的 +1.0 对应了您在 Loss 中设定的平滑底噪 epsilon=1
        relative_error = distance / (displacement + 1.0)

        mean_rel_err = np.mean(relative_error)
        max_rel_err = np.max(relative_error)

        # 3. 创建 1x3 的子图画布
        fig = make_subplots(
            rows=1, cols=3,
            specs=[[{"type": "scene"}, {"type": "xy"}, {"type": "xy"}]],
            subplot_titles=(
                "3D Centerline Reconstruction",
                f"Direct Error along Arc Length<br><span style='font-size:12px;color:gray'>RMSE: {rmse:.2f} mm | Max Err: {max_err:.2f} mm</span>",
                f"Relative Error along Arc Length<br><span style='font-size:12px;color:gray'>Mean: {mean_rel_err:.4f} | Max: {max_rel_err:.4f}</span>"
            ),
            # 调整列宽：给 3D 图留 40% 的空间，两张 2D 图各占 30%
            column_widths=[0.4, 0.3, 0.3]
        )

        # --- 列 1: 3D 轨迹图 ---
        fig.add_trace(go.Scatter3d(x=real_coord_matched[:, 0], y=real_coord_matched[:, 1], z=real_coord_matched[:, 2],
                                   mode='lines', line=dict(width=5, color='royalblue'), name='Real Line'), row=1, col=1)
        # fig.add_trace(go.Scatter3d(x=pred_coord_matched[:, 0], y=pred_coord_matched[:, 1], z=pred_coord_matched[:, 2],
        #                            mode='lines', line=dict(width=5, color='red'), name='DP'), row=1, col=1)

        if trad_coord is not None:
            fig.add_trace(
                go.Scatter3d(x=trad_coord_matched[:, 0], y=trad_coord_matched[:, 1], z=trad_coord_matched[:, 2],
                             mode='lines', line=dict(width=5, color='orange'), name='Trad'), row=1, col=1)

        # --- 列 2: 绝对误差图 ---
        fig.add_trace(go.Scatter(x=plot_s, y=distance, mode='lines', marker=dict(size=4),
                                 line=dict(width=2, color='teal'), name='Absolute Error',
                                 fill='tozeroy', fillcolor='rgba(0, 128, 128, 0.2)'), row=1, col=2)

        # --- 列 3: 相对误差图 ---
        fig.add_trace(go.Scatter(x=plot_s, y=relative_error, mode='lines', marker=dict(size=4),
                                 line=dict(width=2, color='darkorange'), name='Relative Error',
                                 fill='tozeroy', fillcolor='rgba(255, 140, 0, 0.2)'), row=1, col=3)

        # --- 更新布局 ---
        fig.update_layout(
            title_text=f"Sample Assessment: <b>{sample_id}</b>",
            height=500,
            width=1500,
            showlegend=True,
            # 【修改 1】：设置全局字体颜色为黑 (color='black')
            font=dict(family="Times New Roman", size=12, color='black'),
            legend=dict(orientation="h", yanchor="top", y=1.16, xanchor="left", x=0.01),
            # 顺便设置背景为纯白，防止去除网格后留有默认灰底
            plot_bgcolor='white',
            paper_bgcolor='white'
        )

        # --- 统一的刻度与轴线样式配置 ---
        # ticks='outside'：显示朝外的小刻度线
        # tickcolor, tickwidth, ticklen：控制刻度线的颜色、粗细和长度
        # showline=True, linecolor='black'：显示纯黑色的坐标轴骨架线
        axis_style_2d = dict(
            showgrid=False, zeroline=False,
            showline=True, linecolor='black', linewidth=1.5,
            ticks='inside', tickcolor='black', tickwidth=1.5, ticklen=5
        )

        axis_style_3d = dict(
            showgrid=False, showbackground=False, zeroline=False,
            showline=True, linecolor='black', linewidth=2,
            ticks='inside', tickcolor='black', tickwidth=2, ticklen=5
        )

        # --- 更新 3D 坐标轴 ---
        fig.update_scenes(
            xaxis_title="X/mm",
            yaxis_title="Y/mm",
            zaxis_title="Z/mm",
            aspectmode='auto',
            xaxis=axis_style_3d,
            yaxis=axis_style_3d,
            zaxis=axis_style_3d,
            row=1, col=1
        )

        # --- 更新 列 2 (绝对误差图) 坐标轴 ---
        fig.update_xaxes(title_text="Arc Length (s)", **axis_style_2d, row=1, col=2)
        fig.update_yaxes(title_text="Absolute Error (mm)", range=[0, max(30, max_err * 1.1)], **axis_style_2d, row=1,
                         col=2)

        # --- 更新 列 3 (相对误差图) 坐标轴 ---
        fig.update_xaxes(title_text="Arc Length (s)", **axis_style_2d, row=1, col=3)
        fig.update_yaxes(title_text="Relative Error", range=[0, 0.7], **axis_style_2d, row=1, col=3)
        # 保持你原来的保存与显示配置...

        # 定义下载配置
        config = {
            'toImageButtonOptions': {
                'format': 'svg',  # 设置下载格式为 svg
                'filename': f'Result_{sample_id}',  # 默认文件名
                'height': 500,
                'width': 1500,  # 保持与 layout 一致的比例
                'scale': 1  # 对于矢量图(SVG)，scale 通常设为 1 即可，因为它本身就是坐标描述
            },
            'displaylogo': False,  # 可选：隐藏 Plotly 官方 logo，让工具栏更清爽
            'responsive': True  # 让图表随窗口大小自适应
        }

        # 显示图表
        fig.show(config=config)

        fig.show()

    def _draw_detailed_diagnostics(self, sample_id, raw_data, pred_coord, pred_s, real_coord):
        """硬核排错版：左1 右3 面板"""
        min_len = min(len(pred_coord), len(real_coord))
        pred_coord_matched = pred_coord[:min_len]
        real_coord_matched = real_coord[:min_len]
        strain_matched = raw_data["strain"][:min_len]
        plot_s = pred_s[:min_len]

        distance = np.linalg.norm(real_coord_matched - pred_coord_matched, axis=1)
        rmse = np.sqrt(np.mean(distance ** 2))
        max_err = distance.max()

        dx, dy, dz = np.gradient(real_coord_matched[:, 0]), np.gradient(real_coord_matched[:, 1]), np.gradient(
            real_coord_matched[:, 2])
        r_prime = np.column_stack((dx, dy, dz))
        ddx, ddy, ddz = np.gradient(dx), np.gradient(dy), np.gradient(dz)
        r_double_prime = np.column_stack((ddx, ddy, ddz))

        cross_product = np.cross(r_prime, r_double_prime)
        curvature = np.linalg.norm(cross_product, axis=1) / (np.linalg.norm(r_prime, axis=1) ** 3 + 1e-8)

        strain_sum = np.sum(strain_matched, axis=1)
        strain_sum[-1] = 0

        fig = make_subplots(
            rows=3, cols=2,
            specs=[[{"type": "scene", "rowspan": 3}, {"type": "xy"}], [None, {"type": "xy"}], [None, {"type": "xy"}]],
            subplot_titles=("3D Centerline", f"1. Error (RMSE: {rmse:.2f}mm)", "2. Curvature", "3. Sum of Strains"),
            column_widths=[0.45, 0.55], vertical_spacing=0.08, horizontal_spacing=0.1
        )

        fig.add_trace(go.Scatter3d(x=real_coord_matched[:, 0], y=real_coord_matched[:, 1], z=real_coord_matched[:, 2],
                                   mode='lines', line=dict(width=5, color='royalblue'), name='Real'), row=1, col=1)
        fig.add_trace(go.Scatter3d(x=pred_coord_matched[:, 0], y=pred_coord_matched[:, 1], z=pred_coord_matched[:, 2],
                                   mode='lines', line=dict(width=5, color='red'), name='Pred'), row=1, col=1)

        fig.add_trace(
            go.Scatter(x=plot_s, y=distance, mode='lines', line=dict(color='darkorange'), name='Error', fill='tozeroy'),
            row=1, col=2)
        fig.add_trace(go.Scatter(x=plot_s, y=curvature, mode='lines', line=dict(color='purple'), name='Curvature',
                                 fill='tozeroy'), row=2, col=2)
        fig.add_trace(go.Scatter(x=plot_s, y=strain_sum, mode='lines', line=dict(color='teal'), name='Strain Sum',
                                 fill='tozeroy'), row=3, col=2)

        fig.update_layout(title_text=f"Detailed Diagnostics: <b>{sample_id}</b>", height=900, width=1500,
                          showlegend=True, margin=dict(l=20, r=20, t=80, b=20), hovermode="x unified")

        fig.update_scenes(aspectmode='auto', row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=1, col=2)
        fig.update_xaxes(showticklabels=False, row=2, col=2)
        fig.update_xaxes(title_text="Arc Length (s)", row=3, col=2)
        fig.update_yaxes(range=[0, max(15, max_err * 1.1)], row=1, col=2)
        fig.show()
