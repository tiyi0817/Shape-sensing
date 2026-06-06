import numpy as np
import json
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from .RK45 import solute


class TraditionalPredictor:
    def __init__(self, core_radius=0.035, stats_path=None):
        """
        初始化传统微分几何预测器
        :param core_radius: 默认纤芯半径（mm）
        :param stats_path: Z-Score 统计信息 (JSON文件路径)，用于将数据还原为真实物理应变
        """
        self.core_radius = core_radius
        self.start_idx = 0
        self.strain_mean = None
        self.strain_std = None
        self.real_epsilon = 1
        # 解析归一化参数
        if stats_path is not None:
            with open(stats_path, 'r', encoding='utf-8') as f:
                stats = json.load(f)
                self.strain_mean = np.array(stats["strain_mean"])
                self.strain_std = np.array(stats["strain_std"])
            print("✅ 成功加载 Z-Score 统计参数，将在物理反解前自动执行逆归一化。")

    def strain_to_curvature(self, strain, r_initial):
        """
        核心物理转换：应变 -> 正交曲率 (基于您的多芯合成代码)
        """
        N = strain.shape[0]
        k_x_sum = np.zeros(N)
        k_z_sum = np.zeros(N)

        # 1. 解析初始空间坐标，计算相对位置 (等价于您代码中的 f_start_point)
        if r_initial is not None and len(r_initial) >= 9:
            # 提取前 9 个值并 reshape 为 3根芯 x 3个坐标(X,Y,Z)
            core_coords = r_initial[:9].reshape(3, 3)
            # 计算几何中心点
            center = core_coords.mean(axis=0)
            # 得到每一根芯相对于光纤中心的局部坐标 (X_0, Y_0, Z_0)
            rel_coords = core_coords - center
        else:
            # 容错处理：如果没有传入起点坐标，使用理想的 120 度分布
            r = self.core_radius
            rel_coords = np.array([
                [r, 0, 0],
                [-r / 2.0, 0, r * np.sqrt(3) / 2.0],
                [-r / 2.0, 0, -r * np.sqrt(3) / 2.0]
            ])

        # 2. 遍历前 3 根纤芯进行曲率分解 (严格复刻您的逻辑)
        # 假设 strain 的前 3 列对应 f1, f2, f3
        for i in range(3):
            f_strain = strain[:, i] - strain[:, 3]

            x0 = rel_coords[i, 0]  # X 方向投影长度
            z0 = rel_coords[i, 2]  # Z 方向投影长度

            # 动态计算真实半径 r = sqrt(X^2 + Z^2)
            r_i = np.sqrt(x0 ** 2 + z0 ** 2)

            if r_i < 1e-6:
                continue  # 防止奇异值

            # 将曲率分解至 X 方向和 Z 方向
            # 公式: (f_strain / r) * (x0 / r)
            f_kappa_x = (f_strain / r_i) * (x0 / r_i)
            f_kappa_z = (f_strain / r_i) * (z0 / r_i)

            # 累加
            k_x_sum += f_kappa_x
            k_z_sum += f_kappa_z

        # 3. 三芯曲率合成 (* 2/3)
        kappa_x = k_x_sum * (2.0 / 3.0)
        kappa_z = k_z_sum * (2.0 / 3.0)

        return kappa_x, kappa_z

    def _bishop_kinematics(self, s, y, k1_interp, k2_interp):
        """
        平行移动标架 (Bishop Frame) 的运动学常微分方程组
        """
        t = y[3:6]
        u1 = y[6:9]
        u2 = y[9:12]

        k1 = k1_interp(s)
        k2 = k2_interp(s)

        dr = t
        dt = k1 * u1 + k2 * u2
        du1 = -k1 * t
        du2 = -k2 * t

        return np.concatenate([dr, dt, du1, du2])

    def predict_single(self, strain, s, r):
        """单样本预测"""
        if self.strain_mean is not None and self.strain_std is not None:
            # 动态适配通道数，防止 strain 只有 3 列而 std 有 4 列报错
            c = strain.shape[-1]
            strain = strain * self.strain_std[:c] + self.strain_mean[:c]
        k1, k2 = self.strain_to_curvature(strain, r)
        pred_coord = solute(k1, k2, s)
        return pred_coord

    def predict_batch(self, dataloader, loss_fn, *args, **kwargs):
        """
        批量预测接口
        """
        import time
        all_pred_coords = []
        all_real_coords = []
        all_s = []
        t1 = time.time()
        print("🚀 开始执行传统解析算法 (RK45 + 三芯反解) 评估...")

        test_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            strains = batch["strain"].cpu().numpy()
            ss = batch["s"].cpu().numpy()
            coords = batch["coord"].cpu().numpy()

            rs = batch["r"].cpu().numpy()

            for i in range(len(strains)):
                # 这里传给单样本的必须是一维化处理后的数组
                strain = strains[i]

                # 将 Z-Score 还原为真实的物理应变值
                if self.strain_mean is not None and self.strain_std is not None:
                    # 动态适配通道数，防止 strain 只有 3 列而 std 有 4 列报错
                    c = strain.shape[-1]
                    strain = strain * self.strain_std[:c] + self.strain_mean[:c]

                s = ss[i].flatten() * 10
                coord = coords[i]
                r = rs[i] * 6

                k1, k2 = self.strain_to_curvature(strain, r)
                pred_coord = solute(k1, k2, s)
                print('完成一次计算')
                all_pred_coords.append(pred_coord)
                all_real_coords.append(coord)
                all_s.append(s)
            print("完成一个batch计算")
        print(f'test_loss: {test_loss / len(dataloader):.2f}')
        t2 = time.time()
        print("✅ 传统算法重构完成！")
        result = self._compute_metrics(all_pred_coords, all_real_coords, all_s, loss_fn)
        print(result)
        print(f'time:{t2 - t1}')
        return result

    def _compute_metrics(self, all_pred, all_real, all_s, loss_fn=None):
        """
        【核心封装】：计算包含绝对、相对、末端的 6 大核心误差指标
        """
        import torch
        import numpy as np

        total_loss = 0.0
        num_samples = len(all_pred)

        # 使用列表收集所有样本的误差，以便计算全局最优/最差
        all_max_abs_errors = []
        all_mean_abs_errors = []
        all_max_rel_errors = []
        all_mean_rel_errors = []
        all_end_errors = []

        for i in range(num_samples):
            # 取出单样本并对齐长度
            min_len = min(len(all_pred[i]), len(all_real[i]))

            # 切除前端死区
            p_eval = all_pred[i][self.start_idx:min_len]
            r_eval = all_real[i][self.start_idx:min_len]
            s_eval = all_s[i][self.start_idx:min_len].flatten()

            # --- 1. 计算绝对误差 ---
            distance = np.linalg.norm(r_eval - p_eval, axis=1)
            # 改动：每个样本记录该样本内的最大绝对误差
            all_max_abs_errors.append(np.max(distance))
            all_mean_abs_errors.append(np.mean(distance))

            # --- 2. 计算末端误差 ---
            all_end_errors.append(distance[-1])

            # --- 3. 计算相对误差 ---
            displacement = np.sqrt(r_eval[:, 0] ** 2 + (r_eval[:, 1] - s_eval) ** 2 + r_eval[:, 2] ** 2)
            rel_err = distance / (displacement + self.real_epsilon)
            # 改动：每个样本记录该样本内的最大相对误差
            all_max_rel_errors.append(np.max(rel_err))
            all_mean_rel_errors.append(np.mean(rel_err))

            # --- 4. 计算 PyTorch Loss (可选，为了与训练对齐) ---
            if loss_fn is not None:
                p_tensor = torch.tensor(all_pred[i][:min_len], dtype=torch.float32).unsqueeze(0)
                r_tensor = torch.tensor(all_real[i][:min_len], dtype=torch.float32).unsqueeze(0)
                s_tensor = torch.tensor(all_s[i][:min_len].flatten(), dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    loss = loss_fn(
                        s_tensor[:, self.start_idx:],
                        p_tensor[:, self.start_idx:],
                        r_tensor[:, self.start_idx:],
                    )
                total_loss += loss.item()

        return {
            "loss": total_loss / num_samples if loss_fn else 0.0,

            # 1. 绝对误差 (取所有样本最大绝对误差的平均值)
            "mean_abs_err": np.mean(all_mean_abs_errors),
            "max_abs_err": np.mean(all_max_abs_errors),

            # 2. 相对误差 (取所有样本最大相对误差的平均值)
            "mean_rel_err": np.mean(all_mean_rel_errors),
            "max_rel_err": np.mean(all_max_rel_errors),

            # 3. 末端误差 (保持不变)
            "mean_end_err": np.mean(all_end_errors),
            "max_end_err": np.max(all_end_errors)  # 通常末端最大误差还是取全局最大值更有物理意义
        }

    def debug_single_sample(self, dataloader, loss_fn):
        """
        🐛 调试专用：仅抽取 DataLoader 中的第一个样本进行预测和评估，
        并打印所有关键步骤的中间变量状态。
        """
        print("=" * 60)
        print("🐛 启动传统算法 (RK45) 单样本调试模式")
        print("=" * 60)

        # 1. 获取第一个 Batch
        batch = next(iter(dataloader))

        # 2. 仅提取第 0 个样本
        strain = batch["strain"][0].cpu().numpy()
        s = batch["s"][0].cpu().numpy().flatten() * 10
        coord = batch["coord"][0].cpu().numpy()
        r = batch["r"][0].cpu().numpy() * 6 if "r" in batch else None

        print(f"📌 提取样本成功！节点数 N = {len(s)}")
        print(f"📊 [1] 逆归一化前 (Z-Score) 应变范围: Min={strain.min():.4f}, Max={strain.max():.4f}")

        # 3. 逆归一化 (Denormalization)
        if self.strain_mean is not None and self.strain_std is not None:
            c = strain.shape[-1]
            strain = strain * self.strain_std[:c] + self.strain_mean[:c]
            print(f"📊 [2] 逆归一化后 (物理真实) 应变范围: Min={strain.min():.6e}, Max={strain.max():.6e}")
        else:
            print("⚠️ 未配置逆归一化参数，使用原始输入。")

        # 4. 测试曲率反解逻辑
        try:
            k1, k2 = self.strain_to_curvature(strain, r)
            print(
                f"📐 [3] 曲率计算成功！\n   - k_x (弯曲) 范围: [{k1.min():.6e}, {k1.max():.6e}]\n   - k_z (弯曲) 范围: [{k2.min():.6e}, {k2.max():.6e}]")
        except Exception as e:
            print(f"❌ 曲率反解失败，报错信息: {e}")
            return None, None, None

        # return k1,k2,s
        # 5. 执行单样本预测
        print("🚀 [4] 开始执行 RK45 空间数值积分...")
        import time
        start_time = time.time()

        try:
            pred_coord = solute(k1, k2, s)
            inf_time = time.time() - start_time
            print(f"✅ 积分成功！耗时: {inf_time:.3f} 秒")
            print(f"   - 预测起点坐标: {pred_coord[0]}")
            print(f"   - 预测终点坐标: {pred_coord[-1]}")
        except Exception as e:
            print(f"❌ RK45 积分过程崩溃，报错信息: {e}")
            return None, None, None

        # 6. 计算单样本误差
        print("📏 [5] 计算该样本的误差指标...")
        try:
            # 注意：这里的 _compute_metrics 需要传入列表 [pred_coord]
            result = self._compute_metrics([pred_coord], [coord], [s], loss_fn)
            print("-" * 40)
            print(f"🏆 单样本调试评估结果:")
            print(f"   - 相对 Loss: {result['loss']:.4f}")
            print(f"   - RMSE: {result['rmse']:.4f} mm")
            print(f"   - 最大绝对误差: {result['max_err']:.4f} mm")
            print("-" * 40)
        except Exception as e:
            print(f"❌ 误差计算失败，请检查 _compute_metrics 或 Loss 函数，报错信息: {e}")

        # 7. 返回结果，方便在 Jupyter 中直接画图可视化
        return pred_coord, coord, s
