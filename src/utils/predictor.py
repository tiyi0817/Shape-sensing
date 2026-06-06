import os
import json
import numpy as np
import torch
import pandas as pd


class FiberPredictor:
    def __init__(
            self,
            model,
            model_path,
            norm_params_path,
            device=None,
            r_scale=6.0,
            s_scale=0.1
    ):
        self.start_idx = None
        self.real_epsilon = 1
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.r_scale = r_scale
        self.s_scale = s_scale

        # === 1. 加载归一化参数 ===
        if not os.path.exists(norm_params_path):
            raise FileNotFoundError(f"找不到归一化参数文件: {norm_params_path}")

        with open(norm_params_path, 'r') as f:
            params = json.load(f)
            self.strain_mean = np.array(params["strain_mean"], dtype=np.float32)
            self.strain_std = np.array(params["strain_std"], dtype=np.float32)
            print(f"✅ 已加载归一化参数 -> Mean shape: {self.strain_mean.shape}, Std shape: {self.strain_std.shape}")

        # === 2. 加载模型权重 ===
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        else:
            state_dict = checkpoint

        self.model = model.to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"✅ 模型权重已加载至 {self.device}")

    def load_one(self, sample_path, sample_points=202):  # 注意这里默认点数跟你之前设定的202对齐
        # === 从 CSV 文件夹加载未归一化的原始数据 ===
        strain_df = pd.read_csv(os.path.join(sample_path, "strain.csv"))
        s = strain_df["s"].values.astype(np.float32)
        strain = strain_df[["ε1", "ε2", "ε3"]].values.astype(np.float32)

        with open(os.path.join(sample_path, "meta.json"), "r") as f:
            meta = json.load(f)
        if "core_positions" in meta:
            r = np.array(meta["core_positions"]).flatten().astype(np.float32)
        else:
            r = np.array(meta["r"]).astype(np.float32)

        N = len(s)
        idx_sample = np.linspace(0, N - 1, sample_points).astype(int)

        return {
            "strain": strain[idx_sample],
            "s": s[idx_sample][:, None],
            "r": r
        }

    @torch.no_grad()
    def predict_one(self, sample_dict, strain_already_norm=False):
        """
        核心推理函数
        strain_already_norm: 如果是 npy 数据，设为 True，跳过应变归一化；如果是 csv，设为 False
        """
        strain = np.array(sample_dict["strain"], dtype=np.float32)
        s = np.array(sample_dict["s"], dtype=np.float32)
        r = np.array(sample_dict["r"], dtype=np.float32)

        # --- 数学变换管线 ---

        # 1. Strain 归一化 (根据开关决定)
        if not strain_already_norm:
            strain_tensor = (strain - self.strain_mean) / self.strain_std
        else:
            strain_tensor = strain  # NPY 中已经是 Z-Score 状态了，直接用

        # 2. S 和 R 始终需要特征缩放！
        s_scaled = s * self.s_scale
        r_scaled = r / self.r_scale

        # --- 转为 Tensor 并增加 Batch 维度 (B=1) ---
        strain_tensor = torch.from_numpy(strain_tensor).unsqueeze(0).to(self.device)
        s_tensor = torch.from_numpy(s_scaled).unsqueeze(0).to(self.device)
        r_tensor = torch.from_numpy(r_scaled).unsqueeze(0).to(self.device)

        # --- 模型前向推理 ---
        pred = self.model(strain_tensor, s_tensor, r_tensor)

        return pred.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, dataloader, start, loss_fn, strain_already_norm=True):
        """
        批量推理并计算整个验证集/测试集的损失 (纯净版：由 DataLoader 保证物理尺度)

        参数:
            dataloader: PyTorch DataLoader 实例
            start: 切除前端约束点的数量
            loss_fn: 相对位移误差损失函数
            strain_already_norm: strain 是否已经归一化
        """
        import time
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_s = []
        t1 = time.time()
        # 提前将 mean 和 std 转为张量并放到设备上
        if not strain_already_norm:
            mean_tensor = torch.from_numpy(self.strain_mean).to(self.device)
            std_tensor = torch.from_numpy(self.strain_std).to(self.device)

        for batch in dataloader:
            # --- 1. 获取 Batch 数据 (DataLoader 已保证这是最终物理尺度) ---
            strain = batch["strain"].float().to(self.device)
            s = batch["s"].float().to(self.device)
            r = batch["r"].float().to(self.device)
            coord = batch["coord"].float().to(self.device)

            # --- 2. 应变归一化 ---
            if not strain_already_norm:
                strain = (strain - mean_tensor) / std_tensor

            # --- 3. 模型前向推理 (直接吃原生数据) ---
            pred = self.model(strain, s, r)

            # --- 4. 计算真实物理意义下的相对 Loss ---
            # 直接使用原生 s, pred, coord。epsilon 将自动使用 loss_fn 定义时的默认值 (1.0)
            loss = loss_fn(
                s[:, start:],
                pred[:, start:],
                coord[:, start:]
            )
            total_loss += loss.item()

            # --- 5. 保存结果 (转回 numpy) ---
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(coord.cpu().numpy())
            all_s.extend(s.cpu().numpy())

        # 计算平均损失
        avg_loss = total_loss / len(dataloader)
        print(f"📊 该数据集平均 Loss: {avg_loss:.4f}")
        t2 = time.time()
        result = self._compute_metrics(all_preds, all_targets, all_s, loss_fn)
        print(result)
        print(f'time:{t2 - t1}')
        return avg_loss, all_preds, all_targets, all_s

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
            s_eval = all_s[i][self.start_idx:min_len].flatten() * 10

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
                s_tensor = torch.tensor(all_s[i][:min_len].flatten(), dtype=torch.float32).unsqueeze(0) * 10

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
