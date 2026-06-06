import torch
import torch.nn as nn
import math


class ArcLengthPositionalEncoding(nn.Module):
    """
    基于物理弧长 s 的连续位置编码
    """

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        # 预先计算除数项: 1 / (10000 ^ (2i / d_model))
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, s):
        """
        参数:
            s: 光纤采样点的弧长, 形状为 (B, N, 1)
        返回:
            pe: 位置编码, 形状为 (B, N, d_model)
        """
        # 生成与输入相同设备的空张量
        pe = torch.zeros(s.size(0), s.size(1), self.d_model, device=s.device)

        # 将 s 与 div_term 相乘获得按比例缩放的相位
        s_scaled = s * self.div_term  # (B, N, d_model/2)

        # 偶数维度赋 sin，奇数维度赋 cos
        pe[..., 0::2] = torch.sin(s_scaled)
        pe[..., 1::2] = torch.cos(s_scaled)

        return pe


class Transformer_GlobalToken_Optimized(nn.Module):
    def __init__(
            self,
            strain_dim=3,
            d_model=128,
            nhead=4,
            num_layers=3,
            r_dim=9
    ):
        super().__init__()

        # === 1. 特征投影 ===
        # 将应变映射到隐空间
        self.strain_proj = nn.Linear(strain_dim, d_model)

        # 将连续弧长转化为位置编码
        self.pos_encoder = ArcLengthPositionalEncoding(d_model)

        # r → global token
        self.r_proj = nn.Linear(r_dim, d_model)

        # === 2. 现代 Transformer Encoder ===
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,  # 标准化放大4倍: 512
            dropout=0.1,
            activation="gelu",  # 更平滑的激活函数
            batch_first=True,
            norm_first=True  # Pre-Norm: 提升深层训练稳定性
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # === 3. 轻量化输出层 MLP ===
        # 注意：输入维度是 d_model * 2，因为拼接了全局 token
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.LayerNorm(64),

            nn.Linear(64, 3)  # 最终输出坐标 (x,y,z)
        )

    def forward(self, strain, s, r):
        """
        strain: (B, N, 3) 三芯应变
        s:      (B, N, 1) 物理弧长
        r:      (B, 9)    全局参考变量/边界条件
        """
        B, N, _ = strain.shape

        # --- 第一步：构建局部 Token (应变特征 + 物理位置编码) ---
        strain_feat = self.strain_proj(strain)  # (B, N, d_model)
        pos_feat = self.pos_encoder(s)  # (B, N, d_model)
        x = strain_feat + pos_feat  # (B, N, d_model) 融合

        # --- 第二步：构建全局 Token ---
        r_token = self.r_proj(r).unsqueeze(1)  # (B, 1, d_model)

        # --- 第三步：序列拼接与 Transformer 交互 ---
        x = torch.cat([r_token, x], dim=1)  # (B, N+1, d_model)
        x = self.transformer(x)  # (B, N+1, d_model)

        # --- 第四步：分离与融合特征 ---
        global_feature = x[:, 0:1, :]  # 经过全局交互后的宏观特征 (B, 1, d_model)
        local_features = x[:, 1:, :]  # 各点的局部特征 (B, N, d_model)

        # 将宏观特征广播到每个点上，进行拼接
        global_expanded = global_feature.expand(-1, N, -1)
        fused_features = torch.cat([local_features, global_expanded], dim=-1)  # (B, N, d_model*2)

        # --- 第五步：坐标预测 ---
        coord_pred = self.mlp(fused_features)  # (B, N, 3)

        return coord_pred