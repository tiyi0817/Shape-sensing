import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class ArcLengthPositionalEncoding(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, s):
        pe = torch.zeros(s.size(0), s.size(1), self.d_model, device=s.device)
        s_scaled = s * self.div_term
        pe[..., 0::2] = torch.sin(s_scaled)
        pe[..., 1::2] = torch.cos(s_scaled)
        return pe


class Transformer_GlobalToken_Cumsum_Enhanced(nn.Module):
    def __init__(
            self,
            strain_dim=3,
            d_model=128,
            nhead=4,
            num_layers=3,
            r_dim=9
    ):
        super().__init__()

        self.strain_proj = nn.Linear(strain_dim, d_model)
        self.pos_encoder = ArcLengthPositionalEncoding(d_model)
        self.r_proj = nn.Linear(r_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.LayerNorm(128),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.LayerNorm(64),

            nn.Linear(64, 3)
        )

        self._initialize_final_layer()

    def _initialize_final_layer(self):
        """将输出层权重初始化为极小值，保护模型平稳起步"""
        nn.init.uniform_(self.mlp[6].weight, -1e-4, 1e-4)
        nn.init.zeros_(self.mlp[6].bias)

    def forward(self, strain, s, r):
        B, N, _ = strain.shape

        strain_feat = self.strain_proj(strain)
        pos_feat = self.pos_encoder(s)
        x = strain_feat + pos_feat

        r_token = self.r_proj(r).unsqueeze(1)
        x = torch.cat([r_token, x], dim=1)

        x = self.transformer(x)

        global_feature = x[:, 0:1, :]
        local_features = x[:, 1:, :]
        global_expanded = global_feature.expand(-1, N, -1)
        fused_features = torch.cat([local_features, global_expanded], dim=-1)

        # 5. 预测局部“切线方向” (Raw Direction)
        # 此时 mlp 输出的不再是物理位移，而是一个指向下一个点的任意长度向量
        raw_direction = self.mlp(fused_features)  # (B, N, 3)

        # 将预测出的向量归一化，变成纯粹的“单位切向量 (Unit Tangent Vector)”
        unit_tangent = F.normalize(raw_direction, p=2, dim=-1, eps=1e-8)

        # 7. 计算真实的物理步长 ds
        s_physical = s * 10.0

        # 无论 s 原本是什么形状，在这里强行展平为 (B, N) 以便统一处理
        s_flat = s_physical.view(B, N)
        # 求差分 ds: (B, N-1)
        ds = torch.diff(s_flat, dim=1)
        # 补齐第一个点的步长: (B, 1)
        ds_first = ds[:, 0:1]
        # 拼接并重塑为严格的 (B, N, 1)，准备与方向向量相乘
        ds = torch.cat([ds_first, ds], dim=1).view(B, N, 1)

        # 8. 组装真正的相对位移 (Δ = 方向 × 长度)
        deltas = unit_tangent * ds

        # 9. 沿弧长序列方向进行累积求和 (积分)
        coord_pred = torch.cumsum(deltas, dim=1)

        # 10. 起点对齐到原点
        # coord_pred -= coord_pred[:, 0:1, :]

        return coord_pred