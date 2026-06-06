import torch
import torch.nn as nn
import math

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

class Transformer_GlobalToken_Cumsum(nn.Module):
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
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.LayerNorm(64),

            # 输出层依然是 3 维，但物理意义变成了相邻点的微小位移 (Δx, Δy, Δz)
            nn.Linear(64, 3)
        )

    def forward(self, strain, s, r):
        B, N, _ = strain.shape

        # 1. 特征编码与融合
        strain_feat = self.strain_proj(strain)
        pos_feat = self.pos_encoder(s)
        x = strain_feat + pos_feat

        # 2. 全局 Token
        # 添加了起点
        center = r.view(B, 3, 3).mean(dim=1)
        r = torch.cat([r, center], dim=-1)

        r_token = self.r_proj(r).unsqueeze(1)
        x = torch.cat([r_token, x], dim=1)

        # 3. Transformer 交互
        x = self.transformer(x)

        # 4. 拆分与重组特征
        global_feature = x[:, 0:1, :]
        local_features = x[:, 1:, :]
        global_expanded = global_feature.expand(-1, N, -1)
        fused_features = torch.cat([local_features, global_expanded], dim=-1)

        # 5. 预测局部相对位移 (Deltas)
        # deltas 的形状是 (B, N, 3)
        deltas = self.mlp(fused_features)

        coord_pred = torch.cumsum(deltas, dim=1)

        return coord_pred