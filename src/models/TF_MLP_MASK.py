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

            nn.Linear(64, 3)
        )

    # 🌟 核心修改 1：forward 增加 padding_mask 参数
    def forward(self, strain, s, r, padding_mask=None):
        B, N, _ = strain.shape

        # 1. 特征编码与融合
        strain_feat = self.strain_proj(strain)
        pos_feat = self.pos_encoder(s)
        x = strain_feat + pos_feat

        # 2. 全局 Token
        r_token = self.r_proj(r).unsqueeze(1)
        x = torch.cat([r_token, x], dim=1)

        # 🌟 核心修改 2：处理 Transformer 掩码
        if padding_mask is not None:
            # padding_mask 形状为 (B, N)，True 代表补零的废数据
            # 由于我们在 x 的最前面(第0位)塞入了 r_token，它永远是真实的，不需要屏蔽
            # 所以我们生成一个形状为 (B, 1) 的全 False 张量放在前面
            global_mask = torch.zeros((B, 1), dtype=torch.bool, device=padding_mask.device)
            # 拼接后形状变为 (B, N+1)，与 x 的时间步对齐
            full_mask = torch.cat([global_mask, padding_mask], dim=1)
        else:
            full_mask = None

        # 🌟 核心修改 3：将 full_mask 传给 Transformer
        # PyTorch 的 src_key_padding_mask 参数中：True = 忽略，False = 参与计算
        x = self.transformer(x, src_key_padding_mask=full_mask)

        # 4. 拆分与重组特征
        global_feature = x[:, 0:1, :]
        local_features = x[:, 1:, :]
        global_expanded = global_feature.expand(-1, N, -1)
        fused_features = torch.cat([local_features, global_expanded], dim=-1)

        # 5. 预测局部相对位移 (Deltas)
        deltas = self.mlp(fused_features)

        # 6. 累积求和得到预测坐标
        coord_pred = torch.cumsum(deltas, dim=1)

        return coord_pred