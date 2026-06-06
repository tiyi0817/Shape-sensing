import torch
import torch.nn as nn
import math

# ---------------- 新增：局部残差特征提取模块 ----------------
class ResidualFeatureBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 在特征维度内部进行深层非线性提取
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # 经典的残差连接： x + f(x)
        # 加 LayerNorm 帮助深层网络稳定梯度
        return self.norm(x + self.mlp(x))
# --------------------------------------------------------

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

        # --- 修改这里：将单层 Linear 升级为带残差的特征提取流水线 ---
        self.strain_proj = nn.Sequential(
            nn.Linear(strain_dim, d_model),      # 第一步：升维对齐
            nn.GELU(),
            ResidualFeatureBlock(d_model),       # 第二步：残差特征提取 (可以根据需要堆叠2层)
            # ResidualFeatureBlock(d_model)      # 如果数据复杂，取消这行注释多加一层
        )
        # -------------------------------------------------------------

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

    def forward(self, strain, s, r):
        B, N, _ = strain.shape

        # 1. 特征编码与融合
        # 现在的 strain_feat 已经经过了残差块的深度提炼，包含了更丰富的局部信息
        strain_feat = self.strain_proj(strain)
        pos_feat = self.pos_encoder(s)
        x = strain_feat + pos_feat

        # 2. 全局 Token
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
        deltas = self.mlp(fused_features)

        # 6. 【核心物理外挂】：Cumsum 积分 (保持绝对纯净，这里千万不要加残差)
        coord_pred = torch.cumsum(deltas, dim=1)

        return coord_pred