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
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, s):
        pe = torch.zeros(s.size(0), s.size(1), self.d_model, device=s.device)
        s_scaled = s * self.div_term
        pe[..., 0::2] = torch.sin(s_scaled)
        pe[..., 1::2] = torch.cos(s_scaled)
        return pe


class Transformer_Ablation(nn.Module):
    """
    统一消融实验模型
    包含三个独立开关: use_arc_pe, use_broadcast, use_incremental
    (Global Token 默认始终开启作为强基线)
    """
    def __init__(
        self,
        input_dim=3,
        d_model=128,
        nhead=4,
        num_layers=3,
        r_dim=9,
        max_len=512,
        use_arc_pe=False,        # 改进1: 物理弧长编码
        use_broadcast=False,     # 改进2: 全局特征广播
        use_incremental=False    # 改进3: 增量式连续输出 (Cumsum)
    ):
        super().__init__()
        self.use_arc_pe = use_arc_pe
        self.use_broadcast = use_broadcast
        self.use_incremental = use_incremental

        # === 1. 特征投影与位置编码 ===
        if self.use_arc_pe:
            # 使用真实弧长编码，应变独立映射
            self.strain_proj = nn.Linear(input_dim, d_model)
            self.pos_encoder = ArcLengthPositionalEncoding(d_model)
        else:
            # 基础方式：应变与弧长拼接后映射，使用离散位置编码
            self.input_proj = nn.Linear(input_dim + 1, d_model)
            self.pos_embedding = nn.Parameter(torch.randn(1, max_len + 1, d_model))

        # === 2. Global Token 投影 (强基线必备) ===
        self.r_proj = nn.Linear(r_dim, d_model)

        # === 3. Transformer Encoder (统一使用最优的现代结构保证公平性) ===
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

        # === 4. 输出层 MLP ===
        # 根据是否开启特征广播，动态决定输入维度
        mlp_in_dim = d_model * 2 if self.use_broadcast else d_model
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, 128),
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

        # --- 第一步：构建局部特征 ---
        if self.use_arc_pe:
            strain_feat = self.strain_proj(strain)
            pos_feat = self.pos_encoder(s)
            x = strain_feat + pos_feat
        else:
            x = torch.cat([strain, s], dim=-1)
            x = self.input_proj(x)

        # --- 第二步：注入全局 Token ---
        r_token = self.r_proj(r).unsqueeze(1)
        x = torch.cat([r_token, x], dim=1)  # (B, N+1, d_model)

        # --- 第三步：添加离散位置编码 (仅在不使用弧长编码时) ---
        if not self.use_arc_pe:
            x = x + self.pos_embedding[:, :N+1, :]

        # --- 第四步：Transformer 交互 ---
        x = self.transformer(x)

        # --- 第五步：特征分离与广播 ---
        global_feature = x[:, 0:1, :]
        local_features = x[:, 1:, :]

        if self.use_broadcast:
            # 开启广播：全局特征扩展并与局部拼接
            global_expanded = global_feature.expand(-1, N, -1)
            fused_features = torch.cat([local_features, global_expanded], dim=-1)
        else:
            # 关闭广播：仅使用局部特征，丢弃全局 Token
            fused_features = local_features

        # --- 第六步：坐标回归预测 ---
        preds = self.mlp(fused_features)  # (B, N, 3)

        # --- 第七步：增量积分约束 ---
        if self.use_incremental:
            coord_pred = torch.cumsum(preds, dim=1)
        else:
            coord_pred = preds

        return coord_pred