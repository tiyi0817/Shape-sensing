import torch
import torch.nn as nn
# 加入位置编码和global token后的模型
class Transformer_GlobalToken(nn.Module):
    def __init__(
        self,
        input_dim=3,
        d_model=128,
        nhead=4,
        num_layers=3,
        r_dim=9,
        max_len=512
    ):
        super().__init__()

        # === 1. 输入投影（strain + s）===
        self.input_proj = nn.Linear(input_dim + 1, d_model)

        # === 2. r → global token ===
        self.r_proj = nn.Linear(r_dim, d_model)

        # === 3. 位置编码（注意 +1）===
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_len + 1, d_model)
        )

        # === 4. Transformer ===
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),  # 小尺度
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 5, padding=2),  # 中尺度
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 9, padding=4),  # 大尺度
            nn.ReLU()
        )

        # === 5. 输出层 ===
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.LayerNorm(256),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.LayerNorm(256),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 3)
        )

    def forward(self, strain, s, r):
        # strain: (B,N,3)
        # s: (B,N,1)
        # r: (B,9)

        B, N, _ = strain.shape

        # === 1. 点特征 ===
        x = torch.cat([strain, s], dim=-1)   # (B,N,4)
        x = self.input_proj(x)               # (B,N,D)

        # === 2. global token ===
        r_token = self.r_proj(r).unsqueeze(1)   # (B,1,D)

        # === 3. 拼接 ===
        x = torch.cat([r_token, x], dim=1)      # (B,N+1,D)

        # === 4. 加位置编码 ===
        x = x + self.pos_embedding[:, :N+1, :]

        # === 5. Transformer ===
        x = self.transformer(x)                 # (B,N+1,D)

        # === 6. 去掉 global token ===
        x = x[:, 1:, :]                         # (B,N,D)

        # === 7. 每点预测 ===
        coord_pred = self.mlp(x)                # (B,N,3)

        return coord_pred