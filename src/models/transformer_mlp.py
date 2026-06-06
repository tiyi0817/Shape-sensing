import torch
import torch.nn as nn

class Transformer_MLP(nn.Module):
    def __init__(
        self,
        input_dim=3,
        d_model=128,
        nhead=4,
        num_layers=3,
        r_dim=9
    ):
        super().__init__()

        # 输入：strain + s
        self.input_proj = nn.Linear(input_dim + 1, d_model)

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

        # 每个点预测
        self.mlp = nn.Sequential(
            nn.Linear(d_model + r_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, strain, s, r):
        # strain: (B,N,3)
        # s: (B,N,1)

        # === 1. 拼接位置 ===
        x = torch.cat([strain, s], dim=-1)   # (B,N,4)

        x = self.input_proj(x)               # (B,N,D)
        x = self.transformer(x)              # (B,N,D)

        # === 2. 拼接结构参数 ===
        B, N, _ = x.shape
        r = r.unsqueeze(1).repeat(1, N, 1)

        x = torch.cat([x, r], dim=-1)        # (B,N,D+R)

        # === 3. 每点预测 ===
        coord_pred = self.mlp(x)             # (B,N,3)

        return coord_pred