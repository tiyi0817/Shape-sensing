# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self, input_dim=3, latent_dim=128, r_dim=6):
        super().__init__()

        # 将strain映射
        self.encoder = nn.Linear(input_dim, latent_dim)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + 1 + r_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, strain, s, r):
        # strain: (B,N,3)
        # s: (B,K,1)
        # r: (B,R)

        x = self.encoder(strain)  # (B,N,D)
        latent = x.mean(dim=1)  # (B,D)

        # 扩展
        B, K, _ = s.shape
        latent = latent.unsqueeze(1).repeat(1, K, 1)
        r = r.unsqueeze(1).repeat(1, K, 1)

        z = torch.cat([latent, s, r], dim=-1)

        return self.mlp(z)
