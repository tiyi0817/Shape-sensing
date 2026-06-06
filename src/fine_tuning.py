from torch.utils.data import DataLoader
from .datasets.fiber_dataset import FiberDatasetFast
# from .models.patchTST_v1_0 import Patch_FOSS_Cumsum
from .models.transformer_mlp_v1_4 import Transformer_GlobalToken_Cumsum
from .losses.loss import *

import torch
import torch.nn as nn
import os

base_dir = "D:/20225225/Transformer_MLP/checkpoints"
train_dir = "D:/20225225/Transformer_MLP/checkpoints/train87"
train_dataset = FiberDatasetFast(
    "D:/20225225/Transformer_MLP/data/split/head3_tail3/train.npy",
)

val_dataset = FiberDatasetFast(
    "D:/20225225/Transformer_MLP/data/split/head3_tail3/val.npy",
)

checkpoint_path = os.path.join(train_dir, "checkpoint_best.pth")
checkpoint = torch.load(checkpoint_path)

r_dim = 9
check = 40
EPOCHS = 600
device = torch.device("cuda")
model = Transformer_GlobalToken_Cumsum(strain_dim=4, r_dim=r_dim).to(device)
gpus = torch.cuda.device_count()
if gpus > 1:
    model = nn.DataParallel(model)
    print(f"使用{gpus}张卡训练")
    model.module.load_state_dict(checkpoint["model_state"])
else:
    model.load_state_dict(checkpoint["model_state"])

train_batch_size = 32
val_batch_size = 32
lr = 1e-5
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
# === 加载优化器 ===
optimizer.load_state_dict(checkpoint["optimizer_state"])
for param_group in optimizer.param_groups:
    param_group['lr'] = lr  # 新lr

# print(f"从 epoch {checkpoint['epoch']} 恢复训练")
print(f"加载成功，开始微调")

dataloader = DataLoader(
    train_dataset,
    batch_size=train_batch_size,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=val_batch_size,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)
