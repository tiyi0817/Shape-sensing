from torch.utils.data import DataLoader
from .datasets.fiber_dataset import FiberDatasetFast, pad_fiber_collate_fn
# from .models.transformer_mlp_v1_4 import Transformer_GlobalToken_Cumsum
from .models.TF_MLP_MASK import Transformer_GlobalToken_Cumsum
# from .models.contiformer import ContiFormer_GlobalToken_Cumsum
from .losses.loss import loss_fn

import torch
import torch.nn as nn
import os

base_dir = "D:/20225225/Transformer_MLP/checkpoints"
train_dir = "D:/20225225/Transformer_MLP/checkpoints/train83"
train_dataset = FiberDatasetFast(
    "D:/20225225/Transformer_MLP/data/split/fixed_distance_r/train.npy",
)

val_dataset = FiberDatasetFast(
    "D:/20225225/Transformer_MLP/data/split/fixed_distance_r/val.npy",
)

checkpoint_path = os.path.join(train_dir, "checkpoint_best.pth")
checkpoint = torch.load(checkpoint_path)

r_dim = 9
check = 50
EPOCHS = 800
device = torch.device("cuda")
model = Transformer_GlobalToken_Cumsum(strain_dim=4, r_dim=r_dim).to(device)
gpus = torch.cuda.device_count()
if gpus > 1:
    model = nn.DataParallel(model)
    print(f"使用{gpus}张卡训练")
    model.module.load_state_dict(checkpoint["model_state"])  # ✅ 关键
else:
    model.load_state_dict(checkpoint["model_state"])

train_batch_size = 32
val_batch_size = 32
lr = 3e-5
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#     optimizer,
#     T_max=EPOCHS,
#     eta_min=5e-6
# )

# === 加载优化器 ===
optimizer.load_state_dict(checkpoint["optimizer_state"])
for param_group in optimizer.param_groups:
    param_group['lr'] = lr  # 新lr
# === 恢复 epoch ===
start_epoch = checkpoint["epoch"] + 1

print(f"从 epoch {checkpoint['epoch']} 恢复训练")

dataloader = DataLoader(
    train_dataset,
    batch_size=train_batch_size,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
    collate_fn=pad_fiber_collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=val_batch_size,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
    collate_fn=pad_fiber_collate_fn
)
