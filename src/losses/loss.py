# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn.functional as F


def loss_fn(s, pred, target):
    return ((pred - target) ** 2).mean()

def loss_fn_curvature(s, pred, target, alpha=500.0):
    """
    带有基于真实曲率自适应罚函数的三维坐标重构损失。

    参数:
        s: 上下文占位符 (对齐原接口)
        pred: 模型预测的三维坐标, shape 通常为 [Batch, N, 3] 或 [N, 3]
        target: 真实的三维坐标, shape 必须与 pred 相同
        alpha: 罚函数放大系数 (基于数据集分布设定，默认为 500.0)
    """
    # 1. 计算基础误差 (从 MSE 切换为了物理意义更明确的 欧式距离 L2 Norm)
    # 增加 1e-8 防止 pred 与 target 完全重合时求导产生 NaN
    squared_diff = (pred - target) ** 2
    base_error = torch.sqrt(torch.sum(squared_diff, dim=-1) + 1e-8)  # shape: [..., N]

    # 2. 计算真实标签的外接圆曲率作为静态权重 (完全切断梯度)
    with torch.no_grad():
        N_pts = target.shape[-2]  # 获取序列长度 N

        # 极短序列防御
        if N_pts < 3:
            return base_error.mean()

        # 提取 A, B, C 三点 (支持带有 Batch 维度的情况)
        A = target[..., :-2, :]
        B = target[..., 1:-1, :]
        C = target[..., 2:, :]

        # 计算边向量
        AB = B - A
        BC = C - B
        AC = C - A

        # 计算边长
        a = torch.norm(AB, p=2, dim=-1)
        b = torch.norm(BC, p=2, dim=-1)
        c = torch.norm(AC, p=2, dim=-1)

        # 计算叉乘 ||AB x BC||
        cross_prod = torch.cross(AB, BC, dim=-1)
        cross_norm = torch.norm(cross_prod, p=2, dim=-1)

        # 计算内部节点的 Menger 曲率, shape: [..., N-2]
        kappa_inner = (2.0 * cross_norm) / (a * b * c + 1e-12)

        # 边界处理：首尾两个端点没有完整的相邻点，直接复制相邻内部节点的曲率
        # shape 补齐到 [..., N]
        kappa = torch.cat([
            kappa_inner[..., :1],  # 首节点复制第1个内部曲率
            kappa_inner,
            kappa_inner[..., -1:]  # 尾节点复制最后一个内部曲率
        ], dim=-1)

    # 3. 组装动态罚函数权重
    # 直线段 kappa=0 时，权重为 1；极值弯曲段 kappa=0.004 时，权重为 1 + 500*0.004 = 3
    penalty_weights = 1.0 + alpha * kappa  # shape: [..., N]

    # 4. 加权误差
    weighted_loss = base_error * penalty_weights

    # 5. 返回最终的标量 Loss
    return weighted_loss.mean()

def loss_fn_relative(s, pred, target, epsilon=1):
    """
    计算相对位移误差 Loss:
    Loss = (位置预测误差) / (真实位移大小 + epsilon)

    参数:
        pred: 预测坐标 Tensor, shape (B, N, 3) 假设最后一维是 (X, Y, Z)
        target: 真实坐标 Tensor, shape (B, N, 3) 假设最后一维是 (X, Y, Z)
        epsilon: 防止分母为 0 的微小常数
    """
    if s.dim() == 3 and s.size(-1) == 1:
        s = s.squeeze(-1) * 10

    # 1. 计算欧式距离位置误差 (欧氏距离)
    # L2 Norm: sqrt((pred_x - target_x)^2 + (pred_y - target_y)^2 + (pred_z - target_z)^2)
    position_error = torch.norm(pred - target, p=2, dim=-1)

    # 2. 计算真实的径向位移大小 (去除 Y 轴分布的影响)
    # 假设目标张量最后一维的索引: 0是X, 1是Y, 2是Z
    target_x = target[..., 0]
    target_z = target[..., 2]
    target_y = target[..., 1] - s
    # displacement = sqrt(x^2 + z^2)
    displacement = torch.sqrt(target_x ** 2 + target_z ** 2 + target_y ** 2)

    # 3. 计算相对误差 (除以真实的位移大小)
    # 加上 epsilon 兜底，防止光纤未发生弯曲时分母为 0 导致 Loss 爆炸 (NaN/Inf)
    relative_error = position_error / (displacement + epsilon)

    # 4. 求均值作为最终的 Loss
    return relative_error.mean()


def loss_diff(pred, target, weight_delta=5.0):
    loss_coord = loss_fn(pred, target)  # 点坐标
    pred1 = torch.diff(pred, dim=1)
    coord1 = torch.diff(target, dim=1)
    loss_delta = loss_fn(pred1, coord1)  # 增量

    return loss_coord + weight_delta * loss_delta


def loss_tangent(pred, target, unit_tangent, alpha=5.0):
    # 1. 计算真实的切向量 (Ground Truth Tangent)
    # 用真实坐标求差分
    delta_gt = torch.diff(target, dim=1)  # (B, N-1, 3)
    # 补齐第一个点的差分，保持形状为 (B, N, 3)
    delta_gt = torch.cat([delta_gt[:, 0:1, :], delta_gt], dim=1)
    # 归一化得到真实单位切向量
    true_tangent = F.normalize(delta_gt, p=2, dim=-1, eps=1e-8)

    # 2. 局部方向损失 (非常强大)
    # 使用 1 - 余弦相似度，使得方向完全一致时 Loss 为 0
    loss_tangent = (1.0 - F.cosine_similarity(unit_tangent, true_tangent, dim=-1)).mean()

    # 3. 绝对坐标损失 (保留你的原 MSE，但可以适当降权)
    loss_coord = F.mse_loss(pred, target)

    # 4. 组合 Loss
    # 早期让网络猛烈学习局部方向 (alpha 设大)，后期平稳了再微调绝对坐标
    total_loss = loss_coord + alpha * loss_tangent


def physics_informed_loss(pred, target, alpha=10.0, beta=100.0, boundary_weight=20.0):
    """
    终极版物理先验复合损失函数 (Physics-Informed Loss)

    参数:
        pred: (B, N, 3) 模型预测的坐标
        target: (B, N, 3) 真实的坐标
        alpha: 一阶差分(相对切线/平滑度)的权重
        beta: 二阶差分(曲率/真实应变约束)的权重
        boundary_weight: 起点(固定端)的额外惩罚权重
    """

    # ==========================================
    # 1. 宏观绝对位置约束 (MSE)
    # 作用：保证模型的大致走向是对的 (你目前 300 左右的基础)
    # ==========================================
    loss_mse = F.mse_loss(pred, target)

    # ==========================================
    # 2. 局部相对位移约束 / 一阶差分 (Smooth L1)
    # 作用：约束相邻点之间的切线向量。使用 Smooth L1 防止个别大间距点导致梯度爆炸
    # ==========================================
    pred_diff1 = torch.diff(pred, dim=1)  # (B, N-1, 3)
    target_diff1 = torch.diff(target, dim=1)
    loss_diff1 = F.smooth_l1_loss(pred_diff1, target_diff1)

    # ==========================================
    # 3. 物理曲率与应变约束 / 二阶差分 (Smooth L1)
    # 作用：逼近真实的物理弯折率。高阶导数极易震荡，强烈建议使用 Smooth L1
    # ==========================================
    pred_diff2 = torch.diff(pred_diff1, dim=1)  # (B, N-2, 3)
    target_diff2 = torch.diff(target_diff1, dim=1)
    loss_diff2 = F.smooth_l1_loss(pred_diff2, target_diff2)

    # ==========================================
    # 4. 边界锚定约束 (MSE)
    # 作用：光纤的 index 0 是固定在平台上的。起点失之毫厘，末端谬以千里。
    # ==========================================
    loss_boundary = F.mse_loss(pred[:, 0, :], target[:, 0, :])

    # ==========================================
    # 5. 总损失加权融合
    # ==========================================
    total_loss = loss_mse + (alpha * loss_diff1) + (beta * loss_diff2) + (boundary_weight * loss_boundary)

    # 构建字典用于控制台或 TensorBoard 监控 (使用 .item() 释放计算图内存)
    loss_dict = {
        "loss_total": total_loss.item(),
        "loss_mse": loss_mse.item(),
        "loss_diff1": loss_diff1.item(),
        "loss_diff2": loss_diff2.item(),
        "boundary": loss_boundary.item()
    }

    return total_loss, loss_dict
