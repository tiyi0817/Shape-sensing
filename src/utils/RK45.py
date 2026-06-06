from scipy.interpolate import PchipInterpolator
from scipy.integrate import solve_ivp
import plotly.graph_objects as go
import numpy as np


def solute(k1, k2, s):
    spl_kx = PchipInterpolator(s, k1)
    spl_kz = PchipInterpolator(s, k2)

    def kappa1(s):  # 插值函数
        return spl_kx(s)

    def kappa2(s):  # 插值函数
        return spl_kz(s)

    def bishop_rhs(s, y):
        T = y[0:3]
        N1 = y[3:6]
        N2 = y[6:9]

        # r = y[9:10]
        # Parallel Transport Frame微分方程组
        dT_ds = kappa1(s) * N1 + kappa2(s) * N2
        dN1_ds = -kappa1(s) * T  # + w(s) * N2
        dN2_ds = -kappa2(s) * T  # - w(s) * N1
        dr = T
        return np.hstack([dT_ds, dN1_ds, dN2_ds, dr])

    TNB = np.array([0, 1, 0,
                    -1, 0, 0,
                    0, 0, -1,  # 初值标架方向（右手系）
                    0, 0, 0])
    s_span = (min(s), max(s))  # 自变量区间 s

    # 用 RK45（显式 Runge-Kutta 4(5)）求解 ODE
    sol = solve_ivp(
        bishop_rhs,  # 微分方程
        s_span,  # 自变量
        TNB,  # 初值
        method="RK45",  # 四阶龙格库塔方法
        max_step=0.5,  # 最大步长
    )

    rk45_s = sol.t  # 求解方程后离散的弧长序列
    r = sol.y[9:12, :]

    # 用 RK45 跑出来的干净坐标，构建坐标插值器
    spl_real_x = PchipInterpolator(rk45_s, r[0, :])  # 此时 r[0,:] 长度是 N_steps
    spl_real_y = PchipInterpolator(rk45_s, r[1, :])
    spl_real_z = PchipInterpolator(rk45_s, r[2, :])

    # 3. 强行拉回用户期望的 s 采样点上
    real_x = spl_real_x(s)
    real_y = spl_real_y(s)
    real_z = spl_real_z(s)

    real_points = np.column_stack([real_x, real_y, real_z])

    return real_points

def figure(pred,target):
    # 重建曲线
    fig = go.Figure(
        data=go.Scatter3d(
            x=pred[:, 0],
            y=pred[:, 1],
            z=pred[:, 2],
            mode='lines',
            line=dict(width=3, color='royalblue'),
            name='Reconstructed Fiber Centerline',
        )
    )
    # 真实曲线
    fig.add_trace(
        go.Scatter3d(
            x=target[:, 0],
            y=target[:, 1],
            z=target[:, 2],
            mode='lines',
            line=dict(width=3, color='red'),
            name='Real Line'
        )
    )

    fig.update_layout(
        title="3D Fiber Reconstruction",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode='auto'
        ),
        width=1000,
        height=900
    )

    fig.show()
