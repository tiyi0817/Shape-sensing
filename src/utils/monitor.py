import time
import torch
import psutil
import pynvml
from torch.utils.tensorboard import SummaryWriter


class TrainMonitor:
    def __init__(self, log_dir="./runs", gpu_id=0):
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0

        # GPU初始化
        self.gpu_id = gpu_id
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

        # 时间记录
        self.data_start = None
        self.step_start = None

    # =========================
    # ⏱ 时间控制
    # =========================
    def start_data_timer(self):
        self.data_start = time.time()

    def start_step_timer(self):
        self.step_start = time.time()

    def log_dict_separate(self, scalar_dict, step, prefix=""):
        """
        场景 A：将字典里的每个键值对，分别画成一张独立的图表
        用法: monitor.log_dict_separate(loss_dict, epoch, prefix="Train/")
        """
        for key, value in scalar_dict.items():
            # 加上 prefix 可以让 TensorBoard 自动把图表分到 "Train" 或 "Val" 标签页下
            tag = f"{prefix}{key}" if prefix else key
            self.writer.add_scalar(tag, value, step)

    # =========================
    # 📊 主记录函数
    # =========================
    def log_step(self, loss=None, lr=None):
        now = time.time()

        # 时间
        data_time = now - self.data_start if self.data_start else 0
        step_time = now - self.step_start if self.step_start else 0

        # GPU（自己的）
        gpu_mem_self = torch.cuda.memory_allocated() / 1024**2

        # GPU（全局）
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        gpu_mem_total = mem_info.used / 1024**2

        util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)

        # CPU / RAM
        cpu_usage = psutil.cpu_percent()
        ram_usage = psutil.virtual_memory().percent

        # =========================
        # 写入 TensorBoard
        # =========================
        if loss is not None:
            self.writer.add_scalar("Train/Loss", loss, self.global_step)

        if lr is not None:
            self.writer.add_scalar("Train/LR", lr, self.global_step)

        # self.writer.add_scalar("Time/Data_Load", data_time, self.global_step)
        # self.writer.add_scalar("Time/Step", step_time, self.global_step)

        # self.writer.add_scalar("GPU/Memory_MB_self", gpu_mem_self, self.global_step)
        # self.writer.add_scalar("GPU/Memory_MB_total", gpu_mem_total, self.global_step)
        # self.writer.add_scalar("GPU/Utilization", util.gpu, self.global_step)

        # self.writer.add_scalar("CPU/Usage", cpu_usage, self.global_step)
        # self.writer.add_scalar("RAM/Usage", ram_usage, self.global_step)

        # =========================
        # ⚠️ GPU被抢检测（很实用）
        # =========================
        if util.gpu > 80 and gpu_mem_self < 2000:
            self.writer.add_scalar("Warning/GPU_Contention", 1, self.global_step)

        self.global_step += 1

    def close(self):
        self.writer.close()