from pathlib import Path
import torch

from cnn_mnist import work1

# 如果minst数据集不存在，那么下载它
dataDir = Path("./data")
if not dataDir.exists():
    from torchvision import datasets
    datasets.MNIST('./data', download=True)

# 检测设别，有n卡就用显卡加速，否则就不用
# 我运行在 linux NVIDIA GeForce RTX 4050 上
def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True 
        print(f"检测到 NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        print(">>> 已激活 CUDA 显卡加速模式。")
    else:
        device = torch.device("cpu")
        print(">>> 未检测到 N 卡驱动或 CUDA，已切换为 CPU 模式。")
    return device

myDevice = get_device()

work1(device=myDevice,epochs=10)


