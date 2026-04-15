import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, accuracy_score

config = {
    "batch_size": 64,          # 批大小
    "learning_rate": 1e-3,     # 学习率
    "conv1_out": 16,           # 第一层卷积输出通道
    "conv2_out": 32,           # 第二层卷积输出通道
    "kernel_size": 3,          # 卷积核大小
    "dropout_rate": 0.25,      # 丢弃率
    "fc1_hidden": 128,         # 全连接层隐藏节点
    "img_size": 28,            # 输入图像尺寸
    "data_path": './data',     # MNIST存放路径
    "val_path": './input/cnn/validation_dataset', # 自定义验证集路径
    "output_dir": './output'   # 结果保存路径
}

res = {"accuracy": [], "precision": [], "recall": []}

class SimpleCNN(nn.Module):
    def __init__(self, cfg):
        super(SimpleCNN, self).__init__()

        padding = cfg["kernel_size"] // 2
        
        self.conv1 = nn.Conv2d(1, cfg["conv1_out"], kernel_size=cfg["kernel_size"], padding=padding)
        self.conv2 = nn.Conv2d(cfg["conv1_out"], cfg["conv2_out"], kernel_size=cfg["kernel_size"], padding=padding)
        self.pool = nn.MaxPool2d(2, 2)
        
        reduced_size = cfg["img_size"] // 4
        flatten_dim = cfg["conv2_out"] * reduced_size * reduced_size
        
        self.fc1 = nn.Linear(flatten_dim, cfg["fc1_hidden"])
        self.fc2 = nn.Linear(cfg["fc1_hidden"], 10)
        self.dropout = nn.Dropout(cfg["dropout_rate"])

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1) # 展平
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def validate(model, device, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    return acc, prec, rec

def work1(device,epochs,cfg=config):
    print(f"使用设备: {device}")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_loader = DataLoader(
        datasets.MNIST(root=cfg["data_path"], train=True, download=True, transform=transform),
        batch_size=cfg["batch_size"], shuffle=True
    )
    
    val_path = Path(cfg["val_path"])
    val_loader = DataLoader(
        datasets.ImageFolder(root=str(val_path), transform=transform),
        batch_size=cfg["batch_size"], shuffle=False
    )

    model = SimpleCNN(cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()


        # 每次循环都在验证集上测试        
        acc, prec, rec = validate(model, device, val_loader)
        res["accuracy"].append(acc)
        res["precision"].append(prec)
        res["recall"].append(rec)
        print(f"Epoch {epoch+1}/{epochs} | Acc: {acc:.2f}% | Prec: {prec:.2f}% | Rec: {rec:.2f}%")

    plt.figure(figsize=(10, 6))
    epochs_range = np.arange(1, epochs + 1)
    
    plt.plot(epochs_range, res["accuracy"], 'r-o', label='Accuracy', linewidth=2)
    plt.plot(epochs_range, res["precision"], 'g-s', label='Precision', linewidth=2)
    plt.plot(epochs_range, res["recall"], 'b-^', label='Recall', linewidth=2)
    
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.title(f"CNN Metrics (Kernel: {cfg['kernel_size']}, LR: {cfg['learning_rate']})")
    plt.xlabel("Epoch")
    plt.ylabel("Score (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    out = Path(cfg["output_dir"])
    out.mkdir(exist_ok=True)
    plt.savefig(out / "experiment_results.png")
