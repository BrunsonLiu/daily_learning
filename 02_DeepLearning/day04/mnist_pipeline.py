"""
Day04 - 深度学习工程化：完整的训练Pipeline

项目：用CNN做手写数字识别（MNIST），但重点是"怎么工程化地组织代码"

工程化训练Pipeline结构：
    config.py   → 配置管理（超参数集中管理）
    dataset.py  → 数据加载（Dataset + DataLoader）
    model.py    → 模型定义（nn.Module）
    trainer.py  → 训练逻辑（训练循环 + 验证 + 保存模型）
    main.py     → 入口（串联所有模块）

为什么这么拆？
    - 改模型不用改训练逻辑
    - 改数据不用改模型
    - 改超参数不用改任何代码（只改配置）
    - 别人看项目一眼就知道结构

这个文件把所有模块写在一起，方便学习。
真实项目中会拆成独立文件（和运筹学day02的模块化结构一样）。
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("dl_day04")


# ============================================================
# 1. 配置管理：所有超参数集中在一个地方
# ============================================================

@dataclass
class TrainConfig:
    # 数据相关
    data_dir: str = "./data"                # 数据下载到哪
    val_ratio: float = 0.1                  # 验证集比例（10%训练数据当验证集）

    # 训练相关
    batch_size: int = 64                    # 每次喂给模型多少样本
    epochs: int = 5                         # 训练多少轮
    learning_rate: float = 0.001            # 学习率

    # 模型相关
    conv1_channels: int = 32                # 第一层卷积核数量
    conv2_channels: int = 64                # 第二层卷积核数量

    # 保存相关
    save_dir: str = "./checkpoints"         # 模型保存目录

    # 设备
    # torch.cuda.is_available() 检测是否有GPU
    # 有GPU用GPU（快），没有用CPU
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. 数据加载：Dataset + DataLoader
# ============================================================

def get_dataloaders(config: TrainConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    返回 (train_loader, val_loader, test_loader)

    工程化要点：
    - transforms 做数据预处理（归一化、数据增强等）
    - random_split 划分训练集和验证集
    - DataLoader 自动分batch、打乱、多进程加载
    """

    # transforms.Compose 把多个预处理操作串起来
    # ToTensor(): 把PIL图片转成Tensor，像素值从[0,255]归一化到[0,1]
    # Normalize(mean, std): 进一步归一化到[-1,1]范围
    #   mean=[0.1307], std=[0.3081] 是MNIST数据集的全局均值和标准差
    #   用全局统计量归一化，让数据分布更稳定，训练收敛更快
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # datasets.MNIST 自动下载MNIST数据集
    # root: 存放路径
    # train=True: 下载训练集（60000张）
    # train=False: 下载测试集（10000张）
    # download=True: 如果本地没有就自动下载
    train_dataset = datasets.MNIST(
        root=config.data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=config.data_dir, train=False, download=True, transform=transform
    )

    # 从训练集中划出10%当验证集
    # 验证集的作用：训练过程中监控是否过拟合
    # 过拟合 = 训练集表现好但验证集表现差
    val_size = int(len(train_dataset) * config.val_ratio)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    # DataLoader 把数据分成小批次（batch），自动打乱顺序
    # batch_size: 每批多少样本
    # shuffle=True: 每个epoch打乱顺序（防止模型记住数据顺序）
    # num_workers=0: 数据加载的进程数（Windows下设0最稳定）
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    logger.info("数据加载完成: 训练集=%d, 验证集=%d, 测试集=%d",
                train_size, val_size, len(test_dataset))

    return train_loader, val_loader, test_loader


# ============================================================
# 3. 模型定义：nn.Module
# ============================================================

class MNISTNet(nn.Module):
    """
    CNN手写数字识别模型

    结构：Conv → ReLU → Pool → Conv → ReLU → Pool → FC → FC

    工程化要点：
    - 模型类继承 nn.Module
    - __init__ 里定义所有层
    - forward() 里定义前向传播逻辑
    - 不在forward里做softmax（训练时CrossEntropyLoss自带）
    """

    def __init__(self, conv1_channels: int = 32, conv2_channels: int = 64):
        super().__init__()

        # 第一个卷积块
        # Conv2d(1, 32, 3): 输入1通道(灰度图), 输出32通道, 3x3卷积核
        # padding=1: 边缘补零，保持特征图尺寸不变
        self.conv1 = nn.Conv2d(1, conv1_channels, 3, padding=1)
        # MaxPool2d(2): 2x2最大池化，特征图尺寸减半
        # 28x28 → 14x14
        self.pool1 = nn.MaxPool2d(2)

        # 第二个卷积块
        # Conv2d(32, 64, 3): 输入32通道, 输出64通道, 3x3卷积核
        self.conv2 = nn.Conv2d(conv1_channels, conv2_channels, 3, padding=1)
        # 14x14 → 7x7
        self.pool2 = nn.MaxPool2d(2)

        # 全连接层
        # 64通道 * 7x7 = 3136个特征 → 128个神经元
        self.fc1 = nn.Linear(conv2_channels * 7 * 7, 128)
        # 128 → 10（0-9十个数字）
        self.fc2 = nn.Linear(128, 10)

        # Dropout: 训练时随机丢弃50%的神经元，防止过拟合
        # 过拟合 = 模型死记硬背训练数据，在新数据上表现差
        # Dropout迫使模型不依赖某个特定神经元，提高泛化能力
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 的 shape: [batch_size, 1, 28, 28]
        # batch_size = 一批多少张图片
        # 1 = 灰度图（1个通道）
        # 28x28 = 图片尺寸

        # 第一个卷积块: Conv → ReLU → Pool
        x = self.pool1(F.relu(self.conv1(x)))
        # shape: [batch, 32, 14, 14]

        # 第二个卷积块: Conv → ReLU → Pool
        x = self.pool2(F.relu(self.conv2(x)))
        # shape: [batch, 64, 7, 7]

        # 展平：把多维特征拉成一维向量
        # [batch, 64, 7, 7] → [batch, 3136]
        x = x.view(x.size(0), -1)

        # 全连接层1 + ReLU + Dropout
        x = self.dropout(F.relu(self.fc1(x)))
        # shape: [batch, 128]

        # 全连接层2（输出层）
        x = self.fc2(x)
        # shape: [batch, 10]  ← 10个数字的得分

        # 注意：这里没有softmax！
        # 因为 CrossEntropyLoss 内部已经包含了softmax操作
        # 如果这里再加softmax，等于做了两次，训练会出问题
        return x


# ============================================================
# 4. 训练逻辑：训练循环 + 验证 + 保存模型
# ============================================================

class Trainer:
    """
    训练器：封装训练、验证、测试逻辑

    工程化要点：
    - 训练和验证分开（训练要梯度，验证不要）
    - 每个epoch结束后验证，监控过拟合
    - 保存最优模型（验证集上表现最好的）
    - 用logging记录训练过程
    """

    def __init__(self, model: nn.Module, config: TrainConfig):
        self.model = model.to(config.device)
        self.config = config
        self.device = config.device

        # CrossEntropyLoss = 多分类交叉熵损失
        # 适合多分类问题（0-9十个类别）
        # 数学公式: L = -Σ y_i * log(p_i)，其中 y_i 是one-hot标签，p_i = softmax(x_i) = exp(x_i) / Σ exp(x_j)
        self.criterion = nn.CrossEntropyLoss()
        # 其他可选损失函数及其数学公式:
        # 1. MSELoss (均方误差，用于回归): L = (1/n) * Σ (y_pred - y_true)^2
        # 2. BCELoss (二分类交叉熵): L = -[y*log(p) + (1-y)*log(1-p)]，其中 p = sigmoid(x)
        # 3. BCEWithLogitsLoss (数值稳定的二分类交叉熵): 内部组合了sigmoid + BCE
        # 4. NLLLoss (负对数似然): L = -Σ y_i * log(p_i)，需手动在前面加log_softmax
        # 5. KLDivLoss (KL散度): L = Σ y_true * (log(y_true) - log(y_pred))，衡量分布差异
        # 6. SmoothL1Loss (Huber损失): L = 0.5*(y_pred-y_true)^2 if |diff|<δ else δ*|diff|-0.5*δ^2，鲁棒回归
        # 7. MarginRankingLoss (排序损失): L = max(0, -y*(x1-x2)+margin)，学习相对顺序
        # 8. TripletMarginLoss (三元组损失): L = max(0, d(a,p) - d(a,n) + margin)，度量学习常用

        # Adam优化器：比SGD更智能，自动调整学习率
        # 大多数深度学习项目的默认选择
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

        self.best_val_acc = 0.0

    def train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个epoch，返回平均损失"""
        # model.train() 切换到训练模式
        # 作用：启用Dropout、BatchNorm等训练时才有的行为
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            # data: 图片 [batch, 1, 28, 28]
            # target: 标签 [batch]（0-9的整数）
            # .to(self.device) 把数据搬到GPU（如果有的话）
            data, target = data.to(self.device), target.to(self.device)

            # 训练5步（和Day03一样，顺序不能乱）
            # 1. 前向传播
            output = self.model(data)
            loss = self.criterion(output, target)

            # 2. 清零梯度
            self.optimizer.zero_grad()
            # 3. 反向传播
            loss.backward()
            # 4. 更新参数
            self.optimizer.step()

            # 统计指标
            total_loss += loss.item() * data.size(0)
            # output.argmax(dim=1) 取每个样本最大得分的类别
            # .eq(target) 比较预测和真实标签
            # .sum() 统计正确数量
            correct += output.argmax(dim=1).eq(target).sum().item()
            total += data.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> tuple[float, float]:
        """
        在验证集/测试集上评估

        @torch.no_grad() 装饰器：告诉PyTorch不需要计算梯度
        评估时不需要更新参数，所以不需要梯度
        不计算梯度可以节省大量内存和计算时间
        """
        # model.eval() 切换到评估模式
        # 作用：关闭Dropout、BatchNorm用全局统计量
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in data_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)

            total_loss += loss.item() * data.size(0)
            correct += output.argmax(dim=1).eq(target).sum().item()
            total += data.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def save_model(self, epoch: int, val_acc: float):
        """保存模型检查点"""
        # Path.mkdir(exist_ok=True) 目录不存在就创建，存在不报错
        # 创建保存目录，如果目录已存在则不报错
        # Path 是 pathlib 模块里的类，专门用来处理文件路径（比用字符串更优雅、跨平台更安全）
        # mkdir 是 Path 对象的方法，用来创建目录
        # parents=True 意思是：如果父目录不存在，也一并创建（类似 mkdir -p）
        # exist_ok=True 意思是：如果文件夹已经存在，不要抛出异常，直接跳过
        Path(self.config.save_dir).mkdir(parents=True, exist_ok=True)

        # 保存内容：模型参数 + 优化器状态 + epoch + 准确率
        # 优化器状态也要保存，因为Adam内部有动量等信息
        # 恢复训练时需要这些信息
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
        }
        path = os.path.join(self.config.save_dir, f"model_epoch{epoch}_acc{val_acc:.4f}.pt")
        torch.save(checkpoint, path)
        logger.info("模型已保存: %s", path)

    def load_model(self, path: str):
        """加载模型检查点（恢复训练时用）"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("模型已加载: %s, epoch=%d, val_acc=%.4f",
                     path, checkpoint["epoch"], checkpoint["val_acc"])

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        """完整训练流程"""
        logger.info("开始训练, device=%s, epochs=%d", self.device, self.config.epochs)

        for epoch in range(1, self.config.epochs + 1):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc = self.evaluate(val_loader)

            # 打印训练日志
            logger.info(
                "Epoch %d/%d | 训练损失: %.4f, 训练准确率: %.4f | 验证损失: %.4f, 验证准确率: %.4f",
                epoch, self.config.epochs, train_loss, train_acc, val_loss, val_acc,
            )

            # 保存最优模型
            # 只保存验证集上表现最好的模型，不保存每个epoch的
            # 节省磁盘空间，也避免保存过拟合的模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model(epoch, val_acc)

        logger.info("训练完成, 最优验证准确率: %.4f", self.best_val_acc)


# ============================================================
# 5. 入口：串联所有模块
# ============================================================

def main() -> None:
    # 1. 创建配置
    config = TrainConfig()
    logger.info("配置: %s", config)

    # 2. 加载数据
    train_loader, val_loader, test_loader = get_dataloaders(config)

    # 3. 创建模型
    model = MNISTNet(
        conv1_channels=config.conv1_channels,
        conv2_channels=config.conv2_channels,
    )
    # 打印模型结构，看有多少参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("模型参数总数: %d, 可训练参数: %d", total_params, trainable_params)

    # 4. 创建训练器并训练
    trainer = Trainer(model, config)
    trainer.fit(train_loader, val_loader)

    # 5. 在测试集上评估最终效果
    test_loss, test_acc = trainer.evaluate(test_loader)
    logger.info("测试集结果: 损失=%.4f, 准确率=%.4f", test_loss, test_acc)

    print("\n" + "=" * 60)
    print("  训练完成")
    print("=" * 60)
    print(f"  最优验证准确率: {trainer.best_val_acc:.4f}")
    print(f"  测试集准确率: {test_acc:.4f}")
    print(f"  模型保存在: {config.save_dir}/")


if __name__ == "__main__":
    main()
