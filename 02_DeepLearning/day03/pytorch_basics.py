"""
Day03 - 深度学习入门：PyTorch基础

学习目标：
1. Tensor（张量）：PyTorch的核心数据结构
2. 自动求导：autograd
3. 一个完整的训练循环：前向传播 → 计算损失 → 反向传播 → 更新参数

PyTorch核心概念：
- Tensor = 多维数组（类似numpy数组，但能在GPU上跑，能自动求导）
- autograd = 自动计算梯度（不用手写求导公式）
- nn.Module = 神经网络模块（定义网络结构）
"""

import torch
import torch.nn as nn


def tensor_basics():
    print("=" * 60)
    print("  1. Tensor 基础")
    print("=" * 60)

    # torch.tensor() 创建张量，类似 numpy.array()
    # [1.0, 2.0, 3.0] 是一维张量，也叫向量
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])

    print(f"  a = {a}")
    print(f"  b = {b}")

    # 张量运算：逐元素操作（对应位置相加/相乘）
    print(f"  a + b = {a + b}")       # [5, 7, 9]
    print(f"  a * b = {a * b}")       # [4, 10, 18]  注意：这不是矩阵乘法，是逐元素相乘

    # 常用聚合操作
    print(f"  a.sum() = {a.sum()}")   # 所有元素求和 = 6.0
    print(f"  a.mean() = {a.mean()}") # 所有元素求平均 = 2.0

    # torch.randn(3, 4) 生成3行4列的随机矩阵，值服从标准正态分布
    # shape 表示张量的形状（维度），(3,4) 表示3行4列
    x = torch.randn(3, 4)
    print(f"\n  随机矩阵 shape={x.shape}:")
    print(f"  {x}")

    print(f"\n  和numpy的对比:")
    print(f"  numpy: 只能在CPU上跑，不能自动求导")
    print(f"  tensor: 可以在GPU上跑，可以自动求导")


def autograd_demo():
    print("\n" + "=" * 60)
    print("  2. 自动求导 autograd")
    print("=" * 60)

    # requires_grad=True 告诉PyTorch："请追踪这个变量的计算过程，我后面要算梯度"
    # 如果不设这个，backward()会报错
    x = torch.tensor(2.0, requires_grad=True)

    # 定义函数 y = x^2 + 3x + 1
    # PyTorch会自动记录这个计算图：x → x^2 → +3x → +1 → y
    y = x ** 2 + 3 * x + 1

    print(f"  y = x^2 + 3x + 1")
    print(f"  当 x = {x.item()} 时, y = {y.item()}")
    # .item() 把单元素张量转成Python数字

    # backward() 反向传播，自动计算 dy/dx
    # 原理：沿着计算图反向走，用链式法则算每一步的梯度
    y.backward()

    # x.grad 存的就是 dy/dx 的值
    # 数学验证：dy/dx = 2x + 3 = 2*2 + 3 = 7
    print(f"  dy/dx = 2x + 3 = {x.grad.item()}")
    print(f"  验证: 2*2 + 3 = {2*2+3}")

    print(f"\n  为什么这很重要？")
    print(f"  深度学习训练 = 反复更新参数让损失变小")
    print(f"  更新参数需要梯度 → autograd自动算出来")


def simple_training_loop():
    print("\n" + "=" * 60)
    print("  3. 完整训练循环：线性回归")
    print("=" * 60)

    # 固定随机种子，保证每次运行结果一样
    torch.manual_seed(42)

    # 生成训练数据：y = 3*X + 2 + 噪声
    # torch.randn(100, 1) 生成100行1列的随机数（100个样本，每个1个特征）
    X = torch.randn(100, 1)
    # 真实关系是 y = 3*X + 2，加上0.5倍的随机噪声模拟真实数据
    y = 3 * X + 2 + 0.5 * torch.randn(100, 1)

    # nn.Linear(1, 1) 创建一个线性层：y = w*X + b
    # 输入维度1，输出维度1
    # 初始时 w 和 b 是随机值，训练的目标是让 w→3, b→2
    model = nn.Linear(1, 1)

    # MSELoss = 均方误差损失函数 = (预测值 - 真实值)^2 的平均
    # 用来衡量"预测得有多差"
    loss_fn = nn.MSELoss()

    # SGD = 随机梯度下降优化器
    # lr=0.01 是学习率：每步走多远（太大不稳定，太小收敛慢）
    # model.parameters() 返回模型中所有需要训练的参数（w和b）
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    print(f"  训练前: weight={model.weight.item():.4f}, bias={model.bias.item():.4f}")
    print(f"  真实值: weight=3.0000, bias=2.0000")

    # 训练循环：重复200轮
    for epoch in range(200):
        # 第1步：前向传播 —— 用当前参数算预测值
        y_pred = model(X)

        # 第2步：计算损失 —— 预测值和真实值差多少
        loss = loss_fn(y_pred, y)

        # 第3步：清零梯度 —— 梯度会累加，不清零的话会把上一轮的梯度加进来
        optimizer.zero_grad()

        # 第4步：反向传播 —— 自动计算每个参数的梯度（∂loss/∂w, ∂loss/∂b）
        loss.backward()

        # 第5步：更新参数 —— 沿梯度反方向走一步（让loss变小）
        # w = w - lr * ∂loss/∂w
        # b = b - lr * ∂loss/∂b
        optimizer.step()

        # 每50轮打印一次进度
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | w={model.weight.item():.4f}, b={model.bias.item():.4f}")

    print(f"\n  训练后: weight={model.weight.item():.4f}, bias={model.bias.item():.4f}")
    print(f"  接近真实值 weight=3.0, bias=2.0")


def training_loop_summary():
    print("\n" + "=" * 60)
    print("  训练循环总结")
    print("=" * 60)
    print("""
每个深度学习训练都是这个循环：

    for epoch in range(num_epochs):
        # 1. 前向传播：用当前参数算预测值
        y_pred = model(X)

        # 2. 计算损失：预测值和真实值差多少
        loss = loss_fn(y_pred, y)

        # 3. 清零梯度（防止累加）
        optimizer.zero_grad()

        # 4. 反向传播：自动计算梯度
        loss.backward()

        # 5. 更新参数：沿梯度方向走一步
        optimizer.step()

5步缺一不可，顺序不能乱！
""")


def main() -> None:
    tensor_basics()
    autograd_demo()
    simple_training_loop()
    training_loop_summary()


if __name__ == "__main__":
    main()
