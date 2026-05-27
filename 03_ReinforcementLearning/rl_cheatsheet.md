# 强化学习八股速记

> 你有基础，这份只列公式+关键区别+面试高频问法，不解释概念

---

## 一、核心公式

### 1. Bellman方程

**期望形式：**
```
V^π(s) = Σ_a π(a|s) Σ_{s',r} p(s',r|s,a) [r + γV^π(s')]

Q^π(s,a) = Σ_{s',r} p(s',r|s,a) [r + γ Σ_{a'} π(a'|s') Q^π(s',a')]
```

**最优形式：**
```
V*(s) = max_a Σ_{s',r} p(s',r|s,a) [r + γV*(s')]

Q*(s,a) = Σ_{s',r} p(s',r|s,a) [r + γ max_{a'} Q*(s',a')]
```

**面试问法：** V和Q的关系？
```
V*(s) = max_a Q*(s,a)
V^π(s) = Σ_a π(a|s) Q^π(s,a)
```

### 2. TD Learning

**TD(0)：**
```
V(s) ← V(s) + α[r + γV(s') - V(s)]
```

**SARSA（on-policy）：**
```
Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
```
a' 由当前策略π选出

**Q-Learning（off-policy）：**
```
Q(s,a) ← Q(s,a) + α[r + γ max_{a'} Q(s',a') - Q(s,a)]
```
a' 取max，不管当前策略

**面试高频：SARSA vs Q-Learning区别？**
| | SARSA | Q-Learning |
|---|---|---|
| 类型 | on-policy | off-policy |
| 更新目标 | r + γQ(s',a') | r + γmax Q(s',a') |
| a'来源 | 当前策略选 | 直接取max |
| 行为 | 保守（怕撞） | 激进（假设最优） |
| 例子 | 走悬崖走远路 | 走悬崖走边上 |

### 3. 策略梯度

**基本形式：**
```
∇J(θ) = E[Σ_t ∇log π(a_t|s_t;θ) · G_t]
```

**REINFORCE（蒙特卡洛）：**
```
G_t = Σ_{k=0}^{T-t} γ^k r_{t+k+1}   （从t到结束的累计回报）
θ ← θ + α ∇log π(a_t|s_t;θ) · G_t
```

**Actor-Critic：**
```
用V(s)或Q(s,a)代替G_t（减小方差）
θ ← θ + α ∇log π(a_t|s_t;θ) · A(s_t,a_t)

A(s,a) = Q(s,a) - V(s)   （优势函数）
       ≈ r + γV(s') - V(s)   （TD error近似）
```

**面试问法：策略梯度方差为什么大？怎么减？**
- 大：G_t是蒙特卡洛采样，一条轨迹的方差很大
- 减：用baseline（V(s)）、用Critic估计、用GAE

### 4. GAE（Generalized Advantage Estimation）

```
δ_t = r_t + γV(s_{t+1}) - V(s_t)           （TD error）
A_t^GAE(λ) = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}   （多步TD的指数加权）
```

- λ=0: A = δ_t（单步TD，偏差大方差小）
- λ=1: A = Σ γ^l δ_{t+l} = G_t - V(s_t)（蒙特卡洛，偏差小方差大）
- λ∈(0,1): 偏差和方差的trade-off

**面试问法：GAE中λ的作用？**
→ 控制偏差-方差权衡

---

## 二、算法分类

### 按策略类型分

| | On-Policy | Off-Policy |
|---|---|---|
| 定义 | 行为策略=目标策略 | 行为策略≠目标策略 |
| 优点 | 稳定 | 样本效率高 |
| 缺点 | 样本效率低 | 不稳定 |
| 代表 | SARSA, REINFORCE, PPO, TRPO | Q-Learning, DQN, SAC, DDQN |

### 按值函数类型分

| | Value-Based | Policy-Based | Actor-Critic |
|---|---|---|---|
| 学什么 | Q(s,a)或V(s) | π(a\|s) | 两个都学 |
| 动作选择 | argmax Q | 采样π | 采样π |
| 连续动作 | 不行 | 行 | 行 |
| 代表 | DQN | REINFORCE | PPO, SAC, DDPG |

### 按更新方式分

| | Monte Carlo | TD |
|---|---|---|
| 更新时机 | 一轮结束 | 每一步 |
| 偏差 | 无 | 有（bootstrap） |
| 方差 | 大 | 小 |
| 代表 | REINFORCE | Q-Learning, DQN |

---

## 三、DQN系列改进

### DQN（2015 Mnih et al.）

```
基础：Q(s,a;θ) 神经网络代替Q表
改进1：Experience Replay（打破相关性）
改进2：Target Network（稳定Q_target）
```

### Double DQN（2016 van Hasselt et al.）

```
DQN问题：max操作导致过估计（overestimation）
修复：选动作和评估Q值用不同网络
    a* = argmax_a Q(s',a; θ)           ← 主网络选动作
    Q_target = r + γ Q(s',a*; θ^-)     ← 目标网络评估
```

**面试问法：DQN为什么过估计？**
→ max E[X] ≥ E[max X]，取max会选到噪声最大的

### Dueling DQN（2016 Wang et al.）

```
Q(s,a) = V(s) + A(s,a)
V(s): 状态本身的价值
A(s,a): 在该状态下选a比平均好多少

网络结构：共享特征层 → 分两支 → V和A → 相加得Q
```

### Prioritized Experience Replay（2016 Schaul et al.）

```
按TD error大小采样：|δ|越大越优先
概率：p_i = |δ_i| + ε
采样后重要性采样修正：w_i = (N·p_i)^(-β)
```

### Rainbow DQN（2017 Hessel et al.）

```
6个改进的组合：
1. Double DQN
2. Dueling架构
3. Prioritized Replay
4. Noisy Net（探索）
5. Distributional RL（学Q值分布）
6. N-step Return（多步TD）
```

---

## 四、Policy Gradient系列

### TRPO（2015 Schulman et al.）

```
目标：max E[π_θ(a|s)/π_θ_old(a|s) · A(s,a)]
约束：E[KL(π_θ_old || π_θ)] ≤ δ

关键：信赖域约束，保证每次更新不步子太大
实现：共轭梯度法求自然梯度
```

**面试问法：TRPO为什么比Vanilla PG稳定？**
→ 信赖域约束限制策略变化幅度，不会一步走太远

### PPO（2017 Schulman et al.）

```
PPO-Clip（最常用）：
    r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
    L = min(
        r_t(θ) · A_t,
        clip(r_t(θ), 1-ε, 1+ε) · A_t
    )

clip把r_t限制在[1-ε, 1+ε]，等效于软约束
ε通常=0.1或0.2
```

**面试问法：PPO vs TRPO？**
| | TRPO | PPO |
|---|---|---|
| 约束 | 硬KL约束 | 软clip |
| 实现 | 共轭梯度（复杂） | 一阶优化（简单） |
| 效果 | 理论更强 | 实际差不多 |
| 工业界 | 少用 | **标准选择** |

### PPO完整训练循环（面试常考）

```
for iteration:
    1. 用π_θ_old收集一批数据 {(s,a,r,s')}
    2. 用GAE计算优势A_t
    3. 用V网络计算returns（Critic目标）
    4. 多个epoch更新：
       for epoch in range(K):  # K=3~10
           for mini_batch:
               # Actor loss
               r = π_θ(a|s) / π_θ_old(a|s)
               actor_loss = -min(r·A, clip(r,1-ε,1+ε)·A).mean()
               # 加熵正则
               actor_loss -= c1 * entropy(π_θ)
               # Critic loss
               critic_loss = MSE(V(s), returns)
               # 总loss
               loss = actor_loss + c2 * critic_loss
               optimizer.step()
```

---

## 五、连续动作空间算法

### DDPG（2015 Lilicrap et al.）

```
= DQN + Deterministic Policy Gradient
Actor: μ(s;θ^μ) → 直接输出动作（不是概率）
Critic: Q(s,a;θ^Q) → 评估动作价值

更新：
    Critic: loss = MSE(Q(s,a), r + γQ(s',μ(s');θ^Q'))
    Actor:  ∇θ^μ J ≈ E[∇_a Q(s,a;θ^Q) · ∇θ^μ μ(s;θ^μ)]

技巧：soft update (τ=0.001), Ornstein-Uhlenbeck噪声
```

### TD3（2018 Fujimoto et al.）

```
DDPG的问题：Q值过估计 → 策略崩溃
三个改进：
1. Clipped Double Q: Q_target = min(Q1(s',a'), Q2(s',a'))
2. Delayed Policy Update: Critic更新2次，Actor更新1次
3. Target Policy Smoothing: a' = μ(s') + clip(ε, -c, c), ε~N(0,σ)
```

### SAC（2018 Haarnoja et al.）

```
= TD3 + 最大熵框架
目标：max E[Σ (r_t + α·H(π(·|s_t)))]
       即同时最大化奖励和策略熵

α是温度系数，自动调节（越大越随机探索）

Actor: π(a|s) 输出高斯分布的均值和方差
Critic: 两个Q网络（同TD3的Clipped Double Q）

核心loss：
    α_loss = -α · (log π(a|s) + target_entropy)
    critic_loss = MSE(Q, r + γ(min Q_target - α log π))
    actor_loss = E[α log π(a|s) - Q(s,a)]
```

**面试问法：SAC vs TD3？**
| | TD3 | SAC |
|---|---|---|
| 策略 | 确定性 | 随机性 |
| 探索 | 噪声 | 熵正则 |
| 多模态 | 不行 | 行 |
| 稳定性 | 好 | 更好 |
| 推荐 | 确定性控制 | 通用 |

---

## 六、面试高频问题

### Q1: On-policy vs Off-policy本质区别？
```
On-policy: 评估的策略 = 采样的策略 → 必须用当前策略的数据
Off-policy: 评估的策略 ≠ 采样的策略 → 可以用旧数据

关键：off-policy能用replay buffer，on-policy不能
→ off-policy样本效率高，on-policy更稳定
```

### Q2: 为什么PPO是工业界标准？
```
1. 稳定：clip限制策略变化，不会崩溃
2. 简单：一阶优化，不需要共轭梯度
3. 通用：离散/连续动作都行
4. 样本效率：比Vanilla PG好（多epoch更新）
5. OpenAI调好了默认参数，开箱即用
```

### Q3: Exploration vs Exploitation的方法？
```
ε-greedy: 以ε概率随机
Noisy Net: 网络参数加噪声
Entropy Bonus: 目标函数加 -α·H(π)
Upper Confidence Bound: 选Q+U（U=不确定性）
Intrinsic Curiosity: 预测误差作为额外奖励
RND: 随机网络蒸馏，预测差异=新奇度
```

### Q4: Reward Shaping注意什么？
```
原则：potential-based shaping不改变最优策略
    F(s,s') = γΦ(s') - Φ(s)
    加了F之后，最优策略不变，但学习更快

错误做法：直接给中间奖励，可能改变最优策略
```

### Q5: Sparse Reward怎么处理？
```
1. Reward Shaping（设计中间奖励）
2. Curriculum Learning（从简单到难）
3. Hindsight Experience Replay (HER)（把达到的状态当目标）
4. Imitation Learning（先模仿再强化）
5. Intrinsic Motivation（好奇心驱动）
```

### Q6: DQN的几个关键超参数？
```
replay_buffer_size: 10000~1000000
batch_size: 32~256
target_update_freq: 100~10000步（硬更新）
tau: 0.001~0.01（软更新）
gamma: 0.99
epsilon: 1.0 → 0.01
learning_rate: 1e-4 ~ 1e-3
```

### Q7: 算法选择决策树？
```
动作空间离散？
├── 是 → DQN系列（DQN/Double/Dueling/Rainbow）
└── 否 → 动作空间连续
    ├── 需要高稳定性 → PPO
    ├── 需要高样本效率 → SAC
    └── 确定性控制 → TD3/DDPG
```

---

## 七、算法时间线（背这个就行）

```
1989  Q-Learning (Watkins)
1992  REINFORCE (Williams)
1999  Actor-Critic (Konda & Tsitsiklis)
2013  DQN (Mnih et al., 初版)
2015  DQN (Nature版) + Double DQN
2016  Dueling DQN, Prioritized Replay, A3C
2017  PPO, Rainbow, DDPG改进版
2018  SAC, TD3
2019  PPO2, SAC-Auto-α
2020+  Decision Transformer, Offline RL
```

---

## 八、一句话总结每个算法

| 算法 | 一句话 |
|------|--------|
| Q-Learning | 离散状态，off-policy，max选动作 |
| SARSA | 离散状态，on-policy，跟着策略走 |
| DQN | Q表→神经网络 + Replay + Target Net |
| Double DQN | 选动作和评估分开，解决过估计 |
| Dueling DQN | Q=V+A，分离状态价值和动作优势 |
| REINFORCE | 蒙特卡洛策略梯度，高方差 |
| Actor-Critic | Actor学策略+Critic学值函数，减方差 |
| A3C | 异步多线程Actor-Critic |
| TRPO | 策略梯度+KL约束，稳定但复杂 |
| PPO | TRPO简化版，clip代替KL，工业标准 |
| DDPG | DQN+连续动作，确定性策略梯度 |
| TD3 | DDPG+双Q+延迟更新+平滑 |
| SAC | TD3+最大熵，自动探索，当前SOTA |
