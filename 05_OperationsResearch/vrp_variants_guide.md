# VRP 变种：算法匹配、局限性与研究方向

> 注：本文档聚焦于**不同变种适合什么算法、各算法的局限性、当前研究方向**，问题定义部分简略。

---

## 一、算法总览：变种 × 算法匹配矩阵

```
                    精确算法     列生成      局部搜索     ALNS      遗传/进化     RL/学习      混合方法
                    (Gurobi)   (Branch&Cut) (2-opt)              (GA/EA)      (GNN/RL)    (B&P+LNS)
────────────────────────────────────────────────────────────────────────────────────────────────────
CVRP                  ★★★★★       ★★★★       ★★★★       ★★★★★       ★★★          ★★          ★★★★★
VRPTW                 ★★★★        ★★★★       ★★★        ★★★★★       ★★★          ★★          ★★★★★
CVRPTW                ★★★         ★★★        ★★★        ★★★★        ★★           ★           ★★★★
HVRP                  ★★★         ★★★★       ★★★        ★★★★        ★★★          ★★          ★★★★
MDVRP                 ★★          ★★★        ★★★        ★★★★        ★★★★         ★★          ★★★★
VRPPDTW               ★★          ★★★★       ★★         ★★★★★       ★★★          ★★          ★★★★★
2E-VRP                ★           ★★         ★★         ★★★★        ★★★          ★           ★★★★
E-VRP                 ★★          ★★         ★★★        ★★★★        ★★★          ★★          ★★★
LRP                   ★★          ★★★        ★★★        ★★★★        ★★★★         ★★          ★★★★
DVRP                  ✗           ✗          ★★         ★★★★        ★★★          ★★★★★       ★★★★
SVRP                  ★           ★★         ★★         ★★★         ★★           ★★★★        ★★★
Rich VRP              ✗           ✗          ★          ★★★         ★★★          ★★★         ★★★★

★★★★★ = 最佳匹配   ★★★★ = 很好   ★★★ = 可用   ★★ = 勉强   ★ = 不推荐   ✗ = 不可用
```

**核心规律：**
1. **约束越多/越复杂 → 精确算法越差，启发式越强**
2. **动态/随机问题 → 精确算法根本不能用，必须RL/在线算法**
3. **大规模（>100）→ 精确算法超时，ALNS是工业标准**
4. **学术研究热点 → RL/GNN解VRP（但工业界尚未大规模采用）**

---

## 二、各算法详解

### 1. 精确算法（Exact Methods）

**代表：** Gurobi/CPLEX + MIP模型

**适用变种：** CVRP、VRPTW（<50客户）

**模型选择：**

| 模型 | 适用场景 | 优势 | 劣势 |
|------|----------|------|------|
| MTZ | 教学/小规模 | 约束少（O(n²)） | LP松弛弱，求解慢 |
| Dantzig-Fulkerson-Johnson (DFJ) | 中小规模 | 约束紧 | 约束指数级，需割平面 |
| Set Partitioning (SP) | 列生成基础 | LP松弛最强 | 需要列生成 |
| Flow-based (多商品流) | 理论分析 | 最紧的松弛 | 变量O(n³)，求解最慢 |

**局限性：**
- 规模 > 50 客户时，MTZ模型求解难
- DFJ需要branch-and-cut实现，工程量大
- 对VRPPDTW，配对约束使分支树深度翻倍
- Rich VRP根本不可能用精确算法（约束太多互相冲突）

**研究方向：**
- 更好的MIP formulation（tighter LP relaxation）
- branch-and-cut-and-price（BCP）集成
- 预处理+对称性破缺

---

### 2. 列生成（Column Generation）

**核心思想：** 把VRP拆成Master Problem（选择路径）+ Pricing Subproblem（找新路径）

**适用变种：**
- CVRP：Set Partitioning + 资源约束最短路径(RCSPP)
- VRPTW：同上，子问题是SPP with time windows
- VRPPDTW：**最佳匹配**，配对约束在子问题中处理
- HVRP：列生成处理异构车队
- 2E-VRP：两层分别列生成

**为什么对VRPPDTW特别好？**
- 配对约束在子问题（SPP）中处理比在主模型中处理简单得多
- 子问题可以用labeling algorithm高效求解
- 主问题只负责选择路径，约束少

**局限性：**
- 实现复杂度高（branch-and-price需要自定义分支规则）
- 子问题RCSPP是NP-hard，需要动态规划
- 对E-VRP（充电约束），子问题更难（状态空间多一个电量维度）
- 工业界很少直接用，更多和LNS混合

**研究方向：**
- 加速pricing（bidirectional labeling, ng-path）
- 稳定化技术（dual-optimal inequalities）
- 集成到commercial solver

**经典实现：**
- VRPSolver (Pessoa et al.)：开源BCP框架
- Google OR-Tools：有column generation模块

---

### 3. 局部搜索（Local Search / Neighborhood Search）

**代表：** 2-opt, 3-opt, Or-opt, relocate, exchange, swap

**邻域操作：**

| 操作 | 描述 | 复杂度 | 适用 |
|------|------|--------|------|
| 2-opt | 翻转路径中一段 | O(n²) | 所有VRP |
| 3-opt | 翻转/重排三段 | O(n³) | 小规模TSP/VRP |
| Or-opt | 移动连续k个客户到别处 | O(n²) | VRP常用 |
| Relocate | 移动单个客户到别的路径 | O(n²) | 多路径VRP |
| Exchange | 交换两个客户的位置 | O(n²) | 所有VRP |
| CROSS | 交换两段路径 | O(n²) | 带时间窗VRP |
| 2-opt* | 交换两条路径的后缀 | O(m²n²) | 多路径VRP |

**适用变种：** 所有静态VRP

**局限性：**
- 容易陷入局部最优
- 对VRPTW，可行性检查复杂（每次move要重新检查时间窗）
- 对VRPPDTW，移动后可能违反配对/顺序约束，需要修复机制
- 对2E-VRP，需要两层邻域操作协同

**研究方向：**
- 快速增量评估（don't look bits, static move descriptor）
- 并行邻域搜索
- GPU加速邻域评估

---

### 4. ALNS（Adaptive Large Neighborhood Search）

**核心思想：** 破坏（destroy）+ 修复（repair），自适应选择算子

**Destroy算子：**

| 算子 | 描述 | 适用场景 |
|------|------|----------|
| Random Removal | 随机移除k个客户 | 所有VRP |
| Worst Removal | 移除最差的k个客户（成本贡献最大） | CVRP/VRPTW |
| Shaw Removal | 移除"相似"的客户（距离近/时间窗近） | 带约束VRP |
| Cluster Removal | 移除一个簇 | MDVRP/2E-VRP |
| Proximity-based | 移除空间聚集的 | 所有 |

**Repair算子：**

| 算子 | 描述 | 适用场景 |
|------|------|----------|
| Basic Greedy | 贪心插入（最小增量成本） | 所有VRP |
| Regret-k | 选"如果现在不插以后代价最大"的 | VRPTW |
| Regret with noise | Regret-k + 随机噪声 | 避免过早收敛 |

**自适应机制：**
```
每个算子有权重w_i
每轮根据改进效果更新w_i：
    找到新最优 → +σ1
    找到更好解 → +σ2
    找到可接受解 → +σ3
权重用roulette wheel选择算子
```

**为什么ALNS是工业标准？**

| 变种 | 适合度 | 原因 |
|------|--------|------|
| CVRP | ★★★★★ | 标准实现已很强 |
| VRPTW | ★★★★★ | Shaw Removal + Regret-2效果最好 |
| VRPPDTW | ★★★★★ | 可以设计专门的destroy/repair考虑配对 |
| HVRP | ★★★★ | 需要额外算子考虑车型选择 |
| MDVRP | ★★★★ | 需要cluster removal处理仓库分配 |
| 2E-VRP | ★★★★ | 需要两层destroy/repair |
| E-VRP | ★★★★ | repair时考虑充电站插入 |
| Rich VRP | ★★★ | 需要设计大量定制化算子 |

**局限性：**
- 参数多（σ1,σ2,σ3, 反应因子, 段长度, 温度参数...）
- 调参需要经验
- 对Rich VRP，算子设计复杂
- 没有理论保证（纯启发式）

**研究方向：**
- 自动参数调优（hyperparameter optimization）
- 机器学习辅助算子选择（替代roulette wheel）
- 与精确方法混合（ALNS + MIP）

**关键论文：**
- Ropke & Pisinger (2006)：ALNS开山之作（VRPPDTW）
- Pisinger & Ropke (2007)：统一框架（CVRP+VRPTW）

---

### 5. 遗传算法 / 进化算法（GA / EA）

**编码方式：**

| 编码 | 描述 | 适用 |
|------|------|------|
| 排列编码 | [客户序列]，split算法分路径 | CVRP/VRPTW |
| 路径编码 | 每条路径是一个个体 | 小规模VRP |
| 集合编码 | 每个个体是客户分组 | MDVRP |

**交叉算子：**
- OX (Order Crossover)
- PMX (Partially Matched Crossover)
- ERX (Edge Recombination)
- Split-based crossover（先合并再split）

**变异算子：**
- Swap, Insert, Inverse
- Route addition/deletion（HVRP/MDVRP）

**适用变种：**

| 变种 | 适合度 | 备注 |
|------|--------|------|
| CVRP | ★★★ | 不如ALNS |
| VRPTW | ★★★ | 时间窗处理复杂 |
| MDVRP | ★★★★ | 编码天然适合多仓库分配 |
| HVRP | ★★★ | 需要额外编码车型 |
| LRP | ★★★★ | 选址+路径可以分开编码 |
| DVRP | ★★★ | 可以增量更新种群 |

**局限性：**
- 收敛慢
- 对VRPTW/VRPPDTW，交叉后需要大量修复
- 种群维护成本高
- 实际效果不如ALNS

**研究方向：**
- 混合GA+局部搜索（memetic algorithm）
- 多目标优化（NSGA-II for MOVRP）
- 并行进化算法

---

### 6. 强化学习 / 图神经网络（RL / GNN for VRP）

**核心思路：** 用神经网络学习"构造解"或"改进解"的策略

**两种范式：**

**范式1：Constructive（构造式）**
```
从空解开始，网络依次选择下一个客户
类似TSP的pointer network / attention model
```

**范式2：Improvement（改进式）**
```
从一个初始解开始，网络学习选择哪个neighborhood操作
类似RL控制局部搜索
```

**主流方法：**

| 方法 | 代表论文 | 规模 | 效果 |
|------|----------|------|------|
| Pointer Network | Vinyals et al. 2015 | <50 | 不如启发式 |
| Attention Model | Kool et al. 2019 | <100 | 接近ALNS |
| POMO | Kwon et al. 2020 | <100 | 接近ALNS |
| RL for LNS | Hottung et al. 2022 | <500 | 有竞争力 |
| GNN + LS | Drakulic et al. 2019 | <100 | 不如ALNS |
| DRL for DVRP | Belling et al. 2022 | <50 | 动态场景有优势 |

**适用变种分析：**

| 变种 | RL适合度 | 原因 |
|------|----------|------|
| CVRP | ★★★ | 研究最充分，但不如ALNS |
| VRPTW | ★★ | 时间窗编码复杂 |
| DVRP | ★★★★★ | **动态场景是RL天然优势** |
| SVRP | ★★★★ | **随机场景RL可以学习分布** |
| Rich VRP | ★★★ | 理论上可以，但训练数据难获取 |
| 其他 | ★★ | 约束太复杂，RL难以学习 |

**局限性（非常重要）：**
1. **规模限制：** 训练时50个客户，推理到100个效果骤降（generalization差）
2. **训练成本：** 训练需要几天到几周GPU时间
3. **可行性：** 对VRPTW/VRPPDTW，网络输出可能产生不可行解，需要修复
4. **工业界采用：** 目前几乎没有工业部署案例（不可靠性+不可解释性）
5. **基准问题：** 随机生成数据训练，对真实数据泛化差

**研究方向（学术热点）：**
- 规模泛化（train on 50, solve 500+）
- 跨问题泛化（train on CVRP, solve VRPTW）
- RL + 精确方法混合
- 真实数据泛化
- 多目标RL

**我的判断：** RL解VRP是学术热点，但工业界至少5-10年内不会替代ALNS

---

### 7. 混合方法（Hybrid Methods）

**当前工业界最强方案：**

**B&C + LNS：**
```
用branch-and-cut保证下界
用LNS找好的上界
交替进行
```

**Column Generation + ALNS：**
```
列生成提供好的路径候选
ALNS在候选路径中搜索
```

**RL + LNS：**
```
RL选择destroy/repair算子（替代自适应权重）
LNS负责搜索
```

**Exact + Heuristic：**
```
精确算法解小规模子问题
启发式组合
```

---

## 三、各变种最推荐的算法

### CVRP / VRPTW（经典问题）

| 规模 | 推荐算法 | 理由 |
|------|----------|------|
| <50 | Gurobi (MTZ/DFJ) | 求最优 |
| 50-500 | ALNS | 工业标准，效果好 |
| 500-1000 | ALNS + 并行 | 还能保持好质量 |
| 1000+ | Constructive + LS + 分区 | 牺牲质量换速度 |

**最佳实践：** Google OR-Tools（Routing library）= local search + guided local search

### VRPPDTW（配对约束）

| 规模 | 推荐算法 |
|------|----------|
| <30对 | Gurobi + 配对约束 |
| 30-100对 | **Branch-and-Price**（理论最强） |
| 100+对 | **ALNS**（Ropke & Pisinger原版实现） |

**为什么BCP对VRPPDTW最强：**
- 子问题是SPP with time windows + pickup&delivery
- labeling algorithm天然处理配对约束
- 主问题只负责选路径，干净

**为什么ALNS也很强：**
- Shaw Removal专门考虑配对
- Repair时保证配对约束不被破坏
- Ropke & Pisinger (2006) 就是用VRPPDTW做实验

### HVRP（异构车队）

| 规模 | 推荐算法 |
|------|----------|
| <50 | Gurobi + 车型变量 |
| 50-200 | ALNS + 车型选择destroy |
| 200+ | 两阶段：先选车型，再优化路径 |

**难点：** 车型选择和路径分配互相影响

### MDVRP（多仓库）

| 规模 | 推荐算法 |
|------|----------|
| <50 | Gurobi + 仓库分配变量 |
| 50-200 | ALNS + cluster removal |
| 200+ | 两阶段：先分配客户到仓库，再解每个仓库的VRP |

**关键技巧：** 客户分配可以用贪婪/聚类算法预处理

### 2E-VRP（两层）

| 规模 | 推荐算法 |
|------|----------|
| <20 | Gurobi（两层变量） |
| 20-100 | ALNS + 两层destroy/repair |
| 100+ | 分解：先优化第二层，再优化第一层，迭代 |

### E-VRP（电动车）

| 规模 | 推荐算法 |
|------|----------|
| <30 | Gurobi + 电量约束 |
| 30-100 | ALNS + 充电站插入 |
| 100+ | 两阶段：先解VRPTW，再插入充电站 |

**关键技术：** 贪心充电站插入策略 + 局部搜索优化

### DVRP（动态）

| 场景 | 推荐算法 |
|------|----------|
| 实时响应 <1s | 贪婪 + 局部改进 |
| 实时响应 1-10s | ALNS（短run） |
| 实时响应 10-60s | **RL**（最佳选择） |
| 离线评估 | 各种算法对比 |

**为什么DVRP是RL的最佳应用场景：**
- RL可以学习"决策策略"而不是"构造解"
- 可以实时推理
- 能处理不确定性

### SVRP（随机）

| 方法 | 适用 |
|------|------|
| 机会约束 + 采样 | 分布已知 |
| 鲁棒优化 | 只知道范围 |
| RL | **学习分布**（最有前景） |
| 场景法 | 多场景平均 |

---

## 四、各变种的局限性与开放问题

### CVRP / VRPTW

**局限性：**
- 500+客户，ALNS需要数小时
- 时间窗太紧时，可行解都难找

**开放问题：**
- 更好的预处理（哪些客户不可能在同一条路径？）
- 并行/分布式ALNS

### VRPPDTW

**局限性：**
- 配对约束使问题难度指数增长
- 100+对订单，精确算法完全无望

**开放问题：**
- 如何处理soft pairing（允许换车但有惩罚）
- 动态PD（订单实时到达）

### HVRP

**局限性：**
- 车型组合爆炸

**开放问题：**
- 如何同时优化"购买多少车"和"怎么调度"

### MDVRP

**局限性：**
- 仓库选择和客户分配耦合

**开放问题：**
- 仓库容量也是决策变量
- 客户可以多次访问不同仓库（split delivery + MD）

### 2E-VRP

**局限性：**
- 两层优化互相影响，难以解耦

**开放问题：**
- 三层及以上
- 中转站也可以移动（mobile depot）

### E-VRP

**局限性：**
- 充电时间不确定
- 电池衰减

**开放问题：**
- 快速换电 vs 充电
- 光伏充电站

### DVRP

**局限性：**
- 预测未来很难
- 重规划成本高

**开放问题：**
- **预测+优化集成**（predict-then-optimize）
- 在线学习（边做边学）

### SVRP

**局限性：**
- 分布假设强
- 鲁棒优化太保守

**开放问题：**
- 数据驱动的鲁棒优化
- 分布鲁棒优化（DRO）

---

## 五、工业界实践

### 当前工业界用什么？

| 公司/场景 | 算法 | 规模 | 响应时间 |
|-----------|------|------|----------|
| 快递公司（顺丰/京东） | ALNS + 规则 | 10000+ | 夜间批量 |
| 外卖（美团/饿了么） | 贪婪 + 局部搜索 | 实时 | <1s |
| 网约车（滴滴/Uber） | **RL** + 贪婪 | 实时 | <1s |
| 零售配送 | OR-Tools (LS) | 100-500 | 分钟级 |
| 垃圾回收 | Gurobi + 启发式 | 50-200 | 小时级 |

### 工业界 vs 学术界的差距

| 维度 | 学术界 | 工业界 |
|------|--------|--------|
| 关注点 | 最优解质量 | 求解速度 + 可解释性 |
| 数据 | 随机生成 | 真实数据（有噪声/缺失） |
| 评估 | 基准数据集 | 业务指标（准时率/成本） |
| 方法 | RL/GNN热门 | ALNS/规则为主 |
| 约束 | 简化 | 现实全部约束 |

### 给学习者的建议

**如果目标是学术：**
1. 学好ALNS（基础）
2. 学好Column Generation（理论）
3. 学RL/GNN（热点）
4. 发论文方向：RL for DVRP, BCP for new variants

**如果目标是工业：**
1. 学好OR-Tools（Google开源，最常用）
2. 学好ALNS实现（工业标准）
3. 学会处理真实数据
4. 学会和业务沟通（什么约束真正重要）

---

## 六、学习路径（算法向）

```
Phase 1：基础算法（2-3周）
    ├── 实现2-opt / 3-opt / relocate / exchange
    ├── 实现贪心构造解
    └── 在CVRP上测试

Phase 2：ALNS（3-4周）
    ├── 实现destroy/repair框架
    ├── 实现4种destroy + 3种repair
    ├── 实现自适应权重机制
    └── 在VRPTW/VRPPDTW上测试

Phase 3：列生成 / Branch-and-Price（4-6周）
    ├── 实现Master Problem（Set Partitioning）
    ├── 实现Pricing Subproblem（labeling algorithm）
    ├── 实现branch-and-price框架
    └── 在VRPPDTW上测试

Phase 4：方向选择
    ├── 学术：RL for VRP + GNN
    └── 工业：OR-Tools + 真实数据
```
