# 每日学习记录

## 学习原则
1. **先看代码 → 理解逻辑 → 自己手写 → 对比差异**
2. **每个知识点都要问：真实项目怎么用？**
3. **代码必须能跑，不写伪代码**

---

## Day 01 - 2025-05-25
**主题：Python工程化基础 + 运筹学代码入门**

### 学习内容
- [x] Python项目工程化结构
- [x] pyproject.toml 与依赖管理
- [x] 运筹学：用PuLP求解线性规划
- [x] `__init__.py` 的作用

### 今日代码
- `00_PythonEngineering/day01/` - 工程化示例
- `05_OperationsResearch/day01/` - PuLP线性规划

### 今日收获

**1. Python工程化核心概念（以前不懂的，今天搞懂了）**

| 概念 | 是什么 | 一句话总结 |
|------|--------|-----------|
| `__init__.py` | 让文件夹变成Python包 | 包的"门面"，控制对外API |
| `pyproject.toml` | 项目身份证+购物清单 | 一个文件管依赖+工具配置 |
| `pip install -e ".[dl]"` | 可编辑安装+可选依赖 | `-e`=改代码立即生效，`[dl]`=按需装 |
| `.venv` | 虚拟环境 | 每个项目独立环境，互不干扰 |
| `.gitignore` | 告诉Git别跟踪哪些文件 | 只提交人写的代码，不提交自动生成/敏感文件 |
| 函数类型注解 `def f(x: str) -> int:` | 标明参数类型和返回值类型 | 不影响运行，但让别人知道怎么用，IDE能自动补全和报错 |

**2. `__init__.py` 的作用**
- 没有它，文件夹不是Python包，无法import
- 它是包的"门面"，决定外面能方便地拿到什么
- `from .config import SolverConfig` → 把子模块的东西提到包层级，外面可以 `from day01 import SolverConfig` 而不用写 `from day01.config import SolverConfig`
- `__all__` 控制公开API，`from day01 import *` 只会导入 `__all__` 里列出的东西
- 真实项目意义：内部实现随便改，公开接口不变，用你代码的人不受影响

**3. logging 模块（Python自带，替代 print）**

核心概念：Logger / Handler / Formatter

| 组件 | 比喻 | 作用 |
|------|------|------|
| Logger | 打电话的人 | 决定"要不要输出"（按级别过滤） |
| Handler | 电话线路 | 决定"输出到哪"（控制台/文件/邮件） |
| Formatter | 通话内容格式 | 决定"输出格式"（时间、级别、消息） |

**5个日志级别（从小到大）**：

| 级别 | 数值 | 什么时候用 |
|------|------|-----------|
| `logging.DEBUG` | 10 | 调试时用，输出变量值 |
| `logging.INFO` | 20 | 正常流程记录 |
| `logging.WARNING` | 30 | 警告，程序还能跑但可能有问题 |
| `logging.ERROR` | 40 | 报错了 |
| `logging.CRITICAL` | 50 | 严重错误 |

**setLevel 的作用**：控制"什么级别以上才显示"
```python
logger.setLevel(logging.WARNING)
logger.debug("x")    # 不显示（10 < 30）
logger.info("x")     # 不显示（20 < 30）
logger.warning("x")  # 显示（30 >= 30）
logger.error("x")    # 显示（40 >= 30）
```

**Formatter 的占位符语法**：
- `%(asctime)s` → 当前时间
- `%(name)s` → Logger的名字
- `%(levelname)s` → 日志级别
- `%(message)s` → 你写的消息

```python
formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
# 输出: 2025-05-25 20:10:00 | INFO | 这是一条日志
```

**常用方法**：`logging.debug()` / `logging.info()` / `logging.warning()` / `logging.error()` / `logging.exception()`（自动打印异常堆栈）

**4. Python工程化三习惯**
- 配置管理：用 `dataclass` 集中管理参数，不硬编码
- 日志记录：用 `logging` 替代 `print`，有级别控制
- 模块分离：不同功能放不同文件，`__init__.py` 控制对外接口

**5. PuLP 库详解**

PuLP = Python优化建模库，用Python代码把数学模型"翻译"给求解器

**建模流程**：
1. `LpProblem(名字, LpMaximize/LpMinimize)` → 创建问题
2. `LpVariable(名字, lowBound, cat=LpInteger/LpContinuous)` → 定义变量
3. `prob += 表达式, "名字"` → 加目标函数
4. `prob += 表达式 <= 值, "名字"` → 加约束
5. `prob.solve(求解器)` → 求解
6. `pulp.LpStatus[prob.status]` → 查状态
7. `变量.varValue` → 取变量值，`pulp.value(prob.objective)` → 取目标值

**`prob += 表达式, "名字"` 语法**：PuLP重载了 `+=`，逗号前面是数学表达式，后面是给这个目标/约束取的名字（方便调试）

**求解结果处理**：
- `prob.status == LpStatusOptimal` → 找到最优解
- `A.varValue` → 变量A的值
- `pulp.value(prob.objective)` → 目标函数的值
- 无解时返回 `{"status": "Infeasible", "profit": None}`

**6. 求解器（Solver）**

| 求解器 | 特点 | 价格 |
|--------|------|------|
| CBC | PuLP自带，开源免费 | 免费 |
| Gurobi | 最快最强，工业级 | 收费（有学术版） |
| CPLEX | IBM出品，很强 | 收费 |

- CBC = Coin-or Branch and Cut，开源求解器，底层用单纯形法+分支定界法
- Gurobi 有原生Python接口 `gurobipy`，也可以通过PuLP调用
- `msg=0` 不打印求解过程，`msg=1` 打印详细过程
- 本机检测结果：Gurobi可用，CPLEX不可用，CBC可用

**7. `@dataclass` 和 `**kwargs`**
- `@dataclass` 装饰器：自动生成 `__init__`、`__repr__`、`__eq__`，省代码
- `**kwargs`：接收任意关键字参数，打包成字典
- `func(**dict)`：把字典拆开传给函数

**8. 求解结果**
- A=45.71, B=8.57, 利润=2085.71
- 练习：机器容量100→80利润降为1771.43；B利润30→50利润升为2257.14

### 疑问
> （暂无）

---

## Day 04 - 2025-05-28
**主题：SQL CTE + 运筹学TSP + 深度学习Pipeline**

### 学习内容
- [x] SQL CTE：WITH ... AS 语法
- [x] SQL 连续活跃用户 / 留存率 / Top-N
- [x] 运筹学 TSP：MTZ子环路消除
- [x] 深度学习：工程化MNIST训练Pipeline
- [x] SQLAlchemy 详解

### 今日代码
- `01_SQL/day04/cte_and_business_queries.py` - CTE+业务查询
- `05_OperationsResearch/day04/tsp_gurobi.py` - TSP旅行商问题
- `02_DeepLearning/day04/mnist_pipeline.py` - CNN训练Pipeline

### 今日收获

**1. SQL CTE (Common Table Expression)**

CTE语法：`WITH 名字 AS (SELECT ...) SELECT ... FROM 名字`
- 给子查询取名字，代码更清晰
- 多个CTE用逗号分隔，后面的可以引用前面的
- 对比子查询写法：子查询嵌套在FROM里很难读

经典业务查询：
- 连续活跃用户：日期 - ROW_NUMBER() = 连续分组键
- 留存率：首次日期 + 日期差 + 条件计数
- Top-N：ROW_NUMBER() + PARTITION BY + WHERE rn <= N

**2. 运筹学 TSP（旅行商问题）**

MTZ子环路消除：`u_i - u_j + N*x_ij <= N-1`
- 没有这个约束，解可能出现多个小环路
- u是辅助变量，表示城市访问顺序
- 8个城市：北京→南京→上海→杭州→武汉→广州→成都→西安→北京

**3. 深度学习工程化训练Pipeline**

模块化结构：配置管理 → 数据加载 → 模型定义 → 训练器 → 入口
- `model.train()` / `model.eval()` 切换模式（影响Dropout/BatchNorm）
- `@torch.no_grad()` 评估时不计算梯度
- 只保存验证集最优模型
- 保存optimizer状态（恢复训练需要动量信息）
- 结果：5个epoch，测试集准确率99.23%

**4. SQLAlchemy 详解**

SQLAlchemy = Python连接数据库的"万能翻译器"
- 换数据库只改连接字符串，代码不用改
- 两层：Core（直接写SQL）和 ORM（表→类）

核心概念：
| 方法 | 作用 | 一句话 |
|------|------|--------|
| `create_engine()` | 创建引擎 | 连接数据库的入口，含连接池 |
| `engine.connect()` | 获取连接 | 和数据库建立通信 |
| `text()` | 包装SQL | 防止SQL注入，2.0后必须用 |
| `conn.execute()` | 执行SQL | 发送SQL给数据库 |
| `conn.commit()` | 提交事务 | 数据才真正写入 |
| `with` 语句 | 自动关闭连接 | 防止连接泄漏 |

连接字符串格式：`数据库+驱动://用户名:密码@主机:端口/数据库名`

### 疑问
> （暂无）

---

## Day 05 - 2025-05-29
**主题：RL Q-Learning + LLM Function Calling + SQL索引**

### 学习内容
- [x] RL Q-Learning算法 + ε-greedy策略
- [x] LLM 多轮对话 + Function Calling
- [x] SQL 查询优化 + 索引

### 今日代码
- `03_ReinforcementLearning/day05/q_learning.py` - Q-Learning
- `04_LLM_MultiAgent/day05/function_calling.py` - Function Calling
- `01_SQL/day05/query_optimization.py` - 索引优化

### 今日收获

**1. RL Q-Learning**

核心公式：`Q(s,a) += α * [r + γ * max Q(s',a') - Q(s,a)]`

关键组件：
- Q表：记录每个(状态,动作)的价值
- ε-greedy：平衡探索（试新动作）和利用（选已知最优）
- 探索率衰减：初期多探索，后期多利用
- 状态离散化：连续状态分桶→离散key

效果对比：随机策略~21步 vs 启发式~39步 vs **Q-Learning~64步**

**2. LLM Function Calling**

完整流程：
1. 定义工具：name + description + parameters schema
2. LLM分析用户问题，决定调哪个工具
3. 执行工具，拿到结果
4. 结果返回LLM，LLM继续回答
5. 循环直到LLM给出最终回答

对话管理器：维护消息列表 + token裁剪 + tool result注入
这就是Multi-Agent的基础！一个Agent = LLM + 一组工具

**3. SQL 索引优化**

索引 = 数据库的"目录"
- 无索引查询 14.1ms → 有索引查询 3.4ms（**4.2x加速**）
- EXPLAIN QUERY PLAN 查看执行计划：SCAN TABLE（慢） vs SEARCH TABLE USING INDEX（快）
- 复合索引最左前缀原则：INDEX(A,B) 能加速 WHERE A=? 和 WHERE A=? AND B=?，不能加速 WHERE B=?

### 疑问
> （暂无）

---

## Day 06 - 2025-05-26
**主题：VRPTW（带时间窗的车辆路径问题）**

### 学习内容
- [x] VRPTW建模与求解（Gurobi原生接口）
- [x] 6类约束：服务约束、流平衡、容量、时间窗、时间连续性、MTZ子环路消除
- [x] 时间窗可行性分析与调试

### 今日代码
- `05_OperationsResearch/day06/vrptw_gurobi.py` - VRPTW求解

### 今日收获

**1. VRPTW问题定义**

VRPTW = Vehicle Routing Problem with Time Windows
- 1个仓库，N个客户，K辆车
- 每个客户有需求量和时间窗 [ready, due]
- 每辆车有容量限制
- 目标：最小化总行驶距离

**2. 三种决策变量**

| 变量 | 类型 | 含义 |
|------|------|------|
| x_ijk | 0-1 | 车辆k是否走i→j |
| u_ik | 连续 | MTZ辅助变量，记录访问顺序 |
| t_ik | 连续 | 车辆k到达节点i的时间 |

**3. 六类约束详解**

| 约束 | 公式 | 含义 |
|------|------|------|
| 服务约束 | Σ_k Σ_i x[i,j,k] = 1 | 每个客户恰好被一辆车服务 |
| 流平衡 | 进入h = 离开h | 进入客户后必须离开 |
| 容量约束 | Σ demand[i] * x[i,j,k] ≤ capacity | 车载不能超过容量 |
| 时间窗 | ready[i] ≤ t[i,k] ≤ due[i] | 必须在时间窗内到达 |
| 时间连续性 | t[j] ≥ t[i] + service[i] + travel[i,j] - M(1-x[i,j]) | 到达j的时间 = 到达i + 服务 + 路程（大M法）|
| MTZ消除 | u[i] - u[j] + n*x[i,j] ≤ n-1 | 防止子环路 |

**4. 大M法（Big-M）**

时间连续性约束中：如果x[i,j]=1（走了这条路），约束生效；如果x[i,j]=0，右边变成M使得约束自动满足
- M必须足够大但不能太大（数值稳定性问题）
- 这里M取最大时间窗上限

**5. 时间窗可行性调试**

核心教训：时间窗设置必须考虑实际行驶时间
- 仓库到客户距离约15-19单位，如果时间窗只有8-13，根本到不了
- 修复：引入speed参数，travel_time = distance / speed
- 根据实际行驶时间计算合理的时间窗：ready = travel_0j - 5, due = travel_0j + 10
- Gurobi状态=3(INFEASIBLE)说明约束冲突，要检查是否可行

**6. 求解结果**

5客户、3辆车：
- 车辆1: 0 → 5 → 4 → 0，距离=38.0，载重=55
- 车辆2: 0 → 3 → 2 → 1 → 0，距离=38.4，载重=45
- 车辆3未使用（3辆只需2辆）
- 总行驶距离: 76.4

**7. VRP变体扩展（改约束/目标即可）**

| 变体 | 修改内容 |
|------|----------|
| 软时间窗 | 时间窗约束改为软约束，目标函数加惩罚项 |
| 多仓库 | 增加仓库维度，x_ijk → x_iwk |
| 异构车队 | 每辆车容量不同 capacity[k] |
| 取送货混合 | demand可正可负 |
| 动态VRP | 客户随时间出现，滚动优化 |
| 绿色VRP | 目标函数加碳排放项 |

### 疑问
> （暂无）

---

## Day 02 - 2025-05-26
**主题：Gurobi原生接口 + 运筹学整数规划**

### 学习内容
- [x] Gurobi原生接口建模（对比PuLP）
- [x] 整数规划：0-1变量选址问题
- [x] 真实项目中的运筹学工程化

### 今日代码
- `05_OperationsResearch/day02/gurobi_vs_pulp.py` - Gurobi vs PuLP对比
- `05_OperationsResearch/day02/facility_location.py` - 选址问题
- `05_OperationsResearch/day02/modular_facility.py` - 模块化选址

### 今日收获

**1. Gurobi vs PuLP 写法对比**

| 步骤 | PuLP | Gurobi |
|------|------|--------|
| 创建问题 | `LpProblem("name", LpMaximize)` | `gp.Model("name")` |
| 定义变量 | `LpVariable("A", lowBound=10)` | `model.addVar(lb=10, name="A")` |
| 0-1变量 | `LpVariable("y", cat=LpBinary)` | `model.addVar(vtype=GRB.BINARY)` |
| 目标函数 | `prob += 40*A+30*B, "profit"` | `model.setObjective(40*A+30*B, GRB.MAXIMIZE)` |
| 约束 | `prob += 2*A+B<=100, "c1"` | `model.addConstr(2*A+B<=100, name="c1")` |
| 求解 | `prob.solve()` | `model.optimize()` |
| 取变量值 | `A.varValue` | `A.X` |
| 取目标值 | `pulp.value(prob.objective)` | `model.ObjVal` |
| 需要update | 不需要 | **需要 `model.update()`** |

**2. 0-1选址问题**
- `GRB.BINARY` = 0-1变量（选/不选）
- `gp.quicksum()` = Gurobi求和，比Python sum高效
- `addVars()` = 批量创建变量
- 结果：只开W3仓库，总成本167

**3. `field(default_factory=...)`**
- dataclass里用list/dict做默认值时必须用field
- 避免所有实例共享同一个可变对象
- `field(default_factory=lambda: ["W1", "W2"])` 每次创建新实例时生成新列表

**4. 运筹学工程化四层结构**
- 数据层 → 模型层 → 求解层 → 入口
- 改数据不用改模型，换求解器不用改模型

### 疑问
> （暂无）

---

## Day 03 - 2025-05-27
**主题：SQL窗口函数 + 强化学习入门**

### 学习内容
- [x] SQL窗口函数 OVER / PARTITION BY / ORDER BY
- [x] SQL排名函数 ROW_NUMBER / RANK / DENSE_RANK
- [x] SQL偏移函数 LAG / LEAD
- [x] 强化学习：Gymnasium环境交互
- [x] 强化学习：随机策略 vs 启发式策略
- [x] Python工程化：异常处理 + 自定义异常
- [x] 深度学习：PyTorch Tensor + autograd + 训练循环
- [x] LLM Multi-Agent：API调用入门 + 三种角色

### 今日代码
- `01_SQL/day03/window_functions.py` - 窗口函数8个示例
- `03_ReinforcementLearning/day03/cartpole_basics.py` - CartPole环境交互
- `00_PythonEngineering/day03/exception_handling.py` - 异常处理
- `02_DeepLearning/day03/pytorch_basics.py` - PyTorch基础
- `04_LLM_MultiAgent/day03/llm_api_basics.py` - LLM API调用

### 今日收获

**1. SQL窗口函数**

核心语法：
```sql
函数名() OVER(
    PARTITION BY 分组字段   -- 可选，类似GROUP BY但不减少行数
    ORDER BY 排序字段        -- 可选，排序后计算
)
```

GROUP BY vs 窗口函数：
- GROUP BY：多行变一行（聚合后行数减少）
- 窗口函数：行数不变，每行旁边多一列聚合结果

常用窗口函数：
- 聚合类：SUM / AVG / COUNT / MAX / MIN
- 排名类：ROW_NUMBER / RANK / DENSE_RANK
- 偏移类：LAG(列, n) / LEAD(列, n)
- 取值类：FIRST_VALUE / LAST_VALUE

**2. 强化学习基本循环**

```
观察状态 → 选动作 → 执行 → 得到奖励 + 新状态 → 重复
```

核心概念：
- Agent（智能体）：做决策的
- Environment（环境）：Agent所在的世界
- State（状态）：Agent看到的环境信息
- Action（动作）：Agent做的操作
- Reward（奖励）：环境给的反馈
- Policy（策略）：根据状态决定动作的规则

CartPole环境：
- 观察：[小车位置, 小车速度, 杆角度, 杆角速度]
- 动作：0=向左推, 1=向右推
- 目标：让杆子不倒，坚持越久奖励越高

**3. 策略的重要性**
- 随机策略：平均21.4步
- 启发式策略（杆往哪倒就往哪推）：平均38.6步
- 启发式 > 随机 → 策略很重要
- 但启发式也不是最优 → 需要RL算法学习最优策略

**4. Python工程化：异常处理**

try/except/finally 结构：
- try：可能出错的代码
- except SpecificError：处理特定错误
- finally：无论如何都执行（清理资源）

自定义异常：
```python
class SolverError(Exception):
    def __init__(self, message, detail=None):
        self.detail = detail
        super().__init__(message)
```

原则：不要裸except、自定义异常让错误更清晰、用logging记录错误

**5. 深度学习：PyTorch基础**

Tensor = 多维数组（类似numpy，但能GPU+自动求导）

autograd 自动求导：
```python
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 3*x + 1
y.backward()
print(x.grad)  # dy/dx = 2x+3 = 7.0
```

训练循环5步（顺序不能乱）：
1. 前向传播 `y_pred = model(X)`
2. 计算损失 `loss = loss_fn(y_pred, y)`
3. 清零梯度 `optimizer.zero_grad()`
4. 反向传播 `loss.backward()`
5. 更新参数 `optimizer.step()`

线性回归实验：训练200轮后 weight=2.96, bias=2.01（接近真实值3.0和2.0）

**6. LLM Multi-Agent：API调用**

三种消息角色：
- system：设定模型角色和行为规则
- user：用户的问题
- assistant：模型的历史回答（多轮对话）

temperature：0=确定性，1=创造性

工程化要点：
- API Key从环境变量读取，不硬编码
- 有异常处理（网络超时、额度用完）
- 有日志记录
- Prompt用模板变量

### 疑问
> （暂无）
