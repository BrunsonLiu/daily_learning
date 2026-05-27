"""
Day07 - 运筹学精确算法：列生成（Column Generation）求解VRPTW

=== 数学基础 ===

1. MTZ模型（Day06）的LP松弛下界很弱
   原因：u_ik松弛为连续变量后，子环路消除约束几乎不起作用

2. Set Partitioning (SP) 模型：
   min  Σ_r c_r · λ_r                          (最小化总路径成本)
   s.t. Σ_{r: i∈r} λ_r = 1   ∀i ∈ customers   (每个客户恰好被一条路径服务)
        λ_r ∈ {0,1}            ∀r ∈ Ω           (选或不选路径r)

   λ_r: 是否选择路径r
   c_r: 路径r的行驶距离
   Ω:  所有可行路径的集合（指数级数量，无法全部枚举）

3. 列生成思路：
   - 只维护一小部分路径 Ω' ⊂ Ω（Restricted Master Problem, RMP）
   - 求解RMP的LP松弛 → 得到对偶变量 π_i
   - Pricing子问题：找 reduced cost < 0 的新路径加入RMP
   - 没有负reduced cost路径时，LP松弛最优

4. Reduced cost推导：
   路径r的reduced cost: c̄_r = c_r - Σ_{i∈r} π_i
   等价于：在图上找最短路径，边(i→j)权重 = dist[i][j] - π_j (j为客户时)
   约束：容量、时间窗、elementarity（不重复访问客户）

5. Pricing子问题 = ESPPRC → Labeling Algorithm求解
"""

from collections import defaultdict
from dataclasses import dataclass, field
import logging
import math

import gurobipy as gp
from gurobipy import GRB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("or_day07_cg")


@dataclass
class VRPTWData:
    n_customers: int = 5
    demands: list[int] = field(default_factory=lambda: [0, 10, 20, 15, 25, 30])
    service_time: list[float] = field(default_factory=lambda: [0, 2, 3, 2, 3, 2])
    capacity: int = 60
    n_vehicles: int = 3
    speed: float = 2.0
    coordinates: dict[int, tuple[float, float]] = field(default_factory=lambda: {
        0: (40, 50), 1: (45, 68), 2: (42, 66), 3: (42, 65), 4: (40, 69), 5: (40, 66),
    })

    def __post_init__(self):
        self.n = self.n_customers + 1
        self.dist = {}
        self.travel_time = {}
        for i in range(self.n):
            self.dist[i] = {}
            self.travel_time[i] = {}
            for j in range(self.n):
                xi, yi = self.coordinates[i]
                xj, yj = self.coordinates[j]
                d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
                self.dist[i][j] = d
                self.travel_time[i][j] = d / self.speed

        self.ready_time = [0] * self.n
        self.due_time = [0] * self.n
        for j in range(1, self.n):
            travel_0j = self.travel_time[0][j]
            self.ready_time[j] = max(0, travel_0j - 5)
            self.due_time[j] = travel_0j + 10
        self.ready_time[0] = 0
        self.due_time[0] = max(self.due_time) + 20


class Label:
    """标签：部分路径的状态

    数学对应：动态规划中的"状态"
    四个资源维度：reduced cost, time, load, visited set
    """
    __slots__ = ['node', 'cost', 'time', 'load', 'visited', 'path', 'dominated', 'is_complete']

    def __init__(self, node, cost, time, load, visited, path, is_complete=False):
        self.node = node
        self.cost = cost
        self.time = time
        self.load = load
        self.visited = visited
        self.path = path
        self.dominated = False
        self.is_complete = is_complete


def extend_label(label: Label, j: int, data: VRPTWData, duals: dict) -> Label | None:
    """从label扩展到节点j

    转移代价 = dist[i][j] - π_j (j为客户时减去对偶值)
    可行性：elementarity + 容量 + 时间窗
    """
    i = label.node

    if j != 0 and j in label.visited:
        return None

    new_load = label.load + data.demands[j]
    if new_load > data.capacity:
        return None

    arrival_at_j = label.time + data.service_time[i] + data.travel_time[i][j]
    arrival_at_j = max(arrival_at_j, data.ready_time[j])
    if arrival_at_j > data.due_time[j]:
        return None

    edge_cost = data.dist[i][j] - duals.get(j, 0)
    new_cost = label.cost + edge_cost
    new_visited = label.visited | {j} if j != 0 else label.visited
    new_path = label.path + [j]
    is_complete = (j == 0)

    return Label(j, new_cost, arrival_at_j, new_load, new_visited, new_path, is_complete)


def dominates(l1: Label, l2: Label) -> bool:
    """l1支配l2 ⟺ l1在所有维度都不差于l2，且至少一个严格更好

    完整路径和非完整路径不互相支配（不同阶段）
    """
    if l1.node != l2.node:
        return False
    if l1.is_complete != l2.is_complete:
        return False

    if l1.cost > l2.cost + 1e-9:
        return False
    if l1.time > l2.time + 1e-9:
        return False
    if l1.load > l2.load + 1e-9:
        return False
    if not l1.visited <= l2.visited:
        return False

    return (l1.cost < l2.cost - 1e-9 or
            l1.time < l2.time - 1e-9 or
            l1.load < l2.load - 1e-9 or
            l1.visited < l2.visited)


def solve_pricing(data: VRPTWData, duals: dict) -> list[Label]:
    """Labeling Algorithm求解ESPPRC（Pricing子问题）

    返回所有reduced cost < 0的完整路径
    """
    labels_at = {i: [] for i in range(data.n)}
    initial = Label(0, 0.0, 0.0, 0, frozenset(), [0])
    labels_at[0].append(initial)
    unprocessed = [initial]

    while unprocessed:
        label = unprocessed.pop(0)

        if label.dominated:
            continue
        if label.is_complete:
            continue

        for j in range(data.n):
            if j == label.node:
                continue

            new_label = extend_label(label, j, data, duals)
            if new_label is None:
                continue

            is_dominated = False
            for existing in labels_at[new_label.node]:
                if dominates(existing, new_label):
                    is_dominated = True
                    break
            if is_dominated:
                continue

            for existing in labels_at[new_label.node]:
                if dominates(new_label, existing):
                    existing.dominated = True

            labels_at[new_label.node] = [
                l for l in labels_at[new_label.node] if not l.dominated
            ]

            labels_at[new_label.node].append(new_label)
            unprocessed.append(new_label)

    negative_labels = []
    for label in labels_at[0]:
        if label.is_complete and label.cost < -1e-6:
            negative_labels.append(label)

    negative_labels.sort(key=lambda l: l.cost)
    logger.info("  Pricing: 找到 %d 条负rc路径", len(negative_labels))
    for cl in negative_labels[:5]:
        logger.info("    路径: %s, rc=%.4f", cl.path, cl.cost)

    return negative_labels


def generate_initial_routes(data: VRPTWData) -> list[dict]:
    """初始路径：每个客户单独一条路径，保证Master Problem有可行解"""
    routes = []
    for i in range(1, data.n):
        cost = data.dist[0][i] + data.dist[i][0]
        routes.append({'path': [0, i, 0], 'customers': {i}, 'cost': cost})
    return routes


def compute_route_cost(path: list, data: VRPTWData) -> float:
    return sum(data.dist[path[m]][path[m + 1]] for m in range(len(path) - 1))


def solve_master_lp(routes: list[dict], data: VRPTWData):
    """求解Restricted Master Problem的LP松弛

    min  Σ c_r · λ_r
    s.t. Σ_{r: i∈r} λ_r = 1   ∀i
         λ_r ≥ 0
    """
    model = gp.Model("RMP")
    model.setParam("OutputFlag", 0)

    lam = {}
    for r in range(len(routes)):
        lam[r] = model.addVar(lb=0, name=f"lam_{r}")

    constrs = {}
    for i in range(1, data.n):
        expr = gp.LinExpr()
        for r, route in enumerate(routes):
            if i in route['customers']:
                expr.addTerms(1.0, lam[r])
        constrs[i] = model.addConstr(expr == 1, name=f"serve_{i}")

    obj = gp.LinExpr()
    for r, route in enumerate(routes):
        obj.addTerms(route['cost'], lam[r])
    model.setObjective(obj, GRB.MINIMIZE)

    model.optimize()

    duals = {}
    for i in range(1, data.n):
        duals[i] = constrs[i].Pi

    return model.ObjVal, duals


def column_generation(data: VRPTWData) -> dict:
    """列生成主循环"""
    routes = generate_initial_routes(data)
    logger.info("初始路径数: %d", len(routes))

    iteration = 0
    lp_obj = float('inf')

    while True:
        iteration += 1
        lp_obj, duals = solve_master_lp(routes, data)
        logger.info("迭代 %d | LP目标: %.4f | 路径数: %d", iteration, lp_obj, len(routes))

        negative_labels = solve_pricing(data, duals)

        if not negative_labels:
            logger.info("列生成收敛！")
            break

        for nl in negative_labels:
            new_route = {
                'path': nl.path,
                'customers': set(nl.path) - {0},
                'cost': compute_route_cost(nl.path, data),
            }
            routes.append(new_route)

        if iteration > 100:
            logger.warning("迭代超过100次，停止")
            break

    return {'lp_bound': lp_obj, 'routes': routes, 'iterations': iteration}


def solve_mtz_lp(data: VRPTWData) -> float:
    """MTZ模型的LP松弛（对比下界质量）"""
    customers = list(range(1, data.n))
    all_nodes = list(range(data.n))
    vehicles = list(range(data.n_vehicles))

    model = gp.Model("VRPTW_MTZ_LP")
    model.setParam("OutputFlag", 0)

    x = {}
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                continue
            for k in vehicles:
                x[i, j, k] = model.addVar(lb=0, ub=1)

    u = {}
    for i in customers:
        for k in vehicles:
            u[i, k] = model.addVar(lb=1, ub=data.n)

    t = {}
    max_time = max(data.due_time)
    for i in all_nodes:
        for k in vehicles:
            t[i, k] = model.addVar(lb=0, ub=max_time)

    model.update()

    obj = gp.LinExpr()
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                continue
            for k in vehicles:
                obj.addTerms(data.dist[i][j], x[i, j, k])
    model.setObjective(obj, GRB.MINIMIZE)

    for j in customers:
        expr = gp.LinExpr()
        for i in all_nodes:
            for k in vehicles:
                if i != j and (i, j, k) in x:
                    expr.addTerms(1.0, x[i, j, k])
        model.addConstr(expr == 1)

    for k in vehicles:
        expr_out = gp.LinExpr()
        for j in customers:
            expr_out.addTerms(1.0, x[0, j, k])
        model.addConstr(expr_out <= 1)

        expr_in = gp.LinExpr()
        for j in customers:
            expr_in.addTerms(1.0, x[j, 0, k])
        model.addConstr(expr_in <= 1)

        for h in customers:
            expr_in_h = gp.LinExpr()
            for i in all_nodes:
                if i != h and (i, h, k) in x:
                    expr_in_h.addTerms(1.0, x[i, h, k])
            expr_out_h = gp.LinExpr()
            for j in all_nodes:
                if j != h and (h, j, k) in x:
                    expr_out_h.addTerms(1.0, x[h, j, k])
            model.addConstr(expr_in_h == expr_out_h)

    for k in vehicles:
        expr = gp.LinExpr()
        for i in customers:
            for j in all_nodes:
                if j != i and (i, j, k) in x:
                    expr.addTerms(data.demands[i], x[i, j, k])
        model.addConstr(expr <= data.capacity)

    for k in vehicles:
        for i in all_nodes:
            model.addConstr(t[i, k] >= data.ready_time[i])
            model.addConstr(t[i, k] <= data.due_time[i])

    M = max_time
    for k in vehicles:
        for i in all_nodes:
            for j in customers:
                if i == j or (i, j, k) not in x:
                    continue
                expr = gp.LinExpr()
                expr.addTerms(1.0, t[j, k])
                expr.addTerms(-1.0, t[i, k])
                expr.addTerms(M, x[i, j, k])
                model.addConstr(expr <= M - data.service_time[i] - data.travel_time[i][j])

    for k in vehicles:
        for i in customers:
            for j in customers:
                if i == j or (i, j, k) not in x:
                    continue
                expr = gp.LinExpr()
                expr.addTerms(1.0, u[i, k])
                expr.addTerms(-1.0, u[j, k])
                expr.addTerms(data.n, x[i, j, k])
                model.addConstr(expr <= data.n - 1)

    model.optimize()
    return model.ObjVal if model.status == GRB.OPTIMAL else float('inf')


def solve_integer_sp(routes: list[dict], data: VRPTWData) -> dict:
    """用列生成的路径求解整数Set Partitioning"""
    model = gp.Model("SP_Integer")
    model.setParam("OutputFlag", 0)

    lam = {}
    for r in range(len(routes)):
        lam[r] = model.addVar(vtype=GRB.BINARY, name=f"lam_{r}")

    for i in range(1, data.n):
        expr = gp.LinExpr()
        for r, route in enumerate(routes):
            if i in route['customers']:
                expr.addTerms(1.0, lam[r])
        model.addConstr(expr == 1)

    expr_v = gp.LinExpr()
    for r in range(len(routes)):
        expr_v.addTerms(1.0, lam[r])
    model.addConstr(expr_v <= data.n_vehicles)

    obj = gp.LinExpr()
    for r, route in enumerate(routes):
        obj.addTerms(route['cost'], lam[r])
    model.setObjective(obj, GRB.MINIMIZE)

    model.optimize()

    if model.status == GRB.OPTIMAL:
        selected = [routes[r] for r in range(len(routes)) if lam[r].X > 0.5]
        return {'status': 'Optimal', 'obj': model.ObjVal, 'selected_routes': selected}
    return {'status': 'Infeasible', 'obj': None}


def main() -> None:
    data = VRPTWData()

    print("=" * 90)
    print("  列生成（Column Generation）求解VRPTW")
    print("=" * 90)

    mtz_lp_bound = solve_mtz_lp(data)
    logger.info("MTZ LP松弛下界: %.4f", mtz_lp_bound)

    cg_result = column_generation(data)
    sp_lp_bound = cg_result['lp_bound']

    int_result = solve_integer_sp(cg_result['routes'], data)

    # Day06 MIP最优解
    mip_optimal = 76.4

    print("\n" + "=" * 90)
    print("  下界对比（LP松弛 ≤ 整数最优）")
    print("=" * 90)
    print(f"  {'方法':<30s} | {'下界':>10s} | {'与最优差距':>12s}")
    print(f"  {'-'*30} | {'-'*10} | {'-'*12}")
    print(f"  {'MTZ LP松弛':<30s} | {mtz_lp_bound:10.4f} | {mip_optimal - mtz_lp_bound:12.4f}")
    print(f"  {'SP LP松弛 (列生成)':<30s} | {sp_lp_bound:10.4f} | {mip_optimal - sp_lp_bound:12.4f}")
    print(f"  {'MIP最优解':<30s} | {mip_optimal:10.4f} | {'0.0000':>12s}")

    if int_result['status'] == 'Optimal':
        print(f"\n  整数SP解: {int_result['obj']:.4f}")
        for route in int_result['selected_routes']:
            print(f"    路径: {' → '.join(str(n) for n in route['path'])}, 成本: {route['cost']:.2f}")

    print("\n" + "=" * 90)
    print("  关键结论")
    print("=" * 90)
    gap_mtz = (mip_optimal - mtz_lp_bound) / mip_optimal * 100
    gap_sp = (mip_optimal - sp_lp_bound) / mip_optimal * 100
    print(f"""
1. MTZ LP松弛下界 = {mtz_lp_bound:.2f}，与最优解差距 = {gap_mtz:.1f}%
   → MTZ的LP松弛非常弱，基本没有指导意义

2. SP LP松弛下界 = {sp_lp_bound:.2f}，与最优解差距 = {gap_sp:.1f}%
   → Set Partitioning的LP松弛紧得多
   → 这就是为什么列生成是VRP精确算法的标准方法

3. 列生成流程：
   初始路径 → 求解Master LP → 对偶变量π → Pricing(ESPPRC) → 负rc路径
   → 加入Master → 重复 → 收敛

4. Labeling Algorithm核心：
   - Label = (节点, reduced cost, 时间, 载重, 已访问集合, 路径)
   - Extension: 检查可行性后扩展到下一节点
   - Dominance: 删除被支配的label（剪枝加速）
   - 完整路径（已回仓）和非完整路径不互相支配

5. 从LP松弛到整数最优解：还需要Branch-and-Price
   （在分支树上每个节点做列生成）→ 下一步学习内容
""")


if __name__ == "__main__":
    main()
