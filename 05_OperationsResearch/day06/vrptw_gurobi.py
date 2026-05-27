"""
Day06 - 运筹学进阶：VRPTW（带时间窗的车辆路径问题）

问题：
- 1个仓库（编号0），N个客户（编号1~N）
- K辆车，每辆有容量限制
- 每个客户有服务时间窗 [ready, due]
- 目标：最小化总行驶距离

决策变量：
    x_ijk: 车辆k是否走i→j（0-1）
    u_ik: 车辆k访问客户i的顺序（MTZ消除子环路）
    t_ik: 车辆k到达节点i的时间

约束：
    1. 每个客户恰好被一辆车服务
    2. 流平衡（进入=离开，仓库出发=仓库返回）
    3. 容量约束
    4. 时间窗约束
    5. 时间连续性
    6. MTZ子环路消除
"""

import logging
import math
from dataclasses import dataclass, field

import gurobipy as gp
from gurobipy import GRB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("or_day06_vrptw")


@dataclass
class VRPTWData:
    n_customers: int = 5
    demands: list[int] = field(default_factory=lambda: [0, 10, 20, 15, 25, 30])
    service_time: list[float] = field(default_factory=lambda: [0, 2, 3, 2, 3, 2])
    capacity: int = 60
    n_vehicles: int = 3
    speed: float = 2.0  # 行驶速度（距离/时间单位），用于将距离转换为行驶时间
    coordinates: dict[int, tuple[float, float]] = field(default_factory=lambda: {
        0: (40, 50),
        1: (45, 68),
        2: (42, 66),
        3: (42, 65),
        4: (40, 69),
        5: (40, 66),
    })

    def __post_init__(self):
        self.n = self.n_customers + 1
        self.dist = {}
        self.travel_time = {}  # 行驶时间 = 距离 / 速度
        for i in range(self.n):
            self.dist[i] = {}
            self.travel_time[i] = {}
            for j in range(self.n):
                xi, yi = self.coordinates[i]
                xj, yj = self.coordinates[j]
                d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
                self.dist[i][j] = d
                self.travel_time[i][j] = d / self.speed
        
        # 根据行驶时间自动计算合理的时间窗
        max_travel = max(self.travel_time[0][j] for j in range(1, self.n))
        self.ready_time = [0] + [0] * self.n_customers  # 仓库0点就绪
        self.due_time = [0] + [0] * self.n_customers
        for j in range(1, self.n):
            travel_0j = self.travel_time[0][j]
            self.ready_time[j] = max(0, travel_0j - 5)  # 允许提前5单位
            self.due_time[j] = travel_0j + 10  # 允许延迟10单位
        self.ready_time[0] = 0
        self.due_time[0] = max(self.due_time) + 5


def solve_vrptw(data: VRPTWData) -> dict:
    customers = list(range(1, data.n))
    all_nodes = list(range(data.n))
    vehicles = list(range(data.n_vehicles))

    model = gp.Model("VRPTW")
    model.setParam("OutputFlag", 0)

    # --- 决策变量 x[i,j,k] ---
    x = {}
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                continue
            for k in vehicles:
                x[i, j, k] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}_{k}")

    # --- 辅助变量 u[i,k]（MTZ子环路消除）---
    u = {}
    for i in customers:
        for k in vehicles:
            u[i, k] = model.addVar(lb=1, ub=data.n, name=f"u_{i}_{k}")

    # --- 时间变量 t[i,k] ---
    max_time = max(data.due_time)
    t = {}
    for i in all_nodes:
        for k in vehicles:
            t[i, k] = model.addVar(lb=0, ub=max_time, name=f"t_{i}_{k}")

    model.update()

    # --- 目标函数：最小化总距离 ---
    obj = gp.LinExpr()
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                continue
            for k in vehicles:
                obj.addTerms(data.dist[i][j], x[i, j, k])
    model.setObjective(obj, GRB.MINIMIZE)

    # --- 约束1：每个客户恰好被一辆车服务 ---
    for j in customers:
        expr = gp.LinExpr()
        for i in all_nodes:
            for k in vehicles:
                if i != j and (i, j, k) in x:
                    expr.addTerms(1.0, x[i, j, k])
        model.addConstr(expr == 1, name=f"serve_{j}")

    # --- 约束2：流平衡 ---
    for k in vehicles:
        expr_out = gp.LinExpr()
        for j in customers:
            expr_out.addTerms(1.0, x[0, j, k])
        model.addConstr(expr_out <= 1, name=f"depot_out_{k}")

        expr_in = gp.LinExpr()
        for j in customers:
            expr_in.addTerms(1.0, x[j, 0, k])
        model.addConstr(expr_in <= 1, name=f"depot_in_{k}")

        for h in customers:
            expr_in_h = gp.LinExpr()
            for i in all_nodes:
                if i != h and (i, h, k) in x:
                    expr_in_h.addTerms(1.0, x[i, h, k])
            expr_out_h = gp.LinExpr()
            for j in all_nodes:
                if j != h and (h, j, k) in x:
                    expr_out_h.addTerms(1.0, x[h, j, k])
            model.addConstr(expr_in_h == expr_out_h, name=f"flow_{h}_{k}")

    # --- 约束3：容量约束 ---
    for k in vehicles:
        expr = gp.LinExpr()
        for i in customers:
            for j in all_nodes:
                if j != i and (i, j, k) in x:
                    expr.addTerms(data.demands[i], x[i, j, k])
        model.addConstr(expr <= data.capacity, name=f"capacity_{k}")

    # --- 约束4：时间窗约束 ---
    for k in vehicles:
        for i in all_nodes:
            model.addConstr(t[i, k] >= data.ready_time[i], name=f"time_lb_{i}_{k}")
            model.addConstr(t[i, k] <= data.due_time[i], name=f"time_ub_{i}_{k}")

    # --- 约束5：时间连续性 ---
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
                rhs = M - data.service_time[i] - data.travel_time[i][j]
                model.addConstr(expr <= rhs, name=f"time_{i}_{j}_{k}")

    # --- 约束6：MTZ子环路消除 ---
    for k in vehicles:
        for i in customers:
            for j in customers:
                if i == j or (i, j, k) not in x:
                    continue
                expr = gp.LinExpr()
                expr.addTerms(1.0, u[i, k])
                expr.addTerms(-1.0, u[j, k])
                expr.addTerms(data.n, x[i, j, k])
                model.addConstr(expr <= data.n - 1, name=f"mtz_{i}_{j}_{k}")

    model.update()

    logger.info("VRPTW模型构建完成: %d客户, %d车辆, %d变量, %d约束",
                data.n_customers, data.n_vehicles, model.NumVars, model.NumConstrs)

    # --- 求解 ---
    logger.info("开始求解VRPTW...")
    model.optimize()

    # --- 提取结果 ---
    if model.status == GRB.OPTIMAL:
        vehicle_details = []
        for k in vehicles:
            edges = [(i, j) for i in all_nodes for j in all_nodes
                     if i != j and (i, j, k) in x and x[i, j, k].X > 0.5]

            if not edges:
                continue

            route = [0]
            current = 0
            visited = set()

            while True:
                next_node = None
                for i, j in edges:
                    if i == current and j not in visited:
                        next_node = j
                        break
                if next_node is None or next_node == 0:
                    break
                route.append(next_node)
                visited.add(next_node)
                current = next_node

            route.append(0)

            dist = sum(data.dist[route[m]][route[m + 1]] for m in range(len(route) - 1))
            load = sum(data.demands[c] for c in route if c != 0)

            arrival_times = []
            current_time = 0
            for m in range(len(route) - 1):
                i = route[m]
                j = route[m + 1]
                arrival_times.append(current_time)
                current_time = max(current_time, data.ready_time[i]) + data.service_time[i] + data.travel_time[i][j]
            arrival_times.append(current_time)

            vehicle_details.append({
                "vehicle": k,
                "route": route,
                "distance": dist,
                "load": load,
                "arrival_times": arrival_times,
            })

        total_dist = model.ObjVal

        result = {
            "status": "Optimal",
            "total_distance": total_dist,
            "vehicle_details": vehicle_details,
        }

        logger.info("最优总距离: %.1f", total_dist)
        for vd in vehicle_details:
            route_str = " → ".join(str(c) for c in vd["route"])
            logger.info("车辆%d: %s, 距离=%.1f, 载重=%d",
                        vd["vehicle"], route_str, vd["distance"], vd["load"])

        return result
    else:
        logger.warning("VRPTW未找到最优解, 状态=%d", model.status)
        return {"status": "Not Optimal", "total_distance": None}


def main() -> None:
    data = VRPTWData()
    result = solve_vrptw(data)

    print("\n" + "=" * 90)
    print("  VRPTW（带时间窗的车辆路径问题）求解结果")
    print("=" * 90)
    print(f"  客户数: {data.n_customers}")
    print(f"  车辆数: {data.n_vehicles}")
    print(f"  车辆容量: {data.capacity}")

    if result["status"] == "Optimal":
        print(f"\n  总行驶距离: {result['total_distance']:.1f}")

        print(f"\n  {'车辆':>4s} | {'路线':>30s} | {'距离':>8s} | {'载重':>6s} | {'到达时间'}")
        print(f"  {'-'*4} | {'-'*30} | {'-'*8} | {'-'*6} | {'-'*40}")
        for vd in result["vehicle_details"]:
            route_str = " → ".join(str(c) for c in vd["route"])
            times_str = " → ".join(f"{t:.1f}" for t in vd["arrival_times"])
            print(f"  {vd['vehicle']:4d} | {route_str:>30s} | {vd['distance']:8.1f} | {vd['load']:6d} | {times_str}")
    else:
        print(f"\n  状态: {result['status']}")

    print("\n" + "=" * 90)
    print("  VRPTW建模要点")
    print("=" * 90)
    print("""
决策变量：
    x_ijk: 0-1变量，车辆k走i→j
    u_ik: 连续变量，MTZ子环路消除（城市访问顺序）
    t_ik: 连续变量，车辆k到达节点i的时间

目标函数：
    min sum(d_ij * x_ijk)

约束：
    1. 每个客户恰好被一辆车服务：sum_k sum_i x[i,j,k] = 1
    2. 流平衡：进入=离开，仓库出发=仓库返回
    3. 容量约束：sum(demand[i] * x[i,j,k]) <= capacity
    4. 时间窗约束：ready_time[i] <= t[i,k] <= due_time[i]
    5. 时间连续性：t[j,k] >= t[i,k] + service[i] + dist[i][j] - M*(1-x[i,j,k])
    6. MTZ子环路消除：u[i,k] - u[j,k] + n*x[i,j,k] <= n-1

真实场景扩展（改变约束即可）：
    - 软时间窗：允许迟到，目标函数加惩罚项
    - 多仓库：增加仓库编号，x_ijk 变成 x_iwk（w=仓库）
    - 异构车队：每辆车容量不同，capacity[k]
    - 取送货混合：demand可正（送货）可负（取货）
    - 动态VRP：客户随时间出现，滚动优化
    - 绿色VRP：目标函数加碳排放
""")


if __name__ == "__main__":
    main()
