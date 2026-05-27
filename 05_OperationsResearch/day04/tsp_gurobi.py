"""
Day04 - 运筹学进阶：TSP旅行商问题

问题：一个销售员要访问N个城市，每个城市只去一次，最后回到起点，求最短路径

数学模型（MTZ消除子环路）：
    min  sum_i sum_j(c_ij * x_ij)
    s.t. sum_j(x_ij) = 1           对每个城市i，恰好离开一次
         sum_i(x_ij) = 1           对每个城市j，恰好到达一次
         u_i - u_j + N*x_ij <= N-1  MTZ子环路消除约束
         x_ij in {0, 1}            0-1变量：走不走i→j这条路
         u_i >= 1, u_i <= N        辅助变量（城市访问顺序）

为什么需要子环路消除？
- 没有MTZ约束时，模型可能给出"两个城市互相访问"的子环路
- 比如：A→B→A 和 C→D→C，而不是 A→B→C→D→A
- MTZ约束通过辅助变量u强制路径连通

学习目标：
1. TSP的数学建模（比选址问题更复杂）
2. MTZ子环路消除约束
3. 用Gurobi求解TSP
4. 可视化路径
"""

import logging
import math
from dataclasses import dataclass, field

import gurobipy as gp
from gurobipy import GRB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("or_day04")


@dataclass
class TSPData:
    """
    TSP问题数据

    city_names: 城市名称列表
    coordinates: 每个城市的(x, y)坐标，用来算距离
    dist: 距离矩阵，dist[i][j] = 城市i到城市j的距离
    """
    city_names: list[str] = field(default_factory=lambda: ["北京", "上海", "广州", "成都", "武汉", "西安", "杭州", "南京"])
    coordinates: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "北京": (116.4, 39.9),
        "上海": (121.5, 31.2),
        "广州": (113.3, 23.1),
        "成都": (104.1, 30.6),
        "武汉": (114.3, 30.6),
        "西安": (108.9, 34.3),
        "杭州": (120.2, 30.3),
        "南京": (118.8, 32.1),
    })

    def __post_init__(self):
        # __post_init__ 在 dataclass 初始化后自动调用
        # 用来计算距离矩阵
        self.n = len(self.city_names)
        self.dist = self._compute_distance_matrix()

    def _compute_distance_matrix(self) -> dict[str, dict[str, float]]:
        """
        根据坐标计算城市间距离

        用经纬度近似计算，公式：欧式距离 * 111km（1度约111km）
        真实项目应该用Haversine公式或直接查真实距离
        """
        dist = {}
        for c1 in self.city_names:
            dist[c1] = {}
            for c2 in self.city_names:
                if c1 == c2:
                    # 同一个城市，距离为0（或者设为无穷大，防止自环）
                    dist[c1][c2] = float("inf")
                else:
                    # 欧式距离 * 111km
                    x1, y1 = self.coordinates[c1]
                    x2, y2 = self.coordinates[c2]
                    dist[c1][c2] = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) * 111
        return dist


def solve_tsp(data: TSPData) -> dict:
    """
    用Gurobi求解TSP

    建模步骤：
    1. 定义决策变量 x_ij（0-1：走不走i→j）
    2. 定义辅助变量 u_i（城市访问顺序，用于MTZ约束）
    3. 目标函数：最小化总距离
    4. 约束1：每个城市恰好离开一次
    5. 约束2：每个城市恰好到达一次
    6. 约束3：MTZ子环路消除
    """
    cities = data.city_names
    n = data.n

    model = gp.Model("TSP")
    # 关闭Gurobi默认输出，用我们自己的日志
    model.setParam("OutputFlag", 0)

    # --- 第1步：决策变量 x_ij ---
    # x[i,j] = 1 表示走i→j这条路，= 0 表示不走
    # vtype=GRB.BINARY 0-1变量
    # cities 是城市列表，第一个 cities 参数是出发城市，第二个 cities 参数是到达城市
    x = model.addVars(cities, cities, vtype=GRB.BINARY, name="x")

    # --- 第2步：辅助变量 u_i ---
    # u[i] 表示城市i在路径中的访问顺序
    # 用于MTZ子环路消除约束
    # 范围 [1, N]，连续变量
    u = model.addVars(cities, lb=1, ub=n, vtype=GRB.CONTINUOUS, name="u")

    # --- 第3步：目标函数 ---
    # 最小化总距离 = sum(c_ij * x_ij)
    model.setObjective(
        gp.quicksum(data.dist[i][j] * x[i, j] for i in cities for j in cities if i != j),
        GRB.MINIMIZE,
    )

    # --- 第4步：约束1 - 每个城市恰好离开一次 ---
    # sum_j(x_ij) = 1 对每个城市i
    # 意思：从城市i出发，恰好去一个城市j
    for i in cities:
        model.addConstr(
            gp.quicksum(x[i, j] for j in cities if j != i) == 1,
            name=f"leave_{i}",
        )

    # --- 第5步：约束2 - 每个城市恰好到达一次 ---
    # sum_i(x_ij) = 1 对每个城市j
    # 意思：到城市j的，恰好来自一个城市i
    for j in cities:
        model.addConstr(
            gp.quicksum(x[i, j] for i in cities if i != j) == 1,
            name=f"arrive_{j}",
        )

    # --- 第6步：MTZ子环路消除约束 ---
    # u_i - u_j + N * x_ij <= N - 1  对所有 i != j, i != 起点, j != 起点
    #
    # 为什么这能消除子环路？
    # 如果存在子环路 A→B→A（不走其他城市）：
    #   u_A - u_B + N*1 <= N-1 → u_A - u_B <= -1
    #   u_B - u_A + N*1 <= N-1 → u_B - u_A <= -1
    #   两式相加：0 <= -2，矛盾！所以子环路不可能存在
    #
    # 固定第一个城市的u=1，其他城市的u从2开始
    model.addConstr(u[cities[0]] == 1, name="fix_start")
    for i in cities[1:]:
        for j in cities[1:]:
            if i != j:
                model.addConstr(
                    u[i] - u[j] + n * x[i, j] <= n - 1,
                    name=f"mtz_{i}_{j}",
                )

    logger.info("TSP模型构建完成: %d个城市, %d个变量, %d个约束",
                n, model.NumVars, model.NumConstrs)

    # --- 求解 ---
    logger.info("开始求解TSP...")
    model.optimize()

    # --- 提取结果 ---
    if model.status == GRB.OPTIMAL:
        # 从x变量中提取路径
        # 找到 x[i,j] = 1 的所有(i,j)对，组成路径
        route = []
        current = cities[0]  # 从第一个城市出发
        visited = {current}
        route.append(current)

        while len(route) < n:
            for j in cities:
                if j not in visited and x[current, j].X > 0.5:
                    route.append(j)
                    visited.add(j)
                    current = j
                    break

        # 最后回到起点
        route.append(cities[0])

        # 计算每段距离
        segment_distances = []
        for k in range(len(route) - 1):
            d = data.dist[route[k]][route[k + 1]]
            segment_distances.append(d)

        result = {
            "status": "Optimal",
            "total_distance": model.ObjVal,
            "route": route,
            "segment_distances": segment_distances,
        }

        logger.info("最优路径总距离: %.1f km", model.ObjVal)
        logger.info("路径: %s", " → ".join(route))

        return result
    else:
        logger.warning("TSP未找到最优解")
        return {"status": "Not Optimal", "total_distance": None}


def main() -> None:
    data = TSPData()
    result = solve_tsp(data)

    print("\n" + "=" * 60)
    print("  TSP旅行商问题求解结果")
    print("=" * 60)
    print(f"  城市: {', '.join(data.city_names)}")
    print(f"  总距离: {result['total_distance']:.1f} km")
    print(f"\n  最优路径:")
    for k in range(len(result["route"]) - 1):
        c1 = result["route"][k]
        c2 = result["route"][k + 1]
        d = result["segment_distances"][k]
        print(f"    {c1} → {c2}  ({d:.1f} km)")
    print(f"\n  总距离: {result['total_distance']:.1f} km")

    print("\n" + "=" * 60)
    print("  TSP建模要点")
    print("=" * 60)
    print("""
1. 决策变量 x_ij: 0-1变量，走不走i→j
2. 每个城市恰好离开一次 + 到达一次
3. MTZ子环路消除：u_i - u_j + N*x_ij <= N-1
   - 没有这个约束，解可能出现多个小环路
   - MTZ通过辅助变量u强制路径连通
4. TSP是NP-Hard问题，城市多时求解时间指数增长
   - 8个城市：秒级
   - 50个城市：分钟级
   - 1000个城市：需要启发式算法（遗传算法、模拟退火等）
""")


if __name__ == "__main__":
    main()
