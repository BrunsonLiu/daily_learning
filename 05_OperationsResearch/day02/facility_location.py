"""
Day02 - 整数规划：0-1选址问题（Facility Location）

问题：某公司要在5个候选地点中选若干个建仓库，为10个客户供货
- 每个仓库有固定建设成本（选了就要付）
- 每个客户由一个仓库供货，有运输成本
- 目标：总成本（建设+运输）最小

数学模型：
    min  sum_j(f_j * y_j) + sum_i sum_j(c_ij * x_ij)
    s.t. sum_j(x_ij) = 1           对每个客户i，恰好由一个仓库供货
         x_ij <= y_j                客户i只能由已开设的仓库j供货
         y_j in {0, 1}             0-1变量：选/不选仓库j
         x_ij in {0, 1}            0-1变量：客户i是否由仓库j供货

学习目标：
1. 0-1变量的用法（GRB.BINARY）
2. 多约束的建模技巧
3. Gurobi求解整数规划
4. 工程化：数据从字典/文件读取，不硬编码在模型里
"""

import logging
from dataclasses import dataclass, field

import gurobipy as gp
from gurobipy import GRB


@dataclass
class FacilityData:
    """仓库选址问题的数据类，存储所有输入数据"""
    
    # 仓库名称列表：5个候选仓库
    warehouse_names: list[str] = field(default_factory=lambda: ["W1", "W2", "W3", "W4", "W5"])
    
    # 客户名称列表：10个客户，命名为 C1 到 C10
    client_names: list[str] = field(default_factory=lambda: [f"C{i}" for i in range(1, 11)])
    
    # 固定建设成本：每个仓库建造时需要支付的固定费用
    fixed_cost: dict[str, float] = field(default_factory=lambda: {
        "W1": 100,   # 仓库1建设成本100
        "W2": 120,   # 仓库2建设成本120
        "W3": 80,    # 仓库3建设成本80（最便宜）
        "W4": 110,   # 仓库4建设成本110
        "W5": 95,    # 仓库5建设成本95
    })
    
    # 运输成本：transport_cost[仓库][客户] = 从该仓库到该客户的运费
    transport_cost: dict[str, dict[str, float]] = field(default_factory=lambda: {
        # W1到各客户的运输成本
        "W1": {"C1": 5, "C2": 8, "C3": 12, "C4": 6, "C5": 9, "C6": 15, "C7": 7, "C8": 10, "C9": 11, "C10": 4},
        # W2到各客户的运输成本
        "W2": {"C1": 10, "C2": 6, "C3": 8, "C4": 14, "C5": 5, "C6": 7, "C7": 12, "C8": 9, "C9": 3, "C10": 11},
        # W3到各客户的运输成本
        "W3": {"C1": 7, "C2": 11, "C3": 5, "C4": 9, "C5": 13, "C6": 4, "C7": 8, "C8": 6, "C9": 10, "C10": 14},
        # W4到各客户的运输成本
        "W4": {"C1": 13, "C2": 4, "C3": 9, "C4": 7, "C5": 11, "C6": 8, "C7": 5, "C8": 12, "C9": 6, "C10": 3},
        # W5到各客户的运输成本
        "W5": {"C1": 8, "C2": 10, "C3": 6, "C4": 5, "C5": 7, "C6": 11, "C7": 9, "C8": 4, "C9": 8, "C10": 12},
    })

def solve_facility_location(data: FacilityData) -> dict:
    logger = logging.getLogger("facility_day02")

    warehouses = data.warehouse_names
    clients = data.client_names

    model = gp.Model("facility_location")

    # 第1步：定义变量
    # y_j: 是否开设仓库j（0-1变量）
    y = model.addVars(warehouses, vtype=GRB.BINARY, name="y")
    # x_ij: 客户i是否由仓库j供货（0-1变量）
    x = model.addVars(clients, warehouses, vtype=GRB.BINARY, name="x")

    # 第2步：设置目标函数
    # min 建设成本 + 运输成本
    build_cost = gp.quicksum(data.fixed_cost[j] * y[j] for j in warehouses)
    ship_cost = gp.quicksum(
        data.transport_cost[j][i] * x[i, j]
        for i in clients
        for j in warehouses
    )
    model.setObjective(build_cost + ship_cost, GRB.MINIMIZE)

    # 第3步：添加约束
    # 约束1：每个客户恰好由一个仓库供货
    for i in clients:
        model.addConstr(
            gp.quicksum(x[i, j] for j in warehouses) == 1,
            name=f"assign_{i}",
        )

    # 约束2：客户只能由已开设的仓库供货
    for i in clients:
        for j in warehouses:
            model.addConstr(
                x[i, j] <= y[j],
                name=f"link_{i}_{j}",
            )

    logger.info("模型构建完成，变量数: %d, 约束数: %d", model.NumVars, model.NumConstrs)

    # 第4步：求解
    model.optimize()

    # 第5步：提取结果
    if model.status == GRB.OPTIMAL:
        opened = [j for j in warehouses if y[j].X > 0.5]
        assignment = {i: j for i in clients for j in warehouses if x[i, j].X > 0.5}

        total_build = sum(data.fixed_cost[j] for j in opened)
        total_ship = sum(data.transport_cost[assignment[i]][i] for i in clients)

        result = {
            "status": "Optimal",
            "total_cost": model.ObjVal,
            "build_cost": total_build,
            "ship_cost": total_ship,
            "opened_warehouses": opened,
            "assignment": assignment,
        }

        logger.info("最优总成本: %.2f (建设: %.2f, 运输: %.2f)", model.ObjVal, total_build, total_ship)
        logger.info("开设仓库: %s", opened)
        for i in clients:
            logger.info("  %s -> %s (运费: %.0f)", i, assignment[i], data.transport_cost[assignment[i]][i])

        return result
    else:
        logger.warning("模型未找到最优解")
        return {"status": "Not Optimal", "total_cost": None}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    data = FacilityData()
    result = solve_facility_location(data)

    print("\n" + "=" * 50)
    print("选址问题求解结果")
    print("=" * 50)
    print(f"  总成本: {result['total_cost']:.2f}")
    print(f"  建设成本: {result['build_cost']:.2f}")
    print(f"  运输成本: {result['ship_cost']:.2f}")
    print(f"  开设仓库: {result['opened_warehouses']}")
    print("  客户分配:")
    for client, warehouse in result["assignment"].items():
        print(f"    {client} -> {warehouse}")


if __name__ == "__main__":
    main()
