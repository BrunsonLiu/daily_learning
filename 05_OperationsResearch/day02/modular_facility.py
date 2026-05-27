"""
Day02 - 运筹学工程化：模块化项目结构

真实项目中，运筹学代码不会写在一个文件里，而是拆成：
1. data.py    - 数据层：从文件/数据库读取数据
2. model.py   - 模型层：纯建模逻辑，不关心数据从哪来
3. solver.py  - 求解层：配置求解器，调用模型
4. main.py    - 入口：串联所有模块

好处：
- 改数据不用改模型
- 换求解器不用改模型
- 换数据源（文件→数据库）不用改模型
- 别人看代码一眼就知道结构
"""

import json
import logging
from dataclasses import dataclass, field
# pathlib 是 Python 标准库中的面向对象路径操作模块，提供跨平台的路径处理能力
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB


@dataclass
class FacilityData:
    warehouse_names: list[str] = field(default_factory=list)
    client_names: list[str] = field(default_factory=list)
    fixed_cost: dict[str, float] = field(default_factory=dict)
    transport_cost: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict) -> "FacilityData":
        return cls(
            warehouse_names=raw["warehouses"],
            client_names=raw["clients"],
            fixed_cost=raw["fixed_cost"],
            transport_cost=raw["transport_cost"],
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "FacilityData":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def build_model(data: FacilityData) -> gp.Model:
    warehouses = data.warehouse_names
    clients = data.client_names

    model = gp.Model("facility_location")

    y = model.addVars(warehouses, vtype=GRB.BINARY, name="y")
    x = model.addVars(clients, warehouses, vtype=GRB.BINARY, name="x")

    build_cost = gp.quicksum(data.fixed_cost[j] * y[j] for j in warehouses)
    ship_cost = gp.quicksum(
        data.transport_cost[j][i] * x[i, j]
        for i in clients
        for j in warehouses
    )
    model.setObjective(build_cost + ship_cost, GRB.MINIMIZE)

    for i in clients:
        model.addConstr(gp.quicksum(x[i, j] for j in warehouses) == 1, name=f"assign_{i}")

    for i in clients:
        for j in warehouses:
            model.addConstr(x[i, j] <= y[j], name=f"link_{i}_{j}")

    return model


def extract_solution(model: gp.Model, data: FacilityData) -> dict:
    warehouses = data.warehouse_names
    clients = data.client_names

    if model.status != GRB.OPTIMAL:
        return {"status": "Not Optimal", "total_cost": None}

    y = {j: model.getVarByName(f"y[{j}]") for j in warehouses}
    x = {(i, j): model.getVarByName(f"x[{i},{j}]") for i in clients for j in warehouses}

    opened = [j for j in warehouses if y[j].X > 0.5]
    assignment = {i: j for i in clients for j in warehouses if x[i, j].X > 0.5}

    total_build = sum(data.fixed_cost[j] for j in opened)
    total_ship = sum(data.transport_cost[assignment[i]][i] for i in clients)

    return {
        "status": "Optimal",
        "total_cost": model.ObjVal,
        "build_cost": total_build,
        "ship_cost": total_ship,
        "opened_warehouses": opened,
        "assignment": assignment,
    }


def solve(data: FacilityData, time_limit: int = 60) -> dict:
    logger = logging.getLogger("solver")
    logger.info("开始建模...")

    model = build_model(data)
    model.setParam("TimeLimit", time_limit)
    model.setParam("OutputFlag", 0)

    logger.info("开始求解... (时间限制: %ds)", time_limit)
    model.optimize()

    result = extract_solution(model, data)
    logger.info("求解完成，状态: %s", result["status"])

    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    raw_data = {
        "warehouses": ["W1", "W2", "W3", "W4", "W5"],
        "clients": [f"C{i}" for i in range(1, 11)],
        "fixed_cost": {"W1": 100, "W2": 120, "W3": 80, "W4": 110, "W5": 95},
        "transport_cost": {
            "W1": {"C1": 5, "C2": 8, "C3": 12, "C4": 6, "C5": 9, "C6": 15, "C7": 7, "C8": 10, "C9": 11, "C10": 4},
            "W2": {"C1": 10, "C2": 6, "C3": 8, "C4": 14, "C5": 5, "C6": 7, "C7": 12, "C8": 9, "C9": 3, "C10": 11},
            "W3": {"C1": 7, "C2": 11, "C3": 5, "C4": 9, "C5": 13, "C6": 4, "C7": 8, "C8": 6, "C9": 10, "C10": 14},
            "W4": {"C1": 13, "C2": 4, "C3": 9, "C4": 7, "C5": 11, "C6": 8, "C7": 5, "C8": 12, "C9": 6, "C10": 3},
            "W5": {"C1": 8, "C2": 10, "C3": 6, "C4": 5, "C5": 7, "C6": 11, "C7": 9, "C8": 4, "C9": 8, "C10": 12},
        },
    }

    data = FacilityData.from_dict(raw_data)
    result = solve(data, time_limit=60)

    print("\n" + "=" * 50)
    print("模块化选址问题求解结果")
    print("=" * 50)
    print(f"  总成本: {result['total_cost']:.2f}")
    print(f"  建设成本: {result['build_cost']:.2f}")
    print(f"  运输成本: {result['ship_cost']:.2f}")
    print(f"  开设仓库: {result['opened_warehouses']}")
    for client, warehouse in result["assignment"].items():
        print(f"    {client} -> {warehouse}")


if __name__ == "__main__":
    main()
