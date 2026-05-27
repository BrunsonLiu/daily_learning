"""
Day02 - Gurobi原生接口 vs PuLP：同一个问题，两种写法

问题：和Day01一样的工厂生产计划
    max  40*A + 30*B
    s.t. 2*A + B <= 100
         3*A + 5*B <= 180
         A >= 10
         A, B >= 0

学习目标：
1. 用Gurobi原生接口建模（gurobipy）
2. 对比PuLP和Gurobi的写法差异
3. 理解什么时候用PuLP，什么时候用Gurobi
"""

import logging
from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB


@dataclass
class ProductParams:
    profit_a: float = 40.0
    profit_b: float = 30.0
    machine_time_a: float = 2.0
    machine_time_b: float = 1.0
    material_a: float = 3.0
    material_b: float = 5.0
    machine_capacity: float = 100.0
    material_capacity: float = 180.0
    min_production_a: float = 10.0


def solve_with_gurobi(params: ProductParams) -> dict:
    logger = logging.getLogger("gurobi_day02")

    # 第1步：创建模型
    # PuLP写法: prob = pulp.LpProblem("factory", pulp.LpMaximize)
    # Gurobi写法:
    model = gp.Model("factory")

    # 第2步：定义变量
    # PuLP写法: A = pulp.LpVariable("A", lowBound=10)
    # Gurobi写法: model.addVar(lb=10, name="A")
    # Gurobi的变量类型: GRB.CONTINUOUS(连续), GRB.INTEGER(整数), GRB.BINARY(0-1)
    A = model.addVar(lb=params.min_production_a, name="A", vtype=GRB.CONTINUOUS)
    B = model.addVar(lb=0, name="B", vtype=GRB.CONTINUOUS)

    # 第3步：更新模型（Gurobi需要这一步，PuLP不需要）
    # Gurobi是"延迟更新"机制：先攒着变量，update后模型才认识它们
    model.update()

    # 第4步：设置目标函数
    # PuLP写法: prob += 40*A + 30*B, "total_profit"
    # Gurobi写法:
    model.setObjective(params.profit_a * A + params.profit_b * B, GRB.MAXIMIZE)

    # 第5步：添加约束
    # PuLP写法: prob += 2*A + B <= 100, "machine_time"
    # Gurobi写法:
    model.addConstr(
        params.machine_time_a * A + params.machine_time_b * B <= params.machine_capacity,
        name="machine_time",
    )
    model.addConstr(
        params.material_a * A + params.material_b * B <= params.material_capacity,
        name="material",
    )

    logger.info("Gurobi模型构建完成，变量数: %d, 约束数: %d", model.NumVars, model.NumConstrs)

    # 第6步：求解
    # PuLP写法: prob.solve(pulp.PULP_CBC_CMD(msg=0))
    # Gurobi写法:
    model.optimize()

    # 第7步：查看结果
    # PuLP写法: pulp.LpStatus[prob.status], A.varValue, pulp.value(prob.objective)
    # Gurobi写法:
    if model.status == GRB.OPTIMAL:
        result = {
            "status": "Optimal",
            "profit": model.ObjVal,
            "production_a": A.X,
            "production_b": B.X,
            "machine_used": params.machine_time_a * A.X + params.machine_time_b * B.X,
            "material_used": params.material_a * A.X + params.material_b * B.X,
        }
        logger.info("最优利润: %.2f", result["profit"])
        logger.info("产品A产量: %.2f, 产品B产量: %.2f", result["production_a"], result["production_b"])
        return result
    else:
        status_name = {GRB.INFEASIBLE: "Infeasible", GRB.UNBOUNDED: "Unbounded"}.get(
            model.status, f"Status_{model.status}"
        )
        logger.warning("模型未找到最优解，状态: %s", status_name)
        return {"status": status_name, "profit": None}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    params = ProductParams()
    result = solve_with_gurobi(params)

    print("\n" + "=" * 50)
    print("Gurobi 求解结果")
    print("=" * 50)
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
