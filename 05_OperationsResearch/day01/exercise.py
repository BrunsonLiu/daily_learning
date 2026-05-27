"""
Day01 - 运筹学练习：修改参数，观察结果变化

练习任务：
1. 把机器容量从100改成80，结果怎么变？
2. 如果产品B利润涨到50呢？
3. 如果增加一个约束：产品B最多生产20件？

提示：只需要修改 ProductParams 的参数，模型代码不用动
      这就是"数据和模型分离"的好处
"""

from lp_factory import ProductParams, build_and_solve

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def exercise_1():
    print("\n--- 练习1: 机器容量 100 → 80 ---")
    params = ProductParams(machine_capacity=80)
    result = build_and_solve(params)
    print(f"利润变化: {result['profit']}")


def exercise_2():
    print("\n--- 练习2: 产品B利润 30 → 50 ---")
    params = ProductParams(profit_b=50)
    result = build_and_solve(params)
    print(f"利润变化: {result['profit']}")


def exercise_3():
    print("\n--- 练习3: 增加约束 B <= 20 ---")
    import pulp

    params = ProductParams()
    prob = pulp.LpProblem("factory_v2", pulp.LpMaximize)
    A = pulp.LpVariable("A", lowBound=params.min_production_a)
    B = pulp.LpVariable("B", lowBound=0, upBound=20)

    prob += params.profit_a * A + params.profit_b * B
    prob += params.machine_time_a * A + params.machine_time_b * B <= params.machine_capacity
    prob += params.material_a * A + params.material_b * B <= params.material_capacity

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    print(f"利润: {pulp.value(prob.objective)}, A: {A.varValue}, B: {B.varValue}")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
