"""
Day01 - 运筹学代码入门：用PuLP求解线性规划

问题：工厂生产计划
- 产品A利润 40元/件，产品B利润 30元/件
- 产品A需要2小时机器时间，产品B需要1小时
- 机器总可用时间 100小时
- 原料约束：产品A需要3kg，产品B需要5kg，总原料 180kg
- 产品A至少生产10件

数学模型：
    max  40*A + 30*B
    s.t. 2*A + B <= 100    (机器时间)
         3*A + 5*B <= 180  (原料)
         A >= 10            (最低产量)
         A, B >= 0          (非负)

学习要点：
1. PuLP建模三步：定义变量 → 建立模型 → 求解
2. 工程化：把数据和模型分离，方便改参数
3. 真实项目中：数据从数据库/文件读取，不是硬编码
"""

import logging
from dataclasses import dataclass

import pulp


@dataclass
class ProductParams:
    """产品参数数据类 - 使用 @dataclass 简化样板代码
    
    这是 Python 3.7+ 的 dataclass 语法，自动帮你生成：
    - __init__ 构造函数
    - __repr__ 打印格式
    - __eq__ 相等比较
    - 其他实用方法
    
    相比传统写法，省去了大量样板代码。
    """
    profit_a: float = 40.0           # 产品A利润 (元/件)
    profit_b: float = 30.0           # 产品B利润 (元/件)
    machine_time_a: float = 2.0      # 产品A机器时间 (小时/件)
    machine_time_b: float = 1.0      # 产品B机器时间 (小时/件)
    material_a: float = 3.0          # 产品A原料消耗 (kg/件)
    material_b: float = 5.0          # 产品B原料消耗 (kg/件)
    machine_capacity: float = 100.0  # 机器总可用时间 (小时)
    material_capacity: float = 180.0 # 原料总可用量 (kg)
    min_production_a: float = 10.0   # 产品A最低产量 (件)


def build_and_solve(params: ProductParams) -> dict:
    logger = logging.getLogger("or_day01")

    prob = pulp.LpProblem("factory_production", pulp.LpMaximize)

    A = pulp.LpVariable("A", lowBound=params.min_production_a)
    B = pulp.LpVariable("B", lowBound=0)

    prob += params.profit_a * A + params.profit_b * B, "total_profit"

    prob += (
        params.machine_time_a * A + params.machine_time_b * B
        <= params.machine_capacity,
        "machine_time",
    )
    prob += (
        params.material_a * A + params.material_b * B
        <= params.material_capacity,
        "material",
    )

    logger.info("模型构建完成，变量数: %d, 约束数: %d", len(prob.variables()), len(prob.constraints))

    # 使用 CBC 求解器求解线性规划问题
    # msg=0 表示不显示求解过程的详细输出
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    status = pulp.LpStatus[prob.status]
    logger.info("求解状态: %s", status)

    if prob.status == pulp.constants.LpStatusOptimal:
        result = {
            "status": status,
            "profit": pulp.value(prob.objective),
            "production_a": A.varValue,
            "production_b": B.varValue,
            "machine_used": params.machine_time_a * A.varValue + params.machine_time_b * B.varValue,
            "material_used": params.material_a * A.varValue + params.material_b * B.varValue,
        }
        logger.info("最优利润: %.2f", result["profit"])
        logger.info("产品A产量: %.2f, 产品B产量: %.2f", result["production_a"], result["production_b"])
        return result
    else:
        logger.warning("模型未找到最优解，状态: %s", status)
        return {"status": status, "profit": None}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    params = ProductParams()
    result = build_and_solve(params)

    print("\n" + "=" * 50)
    print("求解结果")
    print("=" * 50)
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
