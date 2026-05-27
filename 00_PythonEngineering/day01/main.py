"""
Day01 - Python工程化基础：运行入口

对比两种写法：
❌ 新手写法：所有代码堆在一个文件，用print调试，配置硬编码
✅ 工程化写法：模块分离，配置管理，日志记录

运行方式：
    python -m day01.main
    （注意：从 00_PythonEngineering/ 目录运行）
"""

from config import create_config
from logger import setup_logger


def main() -> None:
    logger = setup_logger("day01", level=10)  # DEBUG=10
    config = create_config(name="pulp_solver", time_limit=60, verbose=True)

    logger.info("项目启动，求解器: %s", config.name)
    logger.debug("配置详情: %s", config)
    logger.info("时间限制: %d秒", config.time_limit)

    logger.info("Python工程化要点总结:")
    logger.info("  1. config.py  - 集中管理配置，不硬编码")
    logger.info("  2. logger.py  - 用logging替代print")
    logger.info("  3. __init__.py - 控制包的公开接口")
    logger.info("  4. main.py    - 单一入口，逻辑清晰")


if __name__ == "__main__":
    main()
