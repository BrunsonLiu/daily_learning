"""
Day01 - Python工程化基础

学习目标：
1. 用logging替代print
2. 理解日志级别：DEBUG / INFO / WARNING / ERROR
3. 真实项目中日志是排查问题的第一工具
"""

import logging


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    # name: 日志的名字，比如 "day01"，用于区分是哪个模块的日志
    # level: 日志级别，只显示这个级别及以上的日志

    # 第一步：创建一个 logger 对象
    # 每个 logger 有个名字，同名的 logger 全局唯一
    # 比如你在 main.py 和 config.py 都用 getLogger("day01")，拿到的是同一个对象
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 第二步：配置输出格式
    # 为什么要判断 handlers？防止同一个 logger 被多次配置（重复添加输出通道）
    if not logger.handlers:
        # StreamHandler = 输出到控制台（终端）
        # 也有 FileHandler = 输出到文件
        handler = logging.StreamHandler()

        # 定义每条日志长什么样：
        # %(asctime)s  → 时间
        # %(name)s     → logger的名字
        # %(levelname)s → 日志级别（INFO/DEBUG等）
        # %(message)s  → 你写的消息
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 把格式套到 handler 上
        handler.setFormatter(formatter)
        # 把 handler 加到 logger 上
        logger.addHandler(handler)

    # 返回配置好的 logger，调用方可以直接用
    return logger
