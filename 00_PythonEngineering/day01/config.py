"""
Day01 - Python工程化基础

学习目标：
1. 理解真实项目的目录结构
2. 模块化代码组织（不是所有代码写在一个文件里）
3. 配置管理（不用硬编码）
4. 日志记录（不用print调试）
"""


from dataclasses import dataclass


@dataclass
class SolverConfig:
    name: str = "default_solver"
    time_limit: int = 300
    verbose: bool = True


def create_config(**kwargs) -> SolverConfig:
    return SolverConfig(**kwargs)
