"""
Day03 - Python工程化：异常处理 + 测试

学习目标：
1. try/except/finally 异常处理（真实项目必须有的东西）
2. 自定义异常（让错误信息更清晰）
3. pytest 测试基础（保证代码质量）

为什么需要异常处理？
- 没有异常处理：程序一报错就崩了，用户看到一堆英文报错
- 有异常处理：程序报错时优雅地处理，给用户友好提示，记录日志

为什么需要测试？
- 手动测试：改了代码不知道有没有破坏旧功能
- 自动测试：跑一下就知道有没有问题
"""

import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("eng_day03")


# 自定义异常：继承 Exception，加一个 detail 字段存储额外信息
# 真实项目中，不同模块定义不同的异常类，方便区分错误来源
# 比如：SolverError（求解器错误）、DataError（数据错误）、ConfigError（配置错误）
class SolverError(Exception):
    def __init__(self, message: str, detail: dict | None = None):
        # detail 存储和错误相关的额外信息，方便调试
        # 比如 {"a": 10, "b": 0} 表示出错时的参数值
        self.detail = detail or {}
        # 调用父类 Exception 的 __init__，设置错误消息
        super().__init__(message)


def divide(a: float, b: float) -> float:
    # 主动检查可能出问题的情况，用 raise 抛出自定义异常
    # 比等Python自己报 ZeroDivisionError 更好，因为信息更明确
    if b == 0:
        raise SolverError("除数不能为零", detail={"a": a, "b": b})
    return a / b


def safe_divide(a: float, b: float) -> float | None:
    # try/except/finally 结构：
    # try: 尝试执行的代码
    # except: 出错时怎么处理
    # finally: 无论如何都执行（通常用来清理资源）
    try:
        result = divide(a, b)
        logger.info("计算结果: %.2f / %.2f = %.4f", a, b, result)
        return result
    # 捕获自定义异常：知道是"业务逻辑"出的错（除数为零）
    except SolverError as e:
        # e.detail 可以拿到出错时的详细信息
        logger.error("求解错误: %s, 详情: %s", e, e.detail)
        return None
    # 捕获类型错误：比如传了字符串进来
    # 多个except按顺序匹配，先匹配具体的，再匹配通用的
    except TypeError as e:
        logger.error("类型错误: %s", e)
        return None
    # finally 无论如何都会执行，即使try里return了也会执行
    # 常见用途：关闭文件、释放数据库连接、释放锁
    finally:
        logger.debug("safe_divide 执行完毕")


def read_config(path: str) -> dict:
    try:
        # with open() 自动管理文件句柄，用完自动关闭
        with open(path, encoding="utf-8") as f:
            import json
            return json.load(f)
    # FileNotFoundError: 文件不存在
    # 这种错误可以"优雅降级"——用默认配置继续运行
    except FileNotFoundError:
        logger.warning("配置文件不存在: %s，使用默认配置", path)
        return {"name": "default", "time_limit": 300}
    # json.JSONDecodeError: 文件存在但内容格式不对（不是合法JSON）
    # 这种错误比较严重，用 raise ... from e 重新抛出，让上层处理
    except json.JSONDecodeError as e:
        logger.error("配置文件格式错误: %s", e)
        # from e 保留原始异常的堆栈信息，方便调试
        raise SolverError("配置文件解析失败") from e


def main() -> None:
    print("=" * 60)
    print("  异常处理演示")
    print("=" * 60)

    print("\n--- 正常情况 ---")
    result = safe_divide(10, 3)
    print(f"  结果: {result}")

    print("\n--- 除零错误 ---")
    result = safe_divide(10, 0)
    print(f"  结果: {result}")

    print("\n--- 类型错误 ---")
    result = safe_divide("abc", 3)
    print(f"  结果: {result}")

    print("\n--- 文件不存在 ---")
    config = read_config("不存在的文件.json")
    print(f"  配置: {config}")

    print("\n" + "=" * 60)
    print("  异常处理总结")
    print("=" * 60)
    print("""
try/except/finally 结构：

    try:
        可能出错的代码
    except SpecificError as e:
        处理特定错误
    except Exception as e:
        处理其他错误
    finally:
        无论如何都执行（清理资源）

自定义异常：
    class MyError(Exception):
        def __init__(self, msg, detail=None):
            self.detail = detail
            super().__init__(msg)

    raise MyError("出错了", detail={"key": "value"})

原则：
    1. 不要裸 except（except:），要指定异常类型
    2. 自定义异常让错误信息更清晰
    3. 用 logging 记录错误，不要只 print
    4. finally 里做清理（关闭文件、释放连接）
""")


if __name__ == "__main__":
    main()
