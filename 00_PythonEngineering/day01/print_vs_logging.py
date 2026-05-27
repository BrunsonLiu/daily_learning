"""
Day01 - 对比 print 和 logging 的区别

这个文件演示：为什么不用 print，为什么要用 logging
"""

import logging
from logger import setup_logger


logger = setup_logger("compare", level=logging.DEBUG)


def compare_print_vs_logging():
    print("=" * 60)
    print("对比：print vs logging")
    print("=" * 60)

    print("\n【用 print 的输出】")
    print("程序开始了")
    print("加载数据...")
    print("模型跑完了，结果: 42")
    print("出错了！")
    print("程序结束")

    print("\n【用 logging 的输出】")
    logger.debug("程序开始")
    logger.info("加载数据...")
    logger.info("模型跑完了，结果: %d", 42)
    logger.warning("数据量偏小，结果可能不稳定")
    logger.error("出错了！")

    print("\n" + "=" * 60)
    print("区别分析")
    print("=" * 60)

    print("""
用 print 的问题：
  1. 所有输出长得一样，分不清哪个是正常日志，哪个是报错
  2. 没法按级别过滤（想看ERROR但不想看INFO？做不到）
  3. 没有时间和来源模块信息
  4. 上线后想关调试信息？只能一行行删print

用 logging 的好处：
  1. 有级别（DEBUG/INFO/WARNING/ERROR），一目了然
  2. 可以设置只显示某个级别以上（比如生产环境只看WARNING+）
  3. 自动带时间、模块名
  4. 可以输出到文件，不只是控制台
  5. 不用时改一个级别就行，不用删代码
""")


if __name__ == "__main__":
    compare_print_vs_logging()
