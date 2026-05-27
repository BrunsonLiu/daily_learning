"""
Day04 - SQL进阶：CTE + 子查询 + 实战业务查询

学习目标：
1. CTE (Common Table Expression)：WITH ... AS 语法
2. 子查询：在查询里嵌套查询
3. 真实业务场景：连续活跃用户、留存率、Top-N

CTE是什么？
- CTE = 临时结果集，只在当前查询中有效
- 可以理解为"给子查询取个名字"，让代码更易读
- 类比：写论文时先定义缩写（GDP=国内生产总值），后面直接用GDP

CTE vs 子查询 vs 临时表：
- 子查询：嵌套在SQL里，层层嵌套很难读
- CTE：把子查询提到前面，取个名字，代码清晰
- 临时表：存到数据库里，多个查询都能用，但要手动删除
"""

import pandas as pd
from sqlalchemy import create_engine, text


def setup_database() -> "sqlalchemy.engine.Engine":
    engine = create_engine("sqlite:///:memory:", echo=False)

    with engine.connect() as conn:
        # 用户行为日志表：记录用户每天是否活跃
        conn.execute(text("""
            CREATE TABLE user_actions (
                user_id INTEGER,
                action_date TEXT,
                action_type TEXT
            )
        """))
        # 插入模拟数据：10个用户，30天的行为记录
        conn.execute(text("""
            INSERT INTO user_actions (user_id, action_date, action_type) VALUES
                (1, '2025-01-01', 'login'), (1, '2025-01-02', 'login'), (1, '2025-01-03', 'login'),
                (1, '2025-01-05', 'login'), (1, '2025-01-06', 'login'),
                (2, '2025-01-01', 'login'), (2, '2025-01-02', 'login'), (2, '2025-01-04', 'login'),
                (2, '2025-01-07', 'login'), (2, '2025-01-08', 'login'),
                (3, '2025-01-01', 'login'), (3, '2025-01-03', 'login'), (3, '2025-01-05', 'login'),
                (3, '2025-01-07', 'login'),
                (4, '2025-01-01', 'login'), (4, '2025-01-02', 'login'), (4, '2025-01-03', 'login'),
                (4, '2025-01-04', 'login'), (4, '2025-01-05', 'login'),
                (5, '2025-01-02', 'login'), (5, '2025-01-04', 'login'), (5, '2025-01-06', 'login'),
                (6, '2025-01-01', 'login'), (6, '2025-01-08', 'login'),
                (7, '2025-01-03', 'login'), (7, '2025-01-04', 'login'), (7, '2025-01-05', 'login'),
                (7, '2025-01-06', 'login'), (7, '2025-01-07', 'login'),
                (8, '2025-01-01', 'login'), (8, '2025-01-02', 'login'),
                (9, '2025-01-05', 'login'), (9, '2025-01-06', 'login'), (9, '2025-01-07', 'login'),
                (10, '2025-01-01', 'login'), (10, '2025-01-03', 'login'), (10, '2025-01-05', 'login'),
                (10, '2025-01-07', 'login'), (10, '2025-01-08', 'login')
        """))

        # 订单表
        conn.execute(text("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                user_id INTEGER,
                product_name TEXT,
                amount REAL,
                order_date TEXT
            )
        """))
        conn.execute(text("""
            INSERT INTO orders (order_id, user_id, product_name, amount, order_date) VALUES
                (1, 1, '手机', 3999, '2025-01-01'),
                (2, 1, '耳机', 299, '2025-01-03'),
                (3, 2, '电脑', 6999, '2025-01-02'),
                (4, 2, '鼠标', 99, '2025-01-04'),
                (5, 2, '键盘', 399, '2025-01-07'),
                (6, 3, '平板', 2999, '2025-01-01'),
                (7, 4, '手机', 3999, '2025-01-02'),
                (8, 4, '手机壳', 49, '2025-01-02'),
                (9, 4, '充电器', 89, '2025-01-04'),
                (10, 5, '耳机', 299, '2025-01-02'),
                (11, 6, '电脑', 6999, '2025-01-01'),
                (12, 7, '平板', 2999, '2025-01-03'),
                (13, 7, '手机', 3999, '2025-01-05'),
                (14, 8, '鼠标', 99, '2025-01-01'),
                (15, 9, '键盘', 399, '2025-01-05'),
                (16, 10, '电脑', 6999, '2025-01-01'),
                (17, 10, '耳机', 299, '2025-01-05'),
                (18, 10, '手机壳', 49, '2025-01-08')
        """))
        conn.commit()

    return engine


def run_query(engine, sql: str, title: str = "") -> pd.DataFrame:
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"SQL:\n{sql}\n")
    df = pd.read_sql(sql, engine)
    print(df.to_string(index=False))
    print()
    return df


def main() -> None:
    engine = setup_database()

    # ============================================================
    # 1. 基础CTE：WITH ... AS
    # ============================================================
    # CTE语法：
    #   WITH 临时表名 AS (
    #       SELECT ...
    #   )
    #   SELECT ... FROM 临时表名
    #
    # 好处：把复杂查询拆成多步，每步取个名字，代码可读性大幅提升
    # 对比子查询的写法在下面第2个例子展示

    run_query(
        engine,
        """
        -- 第1步：算出每个用户的总消费金额（CTE）
        WITH user_total AS (
            SELECT user_id, SUM(amount) as total_amount, COUNT(*) as order_count
            FROM orders
            GROUP BY user_id
        )
        -- 第2步：从CTE中筛选高价值用户
        SELECT user_id, total_amount, order_count
        FROM user_total
        WHERE total_amount > 1000
        ORDER BY total_amount DESC
        """,
        "1. 基础CTE：高价值用户（总消费>1000）",
    )

    # ============================================================
    # 2. CTE vs 子查询对比
    # ============================================================
    # 同样的需求，用子查询写：嵌套在FROM里，很难读
    # 用CTE写：逻辑平铺，一目了然

    run_query(
        engine,
        """
        -- 子查询写法：从里往外读，先看括号里的
        SELECT user_id, total_amount, order_count
        FROM (
            SELECT user_id, SUM(amount) as total_amount, COUNT(*) as order_count
            FROM orders
            GROUP BY user_id
        ) AS sub
        WHERE total_amount > 1000
        ORDER BY total_amount DESC
        """,
        "2. 子查询写法（同样的结果，但可读性差）",
    )

    # ============================================================
    # 3. 多个CTE串联
    # ============================================================
    # WITH cte1 AS (...), cte2 AS (...)  逗号分隔多个CTE
    # 后面的CTE可以引用前面的CTE
    # 真实项目中经常这样：先算基础指标，再算衍生指标

    run_query(
        engine,
        """
        WITH
        -- CTE1：每个用户的总消费
        user_spending AS (
            SELECT user_id, SUM(amount) as total_amount
            FROM orders
            GROUP BY user_id
        ),
        -- CTE2：所有用户的平均消费（引用CTE1的结果）
        avg_spending AS (
            SELECT AVG(total_amount) as avg_amount
            FROM user_spending
        )
        -- 最终查询：找出高于平均消费的用户
        SELECT s.user_id, s.total_amount, a.avg_amount,
               ROUND(s.total_amount / a.avg_amount, 2) as ratio
        FROM user_spending s
        CROSS JOIN avg_spending a
        WHERE s.total_amount > a.avg_amount
        ORDER BY s.total_amount DESC
        """,
        "3. 多CTE串联：高于平均消费的用户",
    )

    # ============================================================
    # 4. 实战：连续活跃用户（经典面试题）
    # ============================================================
    # 问题：找出连续3天以上活跃的用户
    # 思路：
    #   1. 给每个用户的活跃日期排序（ROW_NUMBER）
    #   2. 用日期减去排序号 → 连续日期会得到相同的值
    #   3. 按相同值分组，计数>=3就是连续活跃
    #
    # 这道题的核心技巧：日期 - 排序号 = 连续日期分组键
    #   1月1日 - 1 = 12月31日
    #   1月2日 - 2 = 12月31日  ← 同一组！
    #   1月3日 - 3 = 12月31日  ← 同一组！
    #   1月5日 - 4 = 1月1日    ← 不同组

    run_query(
        engine,
        """
        WITH daily_active AS (
            -- 去重：每个用户每天只算一次
            SELECT DISTINCT user_id, action_date
            FROM user_actions
        ),
        ranked AS (
            -- 给每个用户的活跃日期排序
            SELECT user_id, action_date,
                   ROW_NUMBER() OVER(PARTITION BY user_id ORDER BY action_date) as rn
            FROM daily_active
        ),
        grouped AS (
            -- 核心：日期 - 排序号 = 连续分组键
            -- 连续的日期减去连续的序号，结果相同
            SELECT user_id, action_date,
                   DATE(action_date, '-' || rn || ' days') as group_key
            FROM ranked
        )
        -- 连续3天以上活跃的用户
        SELECT user_id, COUNT(*) as consecutive_days
        FROM grouped
        GROUP BY user_id, group_key
        HAVING COUNT(*) >= 3
        ORDER BY consecutive_days DESC
        """,
        "4. 连续活跃用户（经典面试题：连续3天以上活跃）",
    )

    # ============================================================
    # 5. 实战：用户留存率
    # ============================================================
    # 留存率 = 第N天还活跃的用户数 / 第1天活跃的用户数
    # 这是互联网公司最核心的指标之一
    #
    # Day1留存：第二天还来的用户比例
    # Day7留存：第7天还来的用户比例

    run_query(
        engine,
        """
        WITH
        -- 每个用户的首次活跃日期
        first_day AS (
            SELECT user_id, MIN(action_date) as first_date
            FROM user_actions
            GROUP BY user_id
        ),
        -- 每个用户的后续活跃日期
        user_days AS (
            SELECT DISTINCT f.user_id, f.first_date, a.action_date,
                   -- JULIANDAY是SQLite的日期函数，把日期转成儒略日（Julian Day）
                   -- 儒略日是从公元前4713年1月1日中午开始的天数计数
                   -- 两个日期转成儒略日后相减，就得到相差的天数
                   CAST(JULIANDAY(a.action_date) - JULIANDAY(f.first_date) AS INTEGER) as day_diff
            FROM first_day f
            JOIN user_actions a ON f.user_id = a.user_id
        )
        -- 按首次活跃日期分组，算每个留存天的留存率
        SELECT first_date,
               COUNT(DISTINCT user_id) as day0_users,
               COUNT(DISTINCT CASE WHEN day_diff >= 1 THEN user_id END) as day1_retained,
               COUNT(DISTINCT CASE WHEN day_diff >= 7 THEN user_id END) as day7_retained,
               ROUND(
                   COUNT(DISTINCT CASE WHEN day_diff >= 1 THEN user_id END) * 100.0
                   / COUNT(DISTINCT user_id), 1
               ) as day1_rate,
               ROUND(
                   COUNT(DISTINCT CASE WHEN day_diff >= 7 THEN user_id END) * 100.0
                   / COUNT(DISTINCT user_id), 1
               ) as day7_rate
        FROM user_days
        GROUP BY first_date
        """,
        "5. 用户留存率（Day1留存 / Day7留存）",
    )

    # ============================================================
    # 6. 实战：每个用户消费最高的订单
    # ============================================================
    # Top-N问题：每个分组里取前N条
    # 用 ROW_NUMBER() + PARTITION BY 解决

    run_query(
        engine,
        """
        WITH ranked_orders AS (
            SELECT order_id, user_id, product_name, amount, order_date,
                   ROW_NUMBER() OVER(PARTITION BY user_id ORDER BY amount DESC) as rn
            FROM orders
        )
        -- rn=1 就是每个用户金额最高的订单
        SELECT user_id, product_name, amount, order_date
        FROM ranked_orders
        WHERE rn = 1
        ORDER BY amount DESC
        """,
        "6. 每个用户消费最高的订单（Top-1问题）",
    )

    # ============================================================
    # 总结
    # ============================================================
    print("=" * 60)
    print("  SQL进阶总结")
    print("=" * 60)
    print("""
CTE (WITH ... AS)：
  - 把子查询取个名字，代码更清晰
  - 多个CTE用逗号分隔，后面的可以引用前面的
  - 比子查询可读性好很多

子查询：
  - 嵌套在 FROM / WHERE / SELECT 里
  - 简单场景可以用，复杂场景用CTE替代

经典业务查询模式：
  - 连续活跃：日期 - ROW_NUMBER() = 分组键
  - 留存率：首次日期 + 日期差 + 条件计数
  - Top-N：ROW_NUMBER() + PARTITION BY + WHERE rn <= N
""")


if __name__ == "__main__":
    main()
