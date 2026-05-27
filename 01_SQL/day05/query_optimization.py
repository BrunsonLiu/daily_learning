"""
Day05 - SQL进阶：查询优化 + 索引

学习目标：
1. 索引是什么、为什么能加速查询
2. EXPLAIN 查看执行计划
3. 什么时候该加索引、什么时候不该加
4. 真实项目中的SQL优化思路

索引是什么？
- 类比：书的目录。没有目录，找"第3章"要翻遍全书；有目录，直接翻到对应页
- 数据库索引：给某一列建一个"目录"，查询时不用扫描全表

索引的类型：
- 主键索引：PRIMARY KEY自动创建，唯一且不为空
- 唯一索引：UNIQUE，值不能重复
- 普通索引：INDEX，加速查询，允许重复
- 复合索引：多列组合的索引

什么时候加索引？
- WHERE条件里频繁使用的列 → 加
- JOIN连接的列 → 加
- ORDER BY排序的列 → 加
- 区分度高的列（如user_id） → 加

什么时候不加？
- 数据量很小的表（全表扫描也很快）
- 频繁更新的列（每次更新都要维护索引）
- 区分度低的列（如性别，只有2个值）
"""

# time 用来测量查询耗时
import time

# pandas 用来把SQL查询结果转成表格打印
import pandas as pd

# SQLAlchemy = Python连接数据库的工具
# create_engine 创建数据库连接
# text 把SQL字符串包装成能执行的对象
from sqlalchemy import create_engine, text

# 数据库文件路径
# 用文件数据库而不是内存数据库，因为索引效果在文件库上更明显
# "./data/" 表示当前目录下的data文件夹
# "sql_day05.db" 是SQLite数据库文件名
DB_PATH = "./data/sql_day05.db"


def setup_database() -> "sqlalchemy.engine.Engine":
    """
    创建测试数据：10万条订单记录

    这个函数干了什么？
    1. 创建SQLite数据库文件
    2. 创建orders表
    3. 用Python随机生成10万条数据插入
    4. 返回数据库连接（给后面的查询用）

    为什么要生成测试数据？
    - 要测索引效果，数据量要大
    - 100行看不出差异，10万行差异明显
    """
    # os 用来检查文件是否存在、删除文件
    import os

    # 如果数据库文件已经存在（上次运行留下的），先删掉
    # 这样可以保证每次运行数据一样，方便对比
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    # create_engine 创建数据库连接
    # sqlite:/// 表示SQLite文件数据库
    # f"sqlite:///{DB_PATH}" → "sqlite://./data/sql_day05.db"
    # echo=False 表示不打印SQLAlchemy自己生成的SQL语句
    engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)

    # 创建日志记录器，用于打印进度信息
    logger_info = __import__("logging").getLogger("sql_day05")

    # with engine.connect() as conn:
    # 打开数据库连接，用完后自动关闭（即使出错也会关闭）
    # conn = 数据库连接对象，相当于"打电话"建立了一条线路
    with engine.connect() as conn:

        # === 第1步：创建表 ===
        # conn.execute(text(sql)) 执行SQL语句
        # text() 把字符串包装成SQLAlchemy能识别的SQL对象
        # 这行SQL创建一个orders表，有6个字段：
        #   order_id: 订单号，自动递增（每次插入自动+1）
        #   user_id: 用户ID
        #   product_id: 商品ID
        #   amount: 金额（小数）
        #   order_date: 下单日期（文本格式）
        #   status: 订单状态（文本）
        conn.execute(text("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                product_id INTEGER,
                amount REAL,
                order_date TEXT,
                status TEXT
            )
        """))

        # === 第2步：批量插入10万条数据 ===
        # 用Python生成数据比用SQL循环快得多
        logger_info.info("生成10万条测试数据...")

        import random
        random.seed(42)  # 固定随机种子，保证每次运行数据一样

        batch_size = 10000  # 每批插入1万条（SQLite一次插入太多会慢）
        total_rows = 100000  # 总共10万条

        # 分批插入：0-9999, 10000-19999, 20000-29999, ...
        for batch_start in range(0, total_rows, batch_size):
            rows = []  # 存当前批次的SQL值部分

            # 生成当前批次的每一行数据
            for i in range(batch_start, min(batch_start + batch_size, total_rows)):
                user_id = random.randint(1, 10000)  # 1~10000的随机用户ID
                product_id = random.randint(1, 1000)  # 1~1000的随机商品ID
                amount = round(random.uniform(10, 9999), 2)  # 10~9999的随机金额，保留2位小数
                order_date = f"2025-{random.randint(1,12):02d}-{random.randint(1,28):02d}"  # 随机日期
                status = random.choice(["pending", "shipped", "delivered", "cancelled"])  # 随机状态

                # 拼成SQL值格式: (5000, 300, 1234.56, '2025-03-15', 'shipped')
                rows.append(f"({user_id}, {product_id}, {amount}, '{order_date}', '{status}')")

            # 拼接成完整SQL:
            # INSERT INTO orders (user_id, product_id, amount, order_date, status)
            # VALUES (1, 100, 100.00, '2025-01-01', 'shipped'), (2, 200, 200.00, ...), ...
            insert_sql = f"INSERT INTO orders (user_id, product_id, amount, order_date, status) VALUES {', '.join(rows)}"

            # 执行插入
            conn.execute(text(insert_sql))

        # commit() 提交事务
        # 如果不commit，数据不会真正写入数据库，关闭连接就丢了
        # 类比：编辑文档后点了保存，数据才真正存到硬盘
        conn.commit()
        logger_info.info("数据生成完成")

    # 返回数据库连接，给后面的查询函数用
    return engine


def measure_query(engine, sql: str, title: str = "") -> tuple[pd.DataFrame, float]:
    """
    执行SQL并测量耗时

    参数：
    - engine: 数据库连接
    - sql: 要执行的SQL语句
    - title: 打印标题（可选）

    返回：
    - (结果表格, 耗时秒数)

    工程化要点：
    - 测量查询性能是SQL优化的第一步
    - 不能凭感觉"慢不慢"，要用数据说话
    """
    # 如果有标题，打印标题和SQL语句
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"SQL: {sql.strip()}\n")

    # time.time() 获取当前时间（秒）
    start = time.time()

    # pd.read_sql 执行SQL并把结果转成DataFrame（表格）
    # 比手动处理查询结果方便得多
    df = pd.read_sql(sql, engine)

    # 再次获取时间，算差值
    elapsed = time.time() - start

    # 打印结果：多少行、花了多少毫秒
    print(f"  结果: {len(df)} 行, 耗时: {elapsed*1000:.1f} ms")

    # 如果结果不为空，打印前5行看看
    if len(df) > 0:
        print(df.head(5).to_string(index=False))
    print()

    # 返回结果表格和耗时，方便后面的代码对比
    return df, elapsed


def main():
    # 配置日志
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

    # 创建数据库和测试数据
    engine = setup_database()

    # ============================================================
    # 第1步：无索引查询（全表扫描）
    # ============================================================
    # 全表扫描 = 一行一行检查，10万行全看一遍
    # 类比：没有目录的书，找"第3章"要翻遍每一页

    # 执行查询，记录耗时
    df1, time1 = measure_query(
        engine,
        "SELECT * FROM orders WHERE user_id = 5000",
        "1. 无索引查询：按user_id查找（全表扫描）",
    )

    # ============================================================
    # 第2步：创建索引
    # ============================================================
    # CREATE INDEX 在user_id列上建索引
    # 索引的数据结构是B树，查询时用二分查找，O(log N)
    # 类比：给书加目录，以后找"第3章"直接翻目录
    print("=" * 60)
    print("  创建索引: CREATE INDEX idx_user_id ON orders(user_id)")
    print("=" * 60)

    with engine.connect() as conn:
        conn.execute(text("CREATE INDEX idx_user_id ON orders(user_id)"))
        conn.commit()
    print("  索引创建完成\n")

    # ============================================================
    # 第3步：有索引查询
    # ============================================================
    # 同样的查询，有索引后快很多
    # 类比：有目录的书，直接翻到对应页

    df2, time2 = measure_query(
        engine,
        "SELECT * FROM orders WHERE user_id = 5000",
        "2. 有索引查询：按user_id查找（索引扫描）",
    )

    # ============================================================
    # 第4步：对比
    # ============================================================
    print("=" * 60)
    print("  性能对比")
    print("=" * 60)
    print(f"  无索引: {time1*1000:.1f} ms")
    print(f"  有索引: {time2*1000:.1f} ms")
    if time2 > 0:
        print(f"  加速比: {time1/time2:.1f}x")
    print()

    # ============================================================
    # 第5步：EXPLAIN 查看执行计划
    # ============================================================
    # EXPLAIN QUERY PLAN 告诉你SQLite打算怎么执行这个查询
    # 关键信息：
    #   - SCAN TABLE = 全表扫描（慢）
    #   - SEARCH TABLE USING INDEX = 用索引查找（快）

    print("=" * 60)
    print("  EXPLAIN QUERY PLAN（查看执行计划）")
    print("=" * 60)

    # 有索引时的执行计划
    with engine.connect() as conn:
        result = conn.execute(text("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE user_id = 5000"))
        print("\n  有索引:")
        for row in result:
            print(f"    {row}")

    # 删掉索引，看对比
    with engine.connect() as conn:
        conn.execute(text("DROP INDEX idx_user_id"))
        conn.commit()

    with engine.connect() as conn:
        result = conn.execute(text("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE user_id = 5000"))
        print("\n  无索引:")
        for row in result:
            print(f"    {row}")

    # ============================================================
    # 第6步：复合索引
    # ============================================================
    # 当WHERE条件有多个列时，单列索引可能不够
    # 复合索引 = 多列组合的索引
    # 最左前缀原则：索引(A, B) 可以加速 WHERE A=? 和 WHERE A=? AND B=?
    # 但不能加速 WHERE B=? （跳过了最左列A）

    print("\n" + "=" * 60)
    print("  复合索引")
    print("=" * 60)

    with engine.connect() as conn:
        # 创建复合索引：user_id + status
        conn.execute(text("CREATE INDEX idx_user_status ON orders(user_id, status)"))
        conn.commit()

        # 这个查询能用复合索引（用了最左列user_id）
        result = conn.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM orders WHERE user_id = 5000 AND status = 'shipped'"
        ))
        print("\n  WHERE user_id=5000 AND status='shipped' (用复合索引):")
        for row in result:
            print(f"    {row}")

        # 这个查询不能用复合索引（跳过了最左列，只用了status）
        result = conn.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM orders WHERE status = 'shipped'"
        ))
        print("\n  WHERE status='shipped' (跳过最左列，不能用复合索引):")
        for row in result:
            print(f"    {row}")

    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 60)
    print("  SQL优化总结")
    print("=" * 60)
    print("""
1. 索引 = 数据库的"目录"，加速查询
2. 加索引的时机：
   - WHERE频繁使用的列
   - JOIN连接的列
   - ORDER BY排序的列
   - 区分度高的列（如user_id）
3. 不加索引的时机：
   - 小表（全表扫描也很快）
   - 频繁更新的列（维护索引有开销）
   - 区分度低的列（如性别，只有2个值）
4. 复合索引最左前缀原则：
   - INDEX(A, B) 能加速 WHERE A=? 和 WHERE A=? AND B=?
   - 不能加速 WHERE B=?
5. EXPLAIN QUERY PLAN 查看执行计划
   - SCAN TABLE = 全表扫描（慢）
   - SEARCH TABLE USING INDEX = 索引查找（快）
6. 优化步骤：
   - 先EXPLAIN看执行计划
   - 找到慢的查询
   - 加索引
   - 再EXPLAIN验证
""")


if __name__ == "__main__":
    main()
