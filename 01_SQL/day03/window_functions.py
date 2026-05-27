"""
Day03 - SQL进阶：窗口函数

学习目标：
1. 用 SQLAlchemy 创建内存数据库，不需要装 MySQL/PostgreSQL
2. 窗口函数 OVER() 的语法和用法
3. 真实项目中窗口函数的使用场景

窗口函数是什么？
- 普通聚合（GROUP BY）：把多行变成一行
- 窗口函数：不改变行数，每行都能看到"窗口内"的聚合结果

类比：
- GROUP BY = 把一个班的成绩算出平均分，只剩一行
- 窗口函数 = 每个学生旁边写上班平均分，行数不变
"""

import pandas as pd
from sqlalchemy import create_engine, text


def setup_database() -> "sqlalchemy.engine.Engine":
    # sqlite:///:memory: 表示创建一个内存中的SQLite数据库
    # 不需要安装任何数据库软件，程序结束数据就消失，适合学习和测试
    # 真实项目中会写成: create_engine("mysql+pymysql://user:pass@host:3306/db")
    engine = create_engine("sqlite:///:memory:", echo=False)

    create_table_sql = """
    CREATE TABLE employees (
        id INTEGER PRIMARY KEY,
        name TEXT,
        department TEXT,
        salary REAL,
        hire_date TEXT
    )
    """

    insert_sql = """
    INSERT INTO employees (name, department, salary, hire_date) VALUES
        ('张三', '技术部', 15000, '2021-03-15'),
        ('李四', '技术部', 18000, '2020-06-01'),
        ('王五', '技术部', 12000, '2022-01-10'),
        ('赵六', '市场部', 13000, '2021-09-20'),
        ('钱七', '市场部', 16000, '2019-11-05'),
        ('孙八', '市场部', 11000, '2023-02-14'),
        ('周九', '财务部', 14000, '2020-08-22'),
        ('吴十', '财务部', 17000, '2018-04-30'),
        ('郑十一', '财务部', 12500, '2022-07-18'),
        ('冯十二', '技术部', 20000, '2019-01-01')
    """

    # with 语句：自动管理连接，用完自动关闭（即使出错也会关闭）
    # 类比：借书，with保证你一定会还
    with engine.connect() as conn:
        # text() 把SQL字符串包装成SQLAlchemy能执行的对象
        conn.execute(text(create_table_sql))
        conn.execute(text(insert_sql))
        # commit() 提交事务，数据才真正写入
        # 不commit的话，数据只在内存里，关闭连接就丢了
        conn.commit()

    return engine


def run_query(engine, sql: str, title: str = "") -> pd.DataFrame:
    # 打印标题和SQL语句，方便看每步在干什么
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"SQL: {sql}\n")
    # pd.read_sql 直接把SQL查询结果转成DataFrame（表格），非常好用
    df = pd.read_sql(sql, engine)
    # to_string(index=False) 打印表格，不显示行号
    print(df.to_string(index=False))
    print()
    return df


def main() -> None:
    engine = setup_database()

    # === 1. 基础查询回顾 ===
    run_query(
        engine,
        "SELECT * FROM employees",
        "1. 基础查询：所有员工",
    )

    # === 2. GROUP BY 聚合（对比用） ===
    # GROUP BY 把多行聚合成一行：10个员工变成3行（3个部门）
    run_query(
        engine,
        """
        SELECT department, AVG(salary) as avg_salary, COUNT(*) as cnt
        FROM employees
        GROUP BY department
        """,
        "2. GROUP BY：每个部门的平均工资（行数变少了）",
    )

    # === 3. 窗口函数：OVER() ===
    # OVER() 括号里什么都不写 = 窗口是整张表
    # 结果：每行旁边都显示全公司的平均工资，行数不变（还是10行）
    # 对比上面的GROUP BY：那里只剩3行，这里还是10行
    run_query(
        engine,
        """
        SELECT name, department, salary,
               AVG(salary) OVER() as company_avg
        FROM employees
        """,
        "3. 窗口函数 OVER()：每行旁边显示全公司平均工资（行数不变）",
    )

    # === 4. PARTITION BY：分组窗口 ===
    # PARTITION BY department = 按部门分组，每个部门各自算平均
    # 类比：GROUP BY是"合并同类项"，PARTITION BY是"分组但不合并"
    run_query(
        engine,
        """
        SELECT name, department, salary,
               AVG(salary) OVER(PARTITION BY department) as dept_avg
        FROM employees
        """,
        "4. PARTITION BY：每行旁边显示本部门平均工资",
    )

    # === 5. ROW_NUMBER：排名 ===
    # ROW_NUMBER() 给每行编个号，不会并列
    # PARTITION BY department = 在每个部门内部分别排名
    # ORDER BY salary DESC = 按工资从高到低排
    run_query(
        engine,
        """
        SELECT name, department, salary,
               ROW_NUMBER() OVER(PARTITION BY department ORDER BY salary DESC) as dept_rank
        FROM employees
        """,
        "5. ROW_NUMBER：部门内工资排名",
    )

    # === 6. RANK vs DENSE_RANK ===
    # RANK()：并列时跳号（1,2,2,4）  ← 两个人并列第2，下一个是第4
    # DENSE_RANK()：并列时不跳号（1,2,2,3）  ← 两个人并列第2，下一个是第3
    # ROW_NUMBER()：不并列（1,2,3,4）  ← 每个人不同名次
    # 当前数据没有并列工资，所以三者结果一样，但概念要记住
    run_query(
        engine,
        """
        SELECT name, department, salary,
               RANK() OVER(ORDER BY salary DESC) as rank_val,
               DENSE_RANK() OVER(ORDER BY salary DESC) as dense_rank_val,
               ROW_NUMBER() OVER(ORDER BY salary DESC) as row_num
        FROM employees
        """,
        "6. RANK vs DENSE_RANK vs ROW_NUMBER（有并列时行为不同）",
    )

    # === 7. LAG / LEAD：前后行对比 ===
    # LAG(salary, 1) = 往前看1行（前一个入职的人的工资）
    # LEAD(salary, 1) = 往后看1行（后一个入职的人的工资）
    # 真实场景：算环比增长（这个月vs上个月）、同比（今年vs去年）
    # 第一行没有"前一行"，所以LAG返回NULL；最后一行没有"后一行"，LEAD返回NULL
    run_query(
        engine,
        """
        SELECT name, department, salary, hire_date,
               LAG(salary, 1) OVER(PARTITION BY department ORDER BY hire_date) as prev_salary,
               LEAD(salary, 1) OVER(PARTITION BY department ORDER BY hire_date) as next_salary
        FROM employees
        """,
        "7. LAG/LEAD：同部门前后入职的人的工资",
    )

    # === 8. 累计求和 ===
    # SUM() OVER(ORDER BY ...) = 从第一行累加到当前行
    # 真实场景：月度累计销售额、年度累计利润
    # 每一行的running_total = 从部门最早入职的人到当前这个人的工资总和
    run_query(
        engine,
        """
        SELECT name, department, salary, hire_date,
               SUM(salary) OVER(PARTITION BY department ORDER BY hire_date) as running_total
        FROM employees
        """,
        "8. 累计求和：按入职时间累计部门工资总额",
    )

    # === 总结 ===
    print("=" * 60)
    print("  窗口函数语法总结")
    print("=" * 60)
    print("""
函数名() OVER(
    PARTITION BY 分组字段      -- 可选，类似 GROUP BY 但不减少行数
    ORDER BY 排序字段           -- 可选，排序后计算
    ROWS/RANGE BETWEEN ...     -- 可选，定义窗口范围
)

常用窗口函数：
  聚合类：SUM / AVG / COUNT / MAX / MIN
  排名类：ROW_NUMBER / RANK / DENSE_RANK
  偏移类：LAG(列, n) / LEAD(列, n)
  取值类：FIRST_VALUE / LAST_VALUE / NTH_VALUE
""")


if __name__ == "__main__":
    main()
