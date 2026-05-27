"""
Day05 - LLM Multi-Agent：多轮对话 + Function Calling

学习目标：
1. 多轮对话管理：维护消息列表，让LLM记住上下文
2. Function Calling：让LLM调用外部工具（查数据库、算数学等）
3. 工程化：对话管理类 + 工具注册机制

多轮对话是什么？
- 单轮：问一个问题，回答一个答案，互不相关
- 多轮：像聊天一样，LLM记得之前说了什么

Function Calling是什么？
- LLM本身只能生成文字，不能执行操作
- Function Calling让LLM"告诉"你想调用什么函数
- 你的代码执行函数，把结果返回给LLM
- LLM根据结果继续回答

类比：
- LLM = 大脑（只会想，不会动手）
- Function Calling = 大脑指挥手去操作工具
- 比如你问"北京天气怎么样"，LLM自己不知道，但它可以"调用天气API"
"""

import json
import logging
import math
import os
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("llm_day05")


# ============================================================
# 1. 工具定义：LLM可以调用的函数
# ============================================================

# 工具定义遵循OpenAI的Function Calling格式
# 每个工具需要：name（函数名）、description（描述）、parameters（参数schema）
# LLM根据这些信息决定调用哪个函数、传什么参数

TOOLS = [
    {
        "type": "function",
        "function": {
            # name: 函数名，LLM用这个名字调用
            "name": "calculate",
            # description: 告诉LLM这个函数能干什么
            # 写得越清楚，LLM越能正确调用
            "description": "执行数学计算，支持加减乘除、幂运算、三角函数等",
            # parameters: 参数的JSON Schema
            # LLM根据这个schema生成参数
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2+3*4' 或 'sqrt(16)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_warehouse_info",
            "description": "查询仓库信息，包括库存和位置",
            "parameters": {
                "type": "object",
                "properties": {
                    "warehouse_id": {
                        "type": "string",
                        "description": "仓库编号，如 W1, W2",
                    }
                },
                "required": ["warehouse_id"],
            },
        },
    },
]


# 模拟数据库：仓库信息
WAREHOUSE_DB = {
    "W1": {"name": "北京仓", "inventory": 1500, "city": "北京"},
    "W2": {"name": "上海仓", "inventory": 2300, "city": "上海"},
    "W3": {"name": "广州仓", "inventory": 800, "city": "广州"},
    "W4": {"name": "成都仓", "inventory": 1200, "city": "成都"},
}


def execute_tool(function_name: str, arguments: dict) -> str:
    """
    工具执行器：根据函数名和参数，执行对应的函数

    这是Function Calling的核心：
    1. LLM决定调用哪个函数、传什么参数
    2. 你的代码实际执行函数
    3. 把结果返回给LLM

    工程化要点：
    - 用字典映射函数名到实际函数（工具注册模式）
    - 有异常处理（函数执行可能出错）
    - 返回字符串（LLM只能处理文本）
    """
    try:
        if function_name == "calculate":
            # eval() 执行数学表达式
            # 安全起见，只允许数学函数
            expression = arguments["expression"]
            # 把数学函数注入命名空间
            safe_dict = {
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "pow": pow,
                "abs": abs,
                "pi": math.pi,
            }
            # eval() 执行数学表达式
            # 参数1: expression - 要执行的表达式字符串，如 "sqrt(16) + 5"
            # 参数2: {"__builtins__": {}} - 禁止访问内置函数（安全限制，防止执行危险代码如 __import__('os').system('rm -rf /')）
            # 这是一个Python的安全特性！eval()默认可以访问所有内置函数，非常危险
            # 通过把__builtins__设为空字典，我们关掉了这扇"后门"
            # 这样即使有人输入恶意代码，也无法执行系统命令或导入模块
            # 参数3: safe_dict - 允许使用的安全数学函数和常量（白名单机制）
            # 这样即使有人输入恶意代码，也只能调用我们允许的数学函数
            result = eval(expression, {"__builtins__": {}}, safe_dict)

            # 把计算结果转成JSON字符串返回
            # json.dumps: 把Python字典变成JSON字符串
            # {"result": result} - 打包成字典格式，比如 {"result": 17.0}
            # ensure_ascii=False: 允许中文正常显示，不用转义成\u编码
            return json.dumps({"result": result}, ensure_ascii=False)

        elif function_name == "get_warehouse_info":
            warehouse_id = arguments["warehouse_id"]
            if warehouse_id in WAREHOUSE_DB:
                info = WAREHOUSE_DB[warehouse_id]
                return json.dumps(info, ensure_ascii=False)
            else:
                return json.dumps({"error": f"仓库 {warehouse_id} 不存在"}, ensure_ascii=False)

        else:
            return json.dumps({"error": f"未知函数: {function_name}"}, ensure_ascii=False)

    except Exception as e:
        logger.error("工具执行失败: %s, 参数: %s, 错误: %s", function_name, arguments, e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 2. 对话管理类
# ============================================================

@dataclass
class ConversationManager:
    """
    多轮对话管理器

    工程化要点：
    - 消息列表维护（append新消息）
    - system prompt设定角色
    - token限制管理（超过限制裁剪最早的消息）
    - 工具调用循环（LLM说调工具 → 执行 → 结果返回LLM → LLM继续回答）
    """
    system_prompt: str = "你是一个运筹学和数据分析助手，用中文回答问题。当需要计算或查询数据时，使用提供的工具。"
    max_messages: int = 20  # 最多保留20条消息，防止token超限
    messages: list = field(default_factory=list)

    def __post_init__(self):
        # 初始化时加入system消息
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def add_user_message(self, content: str):
        """添加用户消息"""
        self.messages.append({"role": "user", "content": content})
        self._trim_messages()

    def add_assistant_message(self, content: str):
        """添加助手消息"""
        self.messages.append({"role": "assistant", "content": content})
        self._trim_messages()

    def add_tool_result(self, tool_call_id: str, result: str):
        """
        添加工具调用结果

        tool_call_id: 对应LLM返回的tool_call的id
        result: 工具执行的返回值

        这个消息的role是"tool"，告诉LLM"这是你调用的函数的结果"
        """
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result,
        })

    def _trim_messages(self):
        """
        裁剪消息列表，防止超过token限制

        策略：保留system消息 + 最近的N条消息
        真实项目中会根据token数裁剪，这里简化为按条数
        """
        if len(self.messages) > self.max_messages:
            # 保留system消息（第一条）+ 最近的N-1条
            system_msg = self.messages[0]
            recent_msgs = self.messages[-(self.max_messages - 1):]
            self.messages = [system_msg] + recent_msgs

    def get_messages(self) -> list:
        """获取当前消息列表（传给API的）"""
        return self.messages


# ============================================================
# 3. 完整的LLM调用 + Function Calling循环
# ============================================================

def chat_with_tools(user_input: str, conv: ConversationManager) -> str:
    """
    带工具调用的对话

    完整流程：
    1. 用户输入 → 加入消息列表
    2. 调用LLM API
    3. 如果LLM返回tool_calls → 执行工具 → 结果返回LLM → 重复2
    4. 如果LLM返回普通文本 → 返回给用户

    这个循环很重要：LLM可能连续调用多个工具
    比如："比较北京仓和上海仓的库存" → 调用两次get_warehouse_info
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return "未检测到OPENAI_API_KEY，请先设置环境变量"

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    # 添加用户消息
    conv.add_user_message(user_input)

    # 工具调用循环（最多3轮，防止无限循环）
    max_rounds = 3
    for round_idx in range(max_rounds):
        logger.info("API调用 (第%d轮), 消息数: %d", round_idx + 1, len(conv.get_messages()))

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=conv.get_messages(),
            tools=TOOLS,          # 告诉LLM有哪些工具可以用
            temperature=0.3,
        )

        message = response.choices[0].message

        # 情况1：LLM要调用工具
        if message.tool_calls:
            # 先把LLM的tool_call消息加入历史（必须加！否则下一轮API不知道之前调了什么）
            conv.messages.append(message)

            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                # LLM生成的参数是JSON字符串，需要解析
                arguments = json.loads(tool_call.function.arguments)

                logger.info("工具调用: %s(%s)", function_name, arguments)

                # 执行工具
                result = execute_tool(function_name, arguments)
                logger.info("工具结果: %s", result)

                # 把结果加入消息列表
                conv.add_tool_result(tool_call.id, result)

            # 继续循环，让LLM看到工具结果后继续回答
            continue

        # 情况2：LLM直接回答（不需要调工具）
        else:
            conv.add_assistant_message(message.content)
            return message.content

    return "工具调用轮次超限"


# ============================================================
# 4. 演示（不需要API Key也能看代码逻辑）
# ============================================================

def demo_without_api():
    """
    不需要API Key的演示：展示Function Calling的流程
    """
    print("=" * 60)
    print("  Function Calling 流程演示")
    print("=" * 60)

    # 模拟用户提问
    user_questions = [
        "北京仓的库存是多少？",
        "帮我算一下 sqrt(144) + 3 * 5",
    ]

    for question in user_questions:
        print(f"\n  用户: {question}")
        print(f"  → LLM分析: 需要调用工具")

        # 模拟LLM决定调用什么工具
        if "仓" in question:
            function_name = "get_warehouse_info"
            arguments = {"warehouse_id": "W1"}
        else:
            function_name = "calculate"
            arguments = {"expression": "sqrt(144) + 3 * 5"}

        print(f"  → LLM决定调用: {function_name}({arguments})")

        # 执行工具
        result = execute_tool(function_name, arguments)
        print(f"  → 工具返回: {result}")

        # 模拟LLM根据结果回答
        result_data = json.loads(result)
        if function_name == "get_warehouse_info":
            print(f"  → LLM回答: {result_data['name']}的库存是{result_data['inventory']}件。")
        else:
            print(f"  → LLM回答: 计算结果是{result_data['result']}。")


def demo_conversation_manager():
    """
    对话管理器演示
    """
    print("\n" + "=" * 60)
    print("  多轮对话管理演示")
    print("=" * 60)

    conv = ConversationManager()

    # 模拟多轮对话
    conv.add_user_message("什么是线性规划？")
    conv.add_assistant_message("线性规划是优化问题的一种，目标是在线性约束下最大化或最小化线性目标函数。")

    conv.add_user_message("给我举个例子")
    conv.add_assistant_message("比如工厂生产计划：最大化利润，受限于机器时间和原料约束。")

    conv.add_user_message("那刚才说的优化问题是什么？")
    # LLM能看到之前的消息，所以它知道"刚才说的"是什么

    print(f"  消息列表 ({len(conv.get_messages())} 条):")
    for msg in conv.get_messages():
        role = msg["role"]
        content = msg["content"][:50]
        print(f"    [{role}] {content}...")

    print(f"\n  关键：第3个问题'那刚才说的'，LLM能理解指的是'线性规划'")
    print(f"  因为消息列表里有之前的对话历史")


def main() -> None:
    demo_without_api()
    demo_conversation_manager()

    print("\n" + "=" * 60)
    print("  Function Calling 总结")
    print("=" * 60)
    print("""
完整流程：
    1. 用户提问
    2. LLM分析：需要调工具吗？
       - 不需要 → 直接回答
       - 需要 → 返回tool_calls（函数名+参数）
    3. 你的代码执行工具，拿到结果
    4. 把结果返回给LLM
    5. LLM根据结果继续回答（可能再调工具）
    6. 循环直到LLM给出最终回答

工程化要点：
    - 工具定义：name + description + parameters schema
    - 工具注册：函数名 → 实际函数的映射
    - 对话管理：维护消息列表，token限制裁剪
    - 异常处理：工具执行可能出错
    - 循环上限：防止LLM无限调工具

这就是Multi-Agent的基础！
    - 一个Agent = 一个LLM + 一组工具
    - 多个Agent协作 = 多个LLM各自有工具，互相通信
""")


if __name__ == "__main__":
    main()
