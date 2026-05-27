"""
Day03 - LLM Multi-Agent 入门：API调用

学习目标：
1. 用 OpenAI API 调用大模型
2. 理解 system / user / assistant 三种角色
3. 工程化：配置管理 + 异常处理 + 日志记录

LLM调用核心概念：
- Prompt（提示词）：你发给模型的内容
- System：设定模型的角色和行为规则
- User：用户的问题
- Assistant：模型的回答
- Temperature：控制随机性（0=确定性，1=创造性）

真实项目中的LLM调用：
- 不硬编码API Key（用环境变量）
- 有异常处理（网络超时、额度用完等）
- 有日志记录（记录每次调用的输入输出）
"""

import logging
import os

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("llm_day03")


def demo_api_call():
    print("=" * 60)
    print("  LLM API 调用入门")
    print("=" * 60)

    # os.environ.get() 从环境变量读取API Key
    # 为什么不直接写在代码里？因为：
    # 1. 安全：代码可能被别人看到（提交到Git等），Key泄露会被盗用
    # 2. 灵活：不同环境（开发/测试/生产）用不同的Key
    # 3. .gitignore 里已经排除了 .env 文件，防止意外提交
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("""
  未检测到 OPENAI_API_KEY 环境变量

  设置方法（PowerShell）：
    $env:OPENAI_API_KEY = "sk-你的key"

  安全提醒：
    - 不要把API Key写在代码里
    - 不要提交到Git
    - .gitignore 里已经有 .env 了

  如果用其他兼容API（如DeepSeek/通义千问）：
    client = OpenAI(
        api_key="你的key",
        base_url="https://api.deepseek.com/v1"
    )
""")
        return None

    # OpenAI() 创建客户端，用来和API服务器通信
    client = OpenAI(api_key=api_key)
    logger.info("API客户端创建成功")

    try:
        # client.chat.completions.create() 是核心调用方法
        # 参数说明：
        #   model: 用哪个模型（gpt-4o-mini是便宜快速的模型）
        #   messages: 消息列表（对话历史）
        #   temperature: 0-1，控制回答的随机性
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                # system 消息：设定模型的角色和行为规则
                # 类比：面试前告诉候选人"你应聘的是运筹学岗位"
                {"role": "system", "content": "你是一个运筹学专家，用简洁的中文回答问题。"},
                # user 消息：用户的问题
                {"role": "user", "content": "什么是线性规划？用一句话解释。"},
            ],
            # temperature=0.3 偏确定性（适合事实性问题）
            # temperature=0.7 偏创造性（适合写作）
            # temperature=1.0 很随机（适合头脑风暴）
            temperature=0.3,
        )

        # response 结构：
        # response.choices[0]  # 第一个回答（通常只有一个）
        # .message.content      # 回答的文本内容
        answer = response.choices[0].message.content
        logger.info("API调用成功")
        print(f"\n  模型回答: {answer}")
        return answer

    # 异常处理：网络问题、API额度用完、模型不存在等
    except Exception as e:
        logger.error("API调用失败: %s", e)
        return None


def demo_message_roles():
    print("\n" + "=" * 60)
    print("  三种消息角色")
    print("=" * 60)
    print("""
messages = [
    {"role": "system",    "content": "你是一个..."},   ← 设定角色
    {"role": "user",      "content": "用户的问题"},     ← 用户输入
    {"role": "assistant", "content": "之前的回答"},     ← 模型历史回答
]

system：告诉模型"你是谁、怎么回答"
  - "你是运筹学专家" → 回答更专业
  - "你是Python老师" → 回答更教学化
  - "用中文回答" → 控制语言

user：用户的问题
  - "什么是线性规划？"

assistant：多轮对话时，把之前的回答也传进去
  - 这样模型知道之前聊了什么

temperature：
  - 0.0 → 每次回答一样（适合事实性问题）
  - 0.7 → 有一定随机性（适合创意写作）
  - 1.0 → 很随机（适合头脑风暴）
""")


def demo_engineering_pattern():
    print("=" * 60)
    print("  工程化LLM调用模式")
    print("=" * 60)
    print("""
真实项目中的LLM调用不是随便写几句，而是：

1. 配置管理
   API Key 从环境变量读取
   model / temperature 从配置文件读取

2. 异常处理
   网络超时 → 重试
   额度用完 → 降级到备用模型
   API变更 → 日志记录

3. 日志记录
   记录每次调用的输入输出
   方便调试和审计

4. Prompt模板
   不硬编码prompt，用模板变量

   template = "请将以下{source_lang}文本翻译成{target_lang}: {text}"
   prompt = template.format(source_lang="中文", target_lang="英文", text="你好")

5. 多轮对话管理
   维护一个消息列表，每次把新消息append进去
   超过token限制时，裁剪最早的消息
""")


def main() -> None:
    demo_api_call()
    demo_message_roles()
    demo_engineering_pattern()


if __name__ == "__main__":
    main()
