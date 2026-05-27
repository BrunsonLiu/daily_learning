"""
Day03 - 强化学习入门：Gymnasium环境交互

重点：Gymnasium API、env.reset/step返回值、terminated vs truncated
"""

import logging

import gymnasium as gym
import numpy as np


def explore_env():
    """环境信息探索：observation_space / action_space"""
    logger = logging.getLogger("rl_day03")
    env = gym.make("CartPole-v1")

    # observation_space: Box([-4.8 -inf -0.42 -inf], [4.8 inf 0.42 inf], (4,), float32)
    # Box = 连续空间，4个维度，每维有上下界
    logger.info("观察空间: %s", env.observation_space)
    # action_space: Discrete(2) = {0, 1}
    logger.info("动作空间: %s", env.action_space)

    print("\n" + "=" * 60)
    print("  CartPole 环境信息")
    print("=" * 60)
    print(f"  观察空间: {env.observation_space}")
    print(f"  观察含义: [小车位置, 小车速度, 杆角度, 杆角速度]")
    print(f"  动作空间: {env.action_space}")
    print(f"  动作含义: 0=向左推, 1=向右推")
    print(f"  目标: 让杆子不倒，坚持越久奖励越高")
    print()


def random_policy_episode():
    """随机策略单轮：env.reset(seed=42)固定初始状态，env.step返回5个值"""
    logger = logging.getLogger("rl_day03")
    env = gym.make("CartPole-v1")

    # reset返回 (obs, info)，seed=42保证可复现
    obs, info = env.reset(seed=42)
    logger.info("初始观察: %s", obs)

    total_reward = 0
    step = 0

    # RL核心循环：选动作 → step → 得奖励 → 状态转移 → 判断done
    while True:
        action = env.action_space.sample()  # 随机动作
        # step返回: obs, reward, terminated, truncated, info
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1

        if step <= 5:
            logger.info(
                "步骤 %d: 动作=%d, 观察=%s, 奖励=%.0f, 结束=%s",
                step, action, np.round(obs, 2), reward, terminated,
            )

        # terminated: 任务失败（杆倒了）；truncated: 达到最大步数（CartPole默认500）
        if terminated or truncated:
            break

    logger.info("随机策略: %d步, 总奖励=%.0f", step, total_reward)
    env.close()

    print("=" * 60)
    print("  随机策略结果")
    print("=" * 60)
    print(f"  总步数: {step}")
    print(f"  总奖励: {total_reward}")
    print()


def simple_heuristic_policy():
    """启发式策略：杆往哪倒就往哪推，演示state→action映射"""
    logger = logging.getLogger("rl_day03")
    env = gym.make("CartPole-v1")
    obs, info = env.reset(seed=42)

    total_reward = 0
    step = 0

    while True:
        # obs[2]=杆角度：正数→右倒→右推(1)，负数→左倒→左推(0)
        action = 1 if obs[2] > 0 else 0
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1

        if terminated or truncated:
            break

    logger.info("启发式策略: %d步, 总奖励=%.0f", step, total_reward)
    env.close()

    print("=" * 60)
    print("  启发式策略结果（杆往哪倒就往哪推）")
    print("=" * 60)
    print(f"  总步数: {step}")
    print(f"  总奖励: {total_reward}")
    print()


def run_multiple_episodes(n: int = 10):
    """多轮对比：随机 vs 启发式，np.mean取平均"""
    env = gym.make("CartPole-v1")

    random_rewards = []
    heuristic_rewards = []

    for ep in range(n):
        obs, info = env.reset(seed=ep)
        total = 0
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
        random_rewards.append(total)

        obs, info = env.reset(seed=ep)
        total = 0
        while True:
            action = 1 if obs[2] > 0 else 0
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
        heuristic_rewards.append(total)

    env.close()

    print("=" * 60)
    print(f"  {n}轮对比结果")
    print("=" * 60)
    print(f"  随机策略   平均奖励: {np.mean(random_rewards):.1f}")
    print(f"  启发式策略 平均奖励: {np.mean(heuristic_rewards):.1f}")
    print()
    print("  启发式策略 > 随机策略 → 说明策略很重要！")
    print("  但启发式策略也不是最优的 → 需要RL算法来学习最优策略")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    explore_env()
    random_policy_episode()
    simple_heuristic_policy()
    run_multiple_episodes(10)


if __name__ == "__main__":
    main()
