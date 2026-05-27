"""
Day05 - 强化学习：Q-Learning算法

重点：公式→代码翻译、defaultdict做Q表、状态离散化、ε-greedy代码实现

Q-Learning公式：Q(s,a) ← Q(s,a) + α[r + γ·max_a'Q(s',a') - Q(s,a)]
代码翻译见 QLearningAgent.update()
"""

import logging
from collections import defaultdict

import gymnasium as gym
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("rl_day05")


class QLearningAgent:
    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q表用defaultdict：访问未见过状态时自动创建zeros(n_actions)
        # 等价于：if state not in q_table: q_table[state] = np.zeros(n_actions)
        self.q_table: dict = defaultdict(lambda: np.zeros(n_actions))

    def discretize_state(self, state: np.ndarray) -> tuple:
        """连续状态→离散元组，作为Q表的key

        np.digitize返回value落在第几个bin，4维各6个bin → 状态空间 6^4 = 1296
        """
        bins = [
            np.linspace(-2.4, 2.4, 6),
            np.linspace(-3.0, 3.0, 6),
            np.linspace(-0.21, 0.21, 6),
            np.linspace(-2.5, 2.5, 6),
        ]
        return tuple(int(np.digitize(state[i], bins[i])) for i in range(len(state)))

    def choose_action(self, state: tuple) -> int:
        """ε-greedy：random() < epsilon → 随机探索，否则 argmax(Q[state])"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[state]))

    def update(self, state: tuple, action: int, reward: float, next_state: tuple, done: bool):
        """公式翻译：Q(s,a) += alpha * (target - Q(s,a))

        target = r + gamma * max Q(s')     (done=False)
        target = r                         (done=True, 无未来奖励)
        """
        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        td_error = target - current_q
        self.q_table[state][action] = current_q + self.alpha * td_error

    def decay_epsilon(self):
        """epsilon *= decay，不低于min"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(agent: QLearningAgent, n_episodes: int = 1000) -> list[float]:
    env = gym.make("CartPole-v1")
    rewards_history = []

    for episode in range(n_episodes):
        state, _ = env.reset()
        state = agent.discretize_state(state)
        total_reward = 0

        while True:
            action = agent.choose_action(state)
            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            next_state = agent.discretize_state(next_state_raw)
            done = terminated or truncated

            # 核心：每一步都更新Q表
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()
        rewards_history.append(total_reward)

        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            logger.info(
                "Episode %d/%d | 近100轮平均: %.1f | ε: %.3f | Q表大小: %d",
                episode + 1, n_episodes, avg_reward, agent.epsilon, len(agent.q_table),
            )

    env.close()
    return rewards_history


def evaluate(agent: QLearningAgent, n_episodes: int = 10) -> float:
    """评估时epsilon=0，纯greedy"""
    env = gym.make("CartPole-v1")
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    total_rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        state = agent.discretize_state(state)
        total_reward = 0

        while True:
            action = agent.choose_action(state)
            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            state = agent.discretize_state(next_state_raw)
            total_reward += reward
            if terminated or truncated:
                break

        total_rewards.append(total_reward)

    agent.epsilon = old_epsilon
    env.close()

    avg = np.mean(total_rewards)
    logger.info("评估: %d轮平均奖励 = %.1f", n_episodes, avg)
    return avg


def main() -> None:
    env = gym.make("CartPole-v1")
    agent = QLearningAgent(n_actions=env.action_space.n)
    env.close()

    logger.info("开始训练Q-Learning...")
    rewards = train(agent, n_episodes=1000)
    avg_reward = evaluate(agent, n_episodes=20)

    print("\n" + "=" * 60)
    print("  Q-Learning 训练结果")
    print("=" * 60)
    print(f"  前100轮平均: {np.mean(rewards[:100]):.1f}")
    print(f"  后100轮平均: {np.mean(rewards[-100:]):.1f}")
    print(f"  评估平均: {avg_reward:.1f}")
    print(f"  Q表大小: {len(agent.q_table)} 状态")
    print(f"  最终ε: {agent.epsilon:.3f}")


if __name__ == "__main__":
    main()
