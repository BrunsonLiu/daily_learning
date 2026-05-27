"""
Day06 - 强化学习：DQN（Deep Q-Network）

重点：Q表→神经网络的代码改造、ReplayBuffer实现、TargetNetwork、梯度裁剪
"""

import logging
import random
import numpy as np
from collections import deque
from dataclasses import dataclass, field

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("rl_day06_dqn")


@dataclass
class DQNConfig:
    env_name: str = "CartPole-v1"
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    batch_size: int = 64
    buffer_size: int = 10000
    target_update_freq: int = 100
    hidden_dim: int = 128
    max_episodes: int = 500
    solve_reward: float = 475.0
    grad_clip: float = 10.0             # 梯度裁剪阈值
    tau: float = 0.005                  # 软更新系数
    soft_update: bool = True            # 软更新 vs 硬更新


class ReplayBuffer:
    """deque(maxlen=N) 自动淘汰最老数据，random.sample打破时间相关性"""
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        # zip(*) 解包：[(s,a,r,s',d), ...] → ([s,...], [a,...], [r,...], ...)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """state → MLP → Q值 (每个动作一个Q值)"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: DQNConfig):
        self.config = config
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.epsilon = config.epsilon_start

        # 两个网络：主网络训练更新，目标网络延迟更新（稳定Q_target）
        self.q_network = QNetwork(state_dim, action_dim, config.hidden_dim)
        self.target_network = QNetwork(state_dim, action_dim, config.hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.lr)
        self.replay_buffer = ReplayBuffer(config.buffer_size)
        self.train_step = 0

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        # unsqueeze(0) → (1, state_dim)；no_grad → 不计算梯度
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_network(state_tensor)
            return int(q_values.argmax(dim=1))

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train(self):
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        # 1. 采样 + 转tensor
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.config.batch_size)
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        # 2. Q_pred: 主网络预测，gather取当前动作的Q值
        q_values = self.q_network(states)                         # (batch, action_dim)
        q_pred = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # (batch,)

        # 3. Q_target: 目标网络预测，no_grad阻断梯度
        with torch.no_grad():
            max_next_q = self.target_network(next_states).max(dim=1).values  # (batch,)
            q_target = rewards + (1 - dones) * self.config.gamma * max_next_q

        # 4. 反向传播
        loss = nn.functional.mse_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪：DQN中Q_target波动大时梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.grad_clip)
        self.optimizer.step()

        # 5. 目标网络更新
        self.train_step += 1
        if self.config.soft_update:
            for target_p, local_p in zip(self.target_network.parameters(), self.q_network.parameters()):
                target_p.data.copy_(self.config.tau * local_p.data + (1 - self.config.tau) * target_p.data)
        else:
            if self.train_step % self.config.target_update_freq == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)


def train_dqn(config: DQNConfig) -> dict:
    env = gym.make(config.env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    logger.info("环境: %s, 状态维度: %d, 动作数: %d", config.env_name, state_dim, action_dim)

    agent = DQNAgent(state_dim, action_dim, config)
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    global_step = 0

    for episode in range(config.max_episodes):
        state, _ = env.reset()
        episode_reward = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            global_step += 1
            loss = agent.train()
            agent.decay_epsilon()

            state = next_state
            episode_reward += reward

            if done:
                break

        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        avg_reward = sum(recent_rewards) / len(recent_rewards)

        if (episode + 1) % 10 == 0:
            logger.info(
                "Episode %d | 奖励: %.1f | 近100轮平均: %.1f | ε: %.3f | 损失: %.4f | 步数: %d",
                episode + 1, episode_reward, avg_reward, agent.epsilon, loss if loss else 0, global_step
            )

        if len(recent_rewards) >= 100 and avg_reward >= config.solve_reward:
            logger.info("已解决！近100轮平均: %.1f >= %.1f", avg_reward, config.solve_reward)
            break

    env.close()

    return {
        "episode_rewards": episode_rewards,
        "final_epsilon": agent.epsilon,
        "solved": avg_reward >= config.solve_reward if episode_rewards else False,
    }


def main() -> None:
    config = DQNConfig()
    result = train_dqn(config)

    print("\n" + "=" * 90)
    print("  DQN 训练结果")
    print("=" * 90)
    print(f"  训练轮数: {len(result['episode_rewards'])}")
    print(f"  最终ε: {result['final_epsilon']:.3f}")
    print(f"  收敛: {result['solved']}")

    if result["episode_rewards"]:
        rewards = result["episode_rewards"]
        print(f"  首10轮平均: {sum(rewards[:10])/10:.1f}")
        print(f"  末10轮平均: {sum(rewards[-10:])/10:.1f}")
        print(f"  最高: {max(rewards):.1f}")

    print("\n" + "=" * 90)
    print("  DQN vs Q-Learning 代码对比")
    print("=" * 90)
    print("""
1. 值函数：
   Q-Learning: Q = np.zeros((n_states, n_actions))  # 表格
   DQN:        Q_network = nn.Sequential(...)        # 神经网络

2. 选动作：
   Q-Learning: np.argmax(Q[state])
   DQN:        Q_network(state).argmax()

3. 更新：
   Q-Learning: Q[s][a] += alpha * TD_error
   DQN:        loss = MSE(Q_pred, Q_target); loss.backward(); optimizer.step()

4. DQN独有：
   - ReplayBuffer: 存经验 + 随机采样（打破相关性）
   - TargetNetwork: 延迟更新（稳定Q_target）
   - 梯度裁剪：防止loss爆炸
""")


if __name__ == "__main__":
    main()
