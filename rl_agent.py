"""
Reinforcement Learning Agent for Trading
DQN-based agent for automated trading decisions
"""

import numpy as np
import random
from collections import deque
from typing import Tuple, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Experience replay buffer for DQN"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def add(self, experience: Tuple):
        """Add experience to buffer"""
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """Sample batch from buffer"""
        if len(self.buffer) < batch_size:
            return list(self.buffer)
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network Trading Agent"""
    
    def __init__(self, state_size: int, action_size: int = 3, learning_rate: float = 0.001):
        """
        Initialize DQN Agent
        
        Args:
            state_size: Size of state space
            action_size: Number of possible actions (3: hold, buy, sell)
            learning_rate: Learning rate for optimizer
        """
        self.state_size = state_size
        self.action_size = action_size
        self.memory = ReplayBuffer(capacity=10000)
        
        # Hyperparameters
        self.learning_rate = learning_rate
        self.gamma = 0.95  # Discount factor
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Build Q-network
        self.q_network = self._build_network()
        self.target_network = self._build_network()
        self._update_target_network()
    
    def _build_network(self):
        """Build neural network for Q-learning"""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.optimizers import Adam
        
        model = Sequential([
            Dense(128, activation='relu', input_shape=(self.state_size,)),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        
        return model
    
    def _update_target_network(self):
        """Update target network with Q-network weights"""
        self.target_network.set_weights(self.q_network.get_weights())
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                next_state: np.ndarray, done: bool):
        """Store experience in memory"""
        self.memory.add((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy strategy
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        state = np.reshape(state, [1, self.state_size])
        q_values = self.q_network.predict(state, verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self, batch_size: int):
        """Train on batch from memory"""
        if len(self.memory) < batch_size:
            return
        
        batch = self.memory.sample(batch_size)
        
        states = np.array([experience[0] for experience in batch])
        actions = np.array([experience[1] for experience in batch])
        rewards = np.array([experience[2] for experience in batch])
        next_states = np.array([experience[3] for experience in batch])
        dones = np.array([experience[4] for experience in batch])
        
        # Predict Q-values
        targets = self.q_network.predict(states, verbose=0)
        next_q_values = self.target_network.predict(next_states, verbose=0)
        
        for i in range(batch_size):
            if dones[i]:
                targets[i][actions[i]] = rewards[i]
            else:
                targets[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Train
        self.q_network.fit(states, targets, epochs=1, verbose=0)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train(self, env, episodes: int = 100, batch_size: int = 32):
        """Train agent on environment"""
        episode_rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                state = np.reshape(state, [1, self.state_size])
                action = self.act(state[0], training=True)
                
                next_state, reward, done, _ = env.step(action)
                self.remember(state[0], action, reward, next_state, done)
                
                episode_reward += reward
                state = next_state
                
                if len(self.memory) > batch_size:
                    self.replay(batch_size)
            
            self.decay_epsilon()
            episode_rewards.append(episode_reward)
            
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                logger.info(f"Episode: {episode + 1}/{episodes}, "
                          f"Avg Reward: {avg_reward:.4f}, "
                          f"Epsilon: {self.epsilon:.4f}")
            
            if (episode + 1) % 50 == 0:
                self._update_target_network()
        
        return episode_rewards
    
    def predict(self, env, num_steps: int = 100):
        """Run agent on environment without exploration"""
        state = env.reset()
        predictions = []
        
        for _ in range(num_steps):
            action = self.act(state, training=False)
            predictions.append(action)
            next_state, _, done, _ = env.step(action)
            state = next_state
            if done:
                break
        
        return predictions
    
    def save_model(self, filepath: str = "dqn_agent.h5"):
        """Save Q-network"""
        self.q_network.save(filepath)
        logger.info(f"Agent model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load Q-network"""
        from tensorflow.keras.models import load_model
        self.q_network = load_model(filepath)
        self._update_target_network()
        logger.info(f"Agent model loaded from {filepath}")
