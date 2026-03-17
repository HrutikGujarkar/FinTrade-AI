"""
Trading Environment for Reinforcement Learning
Simulates a trading environment with buy, sell, hold actions
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingEnvironment:
    """Custom environment for RL-based trading"""
    
    def __init__(self, data: pd.DataFrame, initial_balance: float = 10000,
                 transaction_cost: float = 0.001, lookback_window: int = 60):
        """
        Initialize trading environment
        
        Args:
            data: DataFrame with OHLCV data and indicators
            initial_balance: Initial portfolio balance
            transaction_cost: Transaction cost percentage
            lookback_window: Number of previous time steps to observe
        """
        self.data = data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        
        # State variables
        self.current_step = lookback_window
        self.end_step = len(data) - 1
        self.position = 0  # Number of shares held
        self.entry_price = 0
        
        # Tracking
        self.trades = []
        self.portfolio_value = []
        self.episode_return = 0
        
        # Feature columns for state
        self.feature_cols = ['Close', 'Volume', 'RSI', 'MACD', 'SMA_20', 'SMA_50']
        
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.current_step = self.lookback_window
        self.trades = []
        self.portfolio_value = []
        self.episode_return = 0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """Get current state"""
        # Get historical data window
        start_idx = max(0, self.current_step - self.lookback_window)
        end_idx = self.current_step
        
        window_data = self.data.iloc[start_idx:end_idx][self.feature_cols].values
        
        # Normalize
        if len(window_data) > 0:
            normalized = (window_data - window_data.mean(axis=0)) / (window_data.std(axis=0) + 1e-8)
        else:
            normalized = window_data
        
        # Add portfolio info
        current_price = self.data.iloc[self.current_step]['Close']
        portfolio_value = self.balance + self.position * current_price
        
        portfolio_info = np.array([
            self.balance / self.initial_balance,  # Normalized balance
            self.position / 100,  # Normalized position
            portfolio_value / self.initial_balance  # Normalized portfolio value
        ])
        
        return np.concatenate([normalized.flatten(), portfolio_info])
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute trading action
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
            
        Returns:
            state, reward, done, info
        """
        current_price = self.data.iloc[self.current_step]['Close']
        prev_portfolio_value = self.balance + self.position * current_price
        
        # Execute action
        if action == 1 and self.balance > 0:  # Buy
            shares = self.balance / (current_price * (1 + self.transaction_cost))
            self.balance -= shares * current_price * (1 + self.transaction_cost)
            self.position += shares
            self.entry_price = current_price
            self.trades.append({'action': 'BUY', 'price': current_price, 'step': self.current_step})
            
        elif action == 2 and self.position > 0:  # Sell
            revenue = self.position * current_price * (1 - self.transaction_cost)
            self.balance += revenue
            profit = (current_price - self.entry_price) * self.position
            self.position = 0
            self.trades.append({'action': 'SELL', 'price': current_price, 'profit': profit, 'step': self.current_step})
        
        # Calculate reward
        current_portfolio_value = self.balance + self.position * current_price
        self.portfolio_value.append(current_portfolio_value)
        
        reward = (current_portfolio_value - prev_portfolio_value) / self.initial_balance
        self.episode_return += reward
        
        # Move to next step
        self.current_step += 1
        done = self.current_step >= self.end_step
        
        # Get next state
        next_state = self._get_state() if not done else np.zeros(self._get_state().shape)
        
        info = {
            'portfolio_value': current_portfolio_value,
            'position': self.position,
            'balance': self.balance,
            'price': current_price
        }
        
        return next_state, reward, done, info
    
    def get_portfolio_history(self) -> Dict[str, Any]:
        """Get trading history"""
        return {
            'trades': self.trades,
            'portfolio_values': self.portfolio_value,
            'final_balance': self.balance,
            'total_return': self.episode_return,
            'num_trades': len(self.trades)
        }
    
    def render(self):
        """Print current state"""
        current_price = self.data.iloc[self.current_step]['Close']
        portfolio_value = self.balance + self.position * current_price
        print(f"Step: {self.current_step}, Price: {current_price:.2f}, "
              f"Position: {self.position:.2f}, Balance: {self.balance:.2f}, "
              f"Portfolio Value: {portfolio_value:.2f}")
