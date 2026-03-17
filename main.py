"""
Main Entry Point - Intelligent Algorithmic Trading System
Orchestrates data fetching, model training, and trading strategy execution
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
import json
import os
from typing import Dict, Tuple, Any

from data_fetcher import DataFetcher
from lstm_model import LSTMModel
from trading_env import TradingEnvironment
from rl_agent import DQNAgent

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TradingSystem:
    """Main trading system orchestrator"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize trading system
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or self._default_config()
        self.data_fetcher = None
        self.lstm_model = None
        self.rl_agent = None
        self.trading_env = None
        self.results = {}
        
    def _default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'symbol': 'AAPL',
            'initial_balance': 10000.0,
            'transaction_cost': 0.001,
            'lookback_period': 60,
            'lstm_epochs': 50,
            'lstm_batch_size': 32,
            'rl_episodes': 100,
            'test_size': 0.2,
            'random_seed': 42
        }
    
    def setup(self):
        """Setup system components"""
        logger.info("=" * 50)
        logger.info("FinTrade AI - Intelligent Trading System")
        logger.info("=" * 50)
        logger.info(f"Configuration: {json.dumps(self.config, indent=2)}")
        
        np.random.seed(self.config['random_seed'])
        
    def fetch_and_process_data(self) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Fetch and preprocess data"""
        logger.info("\n" + "=" * 50)
        logger.info("STEP 1: Data Fetching and Processing")
        logger.info("=" * 50)
        
        self.data_fetcher = DataFetcher(
            symbol=self.config['symbol'],
            start_date="2022-01-01"
        )
        
        # Fetch and process
        X, y, scaling_params = self.data_fetcher.get_processed_data(
            lookback=self.config['lookback_period']
        )
        
        logger.info(f"Data shape: X={X.shape}, y={y.shape}")
        logger.info(f"Historical data retrieved: {len(self.data_fetcher.data)} records")
        
        # Train-test split
        split_idx = int(len(X) * (1 - self.config['test_size']))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        logger.info(f"Train set: {X_train.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")
        
        return (X_train, y_train, X_test, y_test), scaling_params
    
    def train_lstm_model(self, data: Tuple, scaling_params: dict) -> Dict[str, Any]:
        """Train LSTM model"""
        logger.info("\n" + "=" * 50)
        logger.info("STEP 2: LSTM Model Training")
        logger.info("=" * 50)
        
        X_train, y_train, X_test, y_test = data
        
        # Build and train
        self.lstm_model = LSTMModel(
            input_shape=(X_train.shape[1], X_train.shape[2]),
            model_name="fintrade_lstm"
        )
        
        logger.info("Building LSTM Architecture...")
        self.lstm_model.build_model(layers=[
            {'units': 128, 'dropout': 0.2},
            {'units': 64, 'dropout': 0.2},
            {'units': 32, 'dropout': 0.2}
        ])
        
        logger.info("Training on historical data...")
        history = self.lstm_model.train(
            X_train, y_train,
            X_val=X_test, y_val=y_test,
            epochs=self.config['lstm_epochs'],
            batch_size=self.config['lstm_batch_size'],
            verbose=0
        )
        
        # Evaluate
        y_pred = self.lstm_model.predict(X_test).flatten()
        metrics = self.lstm_model.evaluate(X_test, y_test, y_pred)
        
        logger.info("LSTM Model Performance:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Save model
        self.lstm_model.save_model("models/lstm_model.h5")
        logger.info("Model saved to models/lstm_model.h5")
        
        return metrics
    
    def train_rl_agent(self) -> Dict[str, Any]:
        """Train RL agent"""
        logger.info("\n" + "=" * 50)
        logger.info("STEP 3: Reinforcement Learning Agent Training")
        logger.info("=" * 50)
        
        data = self.data_fetcher.data
        
        # Create trading environment
        self.trading_env = TradingEnvironment(
            data=data,
            initial_balance=self.config['initial_balance'],
            transaction_cost=self.config['transaction_cost'],
            lookback_window=self.config['lookback_period']
        )
        
        # Get state size
        state = self.trading_env.reset()
        state_size = len(state)
        
        # Create and train agent
        self.rl_agent = DQNAgent(
            state_size=state_size,
            action_size=3,
            learning_rate=0.001
        )
        
        logger.info(f"Training DQN Agent with state size: {state_size}")
        episode_rewards = self.rl_agent.train(
            self.trading_env,
            episodes=self.config['rl_episodes'],
            batch_size=32
        )
        
        # Save agent
        self.rl_agent.save_model("models/dqn_agent.h5")
        logger.info("Agent saved to models/dqn_agent.h5")
        
        # Calculate statistics
        avg_reward = np.mean(episode_rewards[-10:])
        max_reward = np.max(episode_rewards)
        
        logger.info(f"Average Final Reward: {avg_reward:.4f}")
        logger.info(f"Max Reward Achieved: {max_reward:.4f}")
        
        return {
            'avg_reward': avg_reward,
            'max_reward': max_reward,
            'episode_rewards': episode_rewards
        }
    
    def backtest_strategies(self) -> Dict[str, Any]:
        """Backtest trading strategies"""
        logger.info("\n" + "=" * 50)
        logger.info("STEP 4: Strategy Backtesting")
        logger.info("=" * 50)
        
        data = self.data_fetcher.data
        initial_balance = self.config['initial_balance']
        
        # Strategy 1: Buy & Hold
        logger.info("\nStrategy 1: Buy & Hold")
        position = initial_balance / data['Close'].iloc[0]
        buy_hold_value = position * data['Close'].values
        buy_hold_return = (buy_hold_value[-1] - initial_balance) / initial_balance
        logger.info(f"Final Portfolio Value: ${buy_hold_value[-1]:,.2f}")
        logger.info(f"Return: {buy_hold_return*100:.2f}%")
        
        # Strategy 2: Technical Indicators
        logger.info("\nStrategy 2: Technical Indicator Signals")
        portfolio_value = initial_balance
        position = 0
        trades = 0
        
        for i in range(1, len(data)):
            rsi = data['RSI'].iloc[i]
            macd = data['MACD'].iloc[i]
            signal = data['MACD_signal'].iloc[i]
            price = data['Close'].iloc[i]
            
            # Buy signal
            if (rsi < 30 or (macd > signal)) and position == 0 and portfolio_value > 0:
                position = portfolio_value / (price * (1 + self.config['transaction_cost']))
                portfolio_value = 0
                trades += 1
            
            # Sell signal
            elif (rsi > 70 or (macd < signal)) and position > 0:
                portfolio_value = position * price * (1 - self.config['transaction_cost'])
                position = 0
                trades += 1
        
        # Close any open position
        if position > 0:
            portfolio_value = position * data['Close'].iloc[-1]
        
        technical_return = (portfolio_value - initial_balance) / initial_balance
        logger.info(f"Final Portfolio Value: ${portfolio_value:,.2f}")
        logger.info(f"Return: {technical_return*100:.2f}%")
        logger.info(f"Total Trades: {trades}")
        
        # Strategy 3: RL Agent
        logger.info("\nStrategy 3: RL Agent Strategy")
        state = self.trading_env.reset()
        total_reward = 0
        
        while True:
            action = self.rl_agent.act(state, training=False)
            next_state, reward, done, info = self.trading_env.step(action)
            total_reward += reward
            state = next_state
            if done:
                break
        
        history = self.trading_env.get_portfolio_history()
        rl_final_value = history['portfolio_value'][-1] if history['portfolio_value'] else initial_balance
        rl_return = (rl_final_value - initial_balance) / initial_balance
        logger.info(f"Final Portfolio Value: ${rl_final_value:,.2f}")
        logger.info(f"Return: {rl_return*100:.2f}%")
        logger.info(f"Total Trades: {history['num_trades']}")
        
        return {
            'buy_hold': {
                'final_value': buy_hold_value[-1],
                'return': buy_hold_return
            },
            'technical': {
                'final_value': portfolio_value,
                'return': technical_return,
                'trades': trades
            },
            'rl_agent': {
                'final_value': rl_final_value,
                'return': rl_return,
                'trades': history['num_trades']
            }
        }
    
    def generate_trading_signals(self) -> Dict[str, Any]:
        """Generate current trading signals"""
        logger.info("\n" + "=" * 50)
        logger.info("STEP 5: Current Trading Signals")
        logger.info("=" * 50)
        
        if self.data_fetcher is None or self.data_fetcher.data is None:
            logger.warning("No data available. Skipping signal generation.")
            return {}
        
        data = self.data_fetcher.data
        latest = data.iloc[-1]
        
        signals = {
            'timestamp': datetime.now().isoformat(),
            'price': latest['Close'],
            'rsi': latest['RSI'],
            'macd': latest['MACD'],
            'macd_signal': latest['MACD_signal'],
            'sma_20': latest['SMA_20'],
            'sma_50': latest['SMA_50'],
            'sma_200': latest['SMA_200']
        }
        
        # Generate recommendations
        recommendations = []
        
        if latest['RSI'] < 30:
            recommendations.append("🟢 RSI signals BUY (Oversold)")
        elif latest['RSI'] > 70:
            recommendations.append("🔴 RSI signals SELL (Overbought)")
        
        if latest['MACD'] > latest['MACD_signal']:
            recommendations.append("🟢 MACD signals BUY (Bullish crossover)")
        else:
            recommendations.append("🔴 MACD signals SELL (Bearish)")
        
        if latest['Close'] > latest['SMA_200']:
            recommendations.append("🟢 Price above SMA200 (Uptrend)")
        else:
            recommendations.append("🔴 Price below SMA200 (Downtrend)")
        
        signals['recommendations'] = recommendations
        
        logger.info("Trading Signals:")
        for rec in recommendations:
            logger.info(f"  {rec}")
        
        return signals
    
    def save_results(self, filepath: str = "trading_results.json"):
        """Save results to file"""
        logger.info(f"\nSaving results to {filepath}")
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
    
    def run_full_pipeline(self):
        """Execute complete trading system pipeline"""
        try:
            self.setup()
            
            # Data processing
            (X_train, y_train, X_test, y_test), scaling_params = self.fetch_and_process_data()
            
            # Model training
            lstm_metrics = self.train_lstm_model((X_train, y_train, X_test, y_test), scaling_params)
            
            # RL training
            rl_results = self.train_rl_agent()
            
            # Backtesting
            backtest_results = self.backtest_strategies()
            
            # Generate signals
            signals = self.generate_trading_signals()
            
            # Compile results
            self.results = {
                'lstm_metrics': lstm_metrics,
                'rl_results': rl_results,
                'backtest_results': backtest_results,
                'latest_signals': signals
            }
            
            # Save results
            self.save_results()
            
            logger.info("\n" + "=" * 50)
            logger.info("Trading System Pipeline Completed Successfully!")
            logger.info("=" * 50)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Error in trading pipeline: {str(e)}", exc_info=True)
            raise


def main():
    """Main entry point"""
    # Create results directory
    os.makedirs("models", exist_ok=True)
    
    # Initialize and run system
    config = {
        'symbol': 'AAPL',
        'initial_balance': 10000.0,
        'transaction_cost': 0.001,
        'lookback_period': 60,
        'lstm_epochs': 50,
        'lstm_batch_size': 32,
        'rl_episodes': 100,
        'test_size': 0.2,
        'random_seed': 42
    }
    
    system = TradingSystem(config)
    results = system.run_full_pipeline()
    
    print("\n✅ System ready! You can now:")
    print("  1. Run the dashboard: streamlit run dashboard.py")
    print("  2. Use the models for predictions")
    print("  3. Deploy trading agents")


if __name__ == "__main__":
    main()
