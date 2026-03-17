# FinTrade AI - Intelligent Algorithmic Trading System

An advanced AI-driven algorithmic trading system that combines deep learning, reinforcement learning, and technical analysis for automated stock price prediction and trading signal generation.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Features

### Core Components

1. **LSTM Time-Series Model**
   - Multi-layer LSTM neural networks for stock price prediction
   - Advanced regularization with dropout layers
   - Support for bidirectional LSTM architecture
   - Trained on historical market data with technical indicators

2. **Technical Indicators Integration**
   - RSI (Relative Strength Index) - momentum measurement
   - MACD (Moving Average Convergence Divergence) - trend identification
   - Moving Averages (SMA, EMA) - trend following
   - Bollinger Bands - volatility analysis
   - Volume analysis for confirmation

3. **Reinforcement Learning Agent**
   - DQN (Deep Q-Network) for trading decisions
   - Experience replay buffer for stable learning
   - Epsilon-greedy exploration strategy
   - Progressive reward optimization

4. **Backtesting Engine**
   - Support for multiple trading strategies
   - Transaction cost simulation
   - Portfolio performance metrics (Sharpe ratio, max drawdown)
   - Trade history tracking

5. **Interactive Dashboard**
   - Real-time price visualization with Plotly
   - Technical indicator charts
   - Trading signal generation
   - Portfolio performance monitoring
   - Strategy comparison

## 📋 Project Structure

```
FinTrade AI/
├── data_fetcher.py          # Data fetching and preprocessing
├── lstm_model.py            # LSTM model implementation
├── trading_env.py           # Trading environment for RL
├── rl_agent.py             # DQN agent implementation
├── dashboard.py            # Streamlit web interface
├── main.py                 # Main orchestration pipeline
├── requirements.txt        # Project dependencies
└── README.md              # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/FinTrade-AI.git
cd FinTrade-AI
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Usage

### Quick Start - Run Full Pipeline

Execute the complete trading system:

```bash
python main.py
```

This will:
- Fetch 3+ years of historical stock data
- Train LSTM models for price prediction
- Train DQN agent for automated trading
- Backtest multiple strategies
- Generate current trading signals
- Save results to `trading_results.json`

### Launch Interactive Dashboard

Start the Streamlit web interface:

```bash
streamlit run dashboard.py
```

Navigate to `http://localhost:8501` to access:
- 📈 Real-time price charts with technical indicators
- 🔮 LSTM price forecasts
- 🎯 Trading strategy signals
- 📊 Strategy backtesting and comparison

### Use Individual Components

#### Data Fetching & Processing

```python
from data_fetcher import DataFetcher

fetcher = DataFetcher(symbol='AAPL', start_date='2022-01-01')
data = fetcher.fetch_data()
data = fetcher.add_technical_indicators()

X, y, scaling_params = fetcher.get_processed_data(lookback=60)
```

#### LSTM Model Training

```python
from lstm_model import LSTMModel

model = LSTMModel(input_shape=(60, 6))
model.build_model()
model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=50)
predictions = model.predict(X_test)
model.save_model('lstm_model.h5')
```

#### RL Agent Training

```python
from trading_env import TradingEnvironment
from rl_agent import DQNAgent

env = TradingEnvironment(data, initial_balance=10000)
agent = DQNAgent(state_size=len(env.reset()))
episode_rewards = agent.train(env, episodes=100)
agent.save_model('dqn_agent.h5')
```

## 📈 Model Architecture

### LSTM Network
```
Input (60, 6)
    ↓
LSTM (128 units, dropout=0.2)
    ↓
LSTM (64 units, dropout=0.2)
    ↓
LSTM (32 units, dropout=0.2)
    ↓
Dense (16 units, ReLU)
    ↓
Dense (1 unit, Linear)
    ↓
Output (Price Prediction)
```

### DQN Agent
```
State Input (feature_size)
    ↓
Dense (128, ReLU)
    ↓
Dropout (0.2)
    ↓
Dense (64, ReLU)
    ↓
Dropout (0.2)
    ↓
Dense (32, ReLU)
    ↓
Dropout (0.1)
    ↓
Q-values (3 actions)
```

## 🤖 Trading Strategies

### 1. Technical Indicators Strategy
**Signals:**
- BUY: RSI < 30 (Oversold) OR MACD crosses above signal line
- SELL: RSI > 70 (Overbought) OR MACD crosses below signal line
- Trend confirmation with SMA 200

### 2. LSTM-Based Strategy
- Uses neural network predictions for price direction
- Generates signals based on confidence scores
- Adaptive thresholds based on market volatility

### 3. RL Agent Strategy
- Learns optimal trading decisions through reinforcement learning
- Maximizes cumulative rewards
- Adapts to changing market conditions
- Actions: Hold (0), Buy (1), Sell (2)

## 📊 Performance Metrics

All strategies are evaluated using:
- **Return**: Total percentage gain/loss
- **Sharpe Ratio**: Risk-adjusted return (higher is better)
- **Max Drawdown**: Peak-to-trough decline
- **Trade Count**: Number of buy/sell signals
- **Win Rate**: Percentage of profitable trades

## 🔍 Technical Indicators Used

| Indicator | Purpose | Settings |
|-----------|---------|----------|
| RSI | Momentum / Overbought-Oversold | Period: 14 |
| MACD | Trend / Momentum | Fast: 12, Slow: 26, Signal: 9 |
| SMA | Trend Following | Periods: 20, 50, 200 |
| EMA | Trend Following | Periods: 12, 26 |
| Bollinger Bands | Volatility / Support-Resistance | Period: 20, StdDev: 2 |
| Volume MA | Volume Confirmation | Period: 20 |

## 🎯 Configuration

Customize the system in `main.py`:

```python
config = {
    'symbol': 'AAPL',                  # Stock ticker
    'initial_balance': 10000.0,        # Starting capital
    'transaction_cost': 0.001,         # 0.1% per trade
    'lookback_period': 60,             # Days for LSTM input
    'lstm_epochs': 50,                 # Training epochs
    'lstm_batch_size': 32,             # Batch size
    'rl_episodes': 100,                # RL training episodes
    'test_size': 0.2,                  # Train-test split
    'random_seed': 42                  # Reproducibility
}
```

## 📁 Output Files

After running the system, generated files include:

- `trading_results.json` - Complete results and metrics
- `models/lstm_model.h5` - Trained LSTM model
- `models/dqn_agent.h5` - Trained RL agent

## ⚠️ Disclaimer

**This project is for educational and research purposes only.**

⚠️ **Important:**
- Not financial advice or stock recommendations
- Past performance doesn't guarantee future results
- Always conduct your own research
- Use proper risk management in real trading
- Paper trade before deploying with real capital
- Cryptocurrency and stock trading carry significant risk

## 🚀 Future Enhancements

- [ ] Add attention mechanisms to LSTM
- [ ] Implement ensemble methods
- [ ] Multi-symbol portfolio optimization
- [ ] Real-time market data integration
- [ ] Options strategy analysis
- [ ] Risk management modules
- [ ] API integration for live trading
- [ ] Mobile app interface

## 📚 Dependencies

Key libraries used:
- **TensorFlow/Keras** - Deep learning models
- **Pandas/NumPy** - Data manipulation
- **yfinance** - Stock data fetching
- **Backtrader** - Backtesting framework
- **ta** - Technical analysis indicators
- **Streamlit** - Interactive dashboard
- **Plotly** - Advanced visualizations
- **scikit-learn** - Machine learning utilities

See `requirements.txt` for complete list.

## 🔐 Security Notes

- Never use real API keys in public repositories
- Use environment variables for sensitive data
- Validate all external data sources
- Implement rate limiting for API calls
- Use HTTPS for all web communications

## 📖 Learning Resources

- [LSTM Paper](https://www.researchgate.net/publication/13853244_Long_Short-term_Memory)
- [DQN Paper](https://www.nature.com/articles/nature14236)
- [Technical Analysis](https://en.wikipedia.org/wiki/Technical_analysis)
- [Backtesting Guide](https://en.wikipedia.org/wiki/Backtesting)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## ✨ Contributors

- Your Name - [GitHub](https://github.com)

## 📞 Support

For issues or questions:
- Open an issue on GitHub
- Check existing documentation
- Review code comments

## 🎓 Academic Citation

If you use this project in research, please cite:

```bibtex
@software{fintrade_ai_2024,
  author = {YourName},
  title = {FinTrade AI: Intelligent Algorithmic Trading System},
  year = {2024},
  url = {https://github.com/yourusername/FinTrade-AI}
}
```

---

**Built with ❤️ for algorithmic trading enthusiasts**

⭐ If you find this project useful, please consider giving it a star!

Last Updated: March 2024
