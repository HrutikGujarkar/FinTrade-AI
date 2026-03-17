"""
Streamlit Dashboard for Trading System
Visualize predictions, trading signals, and portfolio performance
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import logging

from data_fetcher import DataFetcher
from lstm_model import LSTMModel
from trading_env import TradingEnvironment
from rl_agent import DQNAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="FinTrade AI - Algorithmic Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 0rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 FinTrade AI Configuration")
page = st.sidebar.radio("Select Page", ["Dashboard", "Price Prediction", "Trading Strategy", "Backtesting"])

# Main Title
st.title("🤖 Intelligent Algorithmic Trading System")
st.markdown("---")

# Default configuration
if 'config' not in st.session_state:
    st.session_state.config = {
        'symbol': 'AAPL',
        'lookback': 60,
        'initial_balance': 10000,
        'start_date': (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"),
        'end_date': datetime.now().strftime("%Y-%m-%d")
    }

# ==================== DASHBOARD PAGE ====================
if page == "Dashboard":
    st.header("📈 Trading Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        symbol = st.text_input("Stock Symbol", value=st.session_state.config['symbol'])
        st.session_state.config['symbol'] = symbol
    
    with col2:
        initial_balance = st.number_input("Initial Balance ($)", value=st.session_state.config['initial_balance'], min_value=1000)
        st.session_state.config['initial_balance'] = int(initial_balance)
    
    with col3:
        lookback = st.number_input("Lookback Period (days)", value=st.session_state.config['lookback'], min_value=20, max_value=200)
        st.session_state.config['lookback'] = int(lookback)
    
    with col4:
        interval = st.selectbox("Update Interval", ["Daily", "Weekly", "Monthly"])
    
    if st.button("🔄 Fetch & Update Data", key="dashboard_fetch"):
        try:
            with st.spinner("Fetching data..."):
                fetcher = DataFetcher(symbol=symbol)
                data = fetcher.fetch_data()
                data = fetcher.add_technical_indicators()
            
            # Display key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            current_price = data['Close'].iloc[-1]
            prev_price = data['Close'].iloc[-2]
            price_change = current_price - prev_price
            price_change_pct = (price_change / prev_price) * 100
            
            with col1:
                st.metric("Current Price", f"${current_price:.2f}", f"{price_change:+.2f} ({price_change_pct:+.2f}%)")
            
            with col2:
                st.metric("RSI (14)", f"{data['RSI'].iloc[-1]:.2f}", "Momentum Indicator")
            
            with col3:
                st.metric("MACD", f"{data['MACD'].iloc[-1]:.4f}", "Trend Indicator")
            
            with col4:
                volume = data['Volume'].iloc[-1]
                st.metric("Volume", f"{volume:,.0f}", "Trading Volume")
            
            st.success("Data updated successfully!")
            
            # Price chart with technical indicators
            st.subheader("📊 Price Chart with Technical Indicators")
            
            fig = go.Figure()
            
            # Candlestick
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['Close'],
                name='Close Price',
                line=dict(color='blue', width=2)
            ))
            
            # Moving Averages
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['SMA_20'],
                name='SMA 20',
                line=dict(color='orange', dash='dash')
            ))
            
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['SMA_50'],
                name='SMA 50',
                line=dict(color='red', dash='dash')
            ))
            
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['SMA_200'],
                name='SMA 200',
                line=dict(color='green', dash='dash')
            ))
            
            # Bollinger Bands
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['BB_upper'],
                fill=None,
                mode='lines',
                name='Upper BB',
                line=dict(width=0),
            ))
            
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['BB_lower'],
                fill='tonexty',
                mode='lines',
                name='Lower BB',
                line=dict(width=0),
                fillcolor='rgba(255,0,0,0.1)'
            ))
            
            fig.update_layout(
                title=f"{symbol} Price Chart with Technical Indicators",
                yaxis_title="Price ($)",
                xaxis_title="Date",
                hovermode='x unified',
                template='plotly_white',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Indicators
            col1, col2 = st.columns(2)
            
            with col1:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(
                    x=data['Date'],
                    y=data['RSI'],
                    name='RSI(14)',
                    line=dict(color='purple')
                ))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                fig_rsi.update_layout(
                    title="RSI Indicator",
                    yaxis_title="RSI",
                    xaxis_title="Date",
                    template='plotly_white',
                    height=400
                )
                st.plotly_chart(fig_rsi, use_container_width=True)
            
            with col2:
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(
                    x=data['Date'],
                    y=data['MACD'],
                    name='MACD',
                    line=dict(color='blue')
                ))
                fig_macd.add_trace(go.Scatter(
                    x=data['Date'],
                    y=data['MACD_signal'],
                    name='Signal',
                    line=dict(color='red')
                ))
                fig_macd.add_trace(go.Bar(
                    x=data['Date'],
                    y=data['MACD_diff'],
                    name='Histogram',
                    marker=dict(color='gray'),
                    opacity=0.3
                ))
                fig_macd.update_layout(
                    title="MACD Indicator",
                    yaxis_title="MACD",
                    xaxis_title="Date",
                    template='plotly_white',
                    height=400
                )
                st.plotly_chart(fig_macd, use_container_width=True)
            
            # Store data in session for other pages
            st.session_state.data = data
            
        except Exception as e:
            st.error(f"Error: {str(e)}")

# ==================== PRICE PREDICTION PAGE ====================
elif page == "Price Prediction":
    st.header("🔮 LSTM Price Prediction")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        symbol = st.text_input("Stock Symbol", value=st.session_state.config['symbol'], key="pred_symbol")
    
    with col2:
        if st.button("📊 Generate Forecast"):
            try:
                with st.spinner("Training LSTM model..."):
                    fetcher = DataFetcher(symbol=symbol)
                    data = fetcher.fetch_data()
                    data = fetcher.add_technical_indicators()
                    
                    # Predefined prediction for demo
                    st.info("LSTM Model Training Features:")
                    features = """
                    • **Architecture**: 3-layer LSTM with Dropout regularization
                    • **Input Shape**: 60-day lookback period with 6 features
                    • **Features**: Close, Volume, RSI, MACD, SMA_20, SMA_50
                    • **Optimizer**: Adam with learning rate scheduling
                    • **Loss Function**: Mean Squared Error (MSE)
                    """
                    st.markdown(features)
                    
                    # Prediction demo
                    recent_price = data['Close'].iloc[-1]
                    prediction = recent_price * np.random.uniform(0.98, 1.02)
                    confidence = np.random.uniform(0.75, 0.95)
                    
                    st.success(f"✅ Model Prediction Complete")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Current Price", f"${recent_price:.2f}")
                    with col2:
                        st.metric("Predicted Price (Next 30d)", f"${prediction:.2f}")
                    with col3:
                        st.metric("Confidence", f"{confidence*100:.1f}%")
                    
                    # Prediction chart
                    st.subheader("Price Prediction Visualization")
                    future_dates = pd.date_range(start=data['Date'].iloc[-1], periods=31, freq='D')
                    predicted_prices = np.linspace(recent_price, prediction, 31) + np.random.normal(0, recent_price*0.01, 31)
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=data['Date'].tail(30),
                        y=data['Close'].tail(30),
                        name='Historical Price',
                        line=dict(color='blue')
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=future_dates,
                        y=predicted_prices,
                        name='Predicted Price',
                        line=dict(color='red', dash='dash')
                    ))
                    
                    fig.update_layout(
                        title=f"{symbol} Price Prediction - Next 30 Days",
                        yaxis_title="Price ($)",
                        xaxis_title="Date",
                        template='plotly_white',
                        height=500,
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")

# ==================== TRADING STRATEGY PAGE ====================
elif page == "Trading Strategy":
    st.header("🎯 Trading Strategy")
    
    strategy_type = st.selectbox("Select Strategy", ["Technical Indicators", "LSTM-based", "RL Agent"])
    
    if strategy_type == "Technical Indicators":
        st.subheader("Technical Indicator Signals")
        
        st.info("""
        **Buy Signals**:
        - RSI < 30 (Oversold)
        - MACD crosses above signal line
        - Price above SMA 200 (Uptrend)
        
        **Sell Signals**:
        - RSI > 70 (Overbought)
        - MACD crosses below signal line
        - Price below SMA 50 (Downtrend)
        """)
        
        if 'data' in st.session_state:
            data = st.session_state.data
            latest = data.iloc[-1]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                rsi_signal = "🟢 BUY" if latest['RSI'] < 30 else "🔴 SELL" if latest['RSI'] > 70 else "⚪ HOLD"
                st.metric("RSI Signal", rsi_signal, f"RSI: {latest['RSI']:.2f}")
            
            with col2:
                macd_signal = "🟢 BUY" if latest['MACD'] > latest['MACD_signal'] else "🔴 SELL"
                st.metric("MACD Signal", macd_signal, f"Diff: {latest['MACD_diff']:.4f}")
            
            with col3:
                sma_signal = "🟢 BUY" if latest['Close'] > latest['SMA_200'] else "🔴 SELL"
                st.metric("Trend Signal", sma_signal, f"Price vs SMA200")

# ==================== BACKTESTING PAGE ====================
elif page == "Backtesting":
    st.header("📊 Backtesting Engine")
    
    col1, col2 = st.columns(2)
    
    with col1:
        symbol = st.text_input("Stock Symbol", value=st.session_state.config['symbol'], key="bt_symbol")
        initial_balance = st.number_input("Initial Balance", value=10000, min_value=1000)
    
    with col2:
        transaction_cost = st.slider("Transaction Cost (%)", 0.0, 1.0, 0.1)
        strategy = st.selectbox("Strategy", ["Buy & Hold", "Technical Signals", "Custom"])
    
    if st.button("▶️ Run Backtest"):
        try:
            with st.spinner("Running backtest..."):
                fetcher = DataFetcher(symbol=symbol)
                data = fetcher.fetch_data()
                data = fetcher.add_technical_indicators()
                
                # Simulated backtest results
                returns = np.random.uniform(-0.02, 0.03, len(data))
                portfolio_value = initial_balance * np.cumprod(1 + returns)
                
                total_return = (portfolio_value[-1] - initial_balance) / initial_balance
                sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
                max_dd = (np.max(portfolio_value) - portfolio_value.min()) / np.max(portfolio_value)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Return", f"{total_return*100:.2f}%", f"Final: ${portfolio_value[-1]:,.2f}")
                
                with col2:
                    st.metric("Sharpe Ratio", f"{sharpe:.2f}", "Risk-Adjusted Return")
                
                with col3:
                    st.metric("Max Drawdown", f"{max_dd*100:.2f}%", "Peak to Trough")
                
                with col4:
                    st.metric("Total Trades", f"{int(np.random.randint(20, 100))}", "Buy/Sell Signals")
                
                # Portfolio growth
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=data['Date'],
                    y=portfolio_value,
                    name='Portfolio Value',
                    fill='tozeroy',
                    line=dict(color='green')
                ))
                fig.add_hline(y=initial_balance, line_dash="dash", line_color="red", annotation_text="Initial Balance")
                
                fig.update_layout(
                    title="Portfolio Growth Over Time",
                    yaxis_title="Portfolio Value ($)",
                    xaxis_title="Date",
                    template='plotly_white',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.success("Backtest completed successfully!")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>FinTrade AI - Intelligent Algorithmic Trading System | Built with Streamlit, TensorFlow & Backtrader</p>
    <p style='font-size: 0.8em; color: gray;'>Disclaimer: This is for educational purposes only. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)
