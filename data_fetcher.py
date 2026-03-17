"""
Data Fetcher Module
Fetches historical stock data and technical indicators
"""

import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, MACDIndicator
from ta.trend import SMAIndicator, EMAIndicator
import logging
from typing import Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataFetcher:
    """Fetch and process financial data from Yahoo Finance"""
    
    def __init__(self, symbol: str = "AAPL", start_date: str = "2020-01-01", end_date: str = None):
        """
        Initialize DataFetcher
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date for historical data
            end_date: End date for historical data
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date or pd.Timestamp.now().strftime("%Y-%m-%d")
        self.data = None
        
    def fetch_data(self) -> pd.DataFrame:
        """Fetch historical OHLCV data"""
        try:
            logger.info(f"Fetching data for {self.symbol} from {self.start_date} to {self.end_date}")
            self.data = yf.download(self.symbol, start=self.start_date, end=self.end_date, progress=False)
            
            if self.data.empty:
                raise ValueError(f"No data fetched for {self.symbol}")
            
            # Reset index to have date as column
            self.data.reset_index(inplace=True)
            logger.info(f"Successfully fetched {len(self.data)} records")
            return self.data
            
        except Exception as e:
            logger.error(f"Error fetching data: {str(e)}")
            raise
    
    def add_technical_indicators(self) -> pd.DataFrame:
        """Add technical indicators to the data"""
        if self.data is None:
            self.fetch_data()
        
        try:
            # Simple Moving Averages
            self.data['SMA_20'] = SMAIndicator(close=self.data['Close'], window=20).sma_indicator()
            self.data['SMA_50'] = SMAIndicator(close=self.data['Close'], window=50).sma_indicator()
            self.data['SMA_200'] = SMAIndicator(close=self.data['Close'], window=200).sma_indicator()
            
            # Exponential Moving Averages
            self.data['EMA_12'] = EMAIndicator(close=self.data['Close'], window=12).ema_indicator()
            self.data['EMA_26'] = EMAIndicator(close=self.data['Close'], window=26).ema_indicator()
            
            # RSI (Relative Strength Index)
            rsi = RSIIndicator(close=self.data['Close'], window=14)
            self.data['RSI'] = rsi.rsi()
            
            # MACD (Moving Average Convergence Divergence)
            macd = MACDIndicator(close=self.data['Close'], window_fast=12, window_slow=26, window_sign=9)
            self.data['MACD'] = macd.macd()
            self.data['MACD_signal'] = macd.macd_signal()
            self.data['MACD_diff'] = macd.macd_diff()
            
            # Bollinger Bands
            self.data['BB_middle'] = SMAIndicator(close=self.data['Close'], window=20).sma_indicator()
            bb_std = self.data['Close'].rolling(window=20).std()
            self.data['BB_upper'] = self.data['BB_middle'] + (bb_std * 2)
            self.data['BB_lower'] = self.data['BB_middle'] - (bb_std * 2)
            
            # Volume Moving Average
            self.data['Volume_MA'] = self.data['Volume'].rolling(window=20).mean()
            
            # Daily Returns
            self.data['Daily_Return'] = self.data['Close'].pct_change()
            
            # Remove NaN values
            self.data.dropna(inplace=True)
            
            logger.info("Technical indicators added successfully")
            return self.data
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
            raise
    
    def normalize_data(self, feature_cols: list) -> Tuple[np.ndarray, dict]:
        """
        Normalize data for LSTM input
        
        Args:
            feature_cols: List of columns to normalize
            
        Returns:
            Normalized data and scaling parameters
        """
        from sklearn.preprocessing import MinMaxScaler
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        normalized_data = scaler.fit_transform(self.data[feature_cols])
        
        scaling_params = {
            'scaler': scaler,
            'feature_cols': feature_cols,
            'min': scaler.data_min_,
            'max': scaler.data_max_
        }
        
        return normalized_data, scaling_params
    
    def create_sequences(self, data: np.ndarray, lookback: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training
        
        Args:
            data: Normalized data
            lookback: Number of previous time steps to use
            
        Returns:
            X and y sequences
        """
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i, 0])  # Close price is first column
        
        return np.array(X), np.array(y)
    
    def get_processed_data(self, lookback: int = 60) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Get fully processed data ready for LSTM"""
        self.fetch_data()
        self.add_technical_indicators()
        
        feature_cols = ['Close', 'Volume', 'RSI', 'MACD', 'SMA_20', 'SMA_50']
        normalized_data, scaling_params = self.normalize_data(feature_cols)
        X, y = self.create_sequences(normalized_data, lookback)
        
        return X, y, scaling_params
