"""
LSTM Model for Stock Price Prediction
Implements a deep learning model for time-series forecasting
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from typing import Tuple, Dict, Any
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMModel:
    """Deep LSTM model for stock price prediction"""
    
    def __init__(self, input_shape: Tuple[int, int], model_name: str = "lstm_model"):
        """
        Initialize LSTM model
        
        Args:
            input_shape: Tuple of (lookback_period, num_features)
            model_name: Name for model saving
        """
        self.input_shape = input_shape
        self.model_name = model_name
        self.model = None
        self.history = None
        self.scaler = None
        
    def build_model(self, layers: list = None) -> Sequential:
        """
        Build LSTM architecture
        
        Args:
            layers: List of layer configurations [units, dropout_rate]
            
        Returns:
            Compiled Keras model
        """
        if layers is None:
            layers = [
                {'units': 128, 'dropout': 0.2},
                {'units': 64, 'dropout': 0.2},
                {'units': 32, 'dropout': 0.2}
            ]
        
        self.model = Sequential([
            Input(shape=self.input_shape)
        ])
        
        # Add LSTM layers
        for i, layer in enumerate(layers):
            self.model.add(LSTM(
                units=layer['units'],
                return_sequences=(i < len(layers) - 1),
                activation='relu'
            ))
            self.model.add(Dropout(layer['dropout']))
        
        # Dense output layers
        self.model.add(Dense(16, activation='relu'))
        self.model.add(Dropout(0.1))
        self.model.add(Dense(1, activation='linear'))
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['mae', 'mse']
        )
        
        logger.info("Model built successfully")
        logger.info(self.model.summary())
        return self.model
    
    def build_bidirectional_model(self) -> Sequential:
        """Build advanced bidirectional LSTM model"""
        from tensorflow.keras.layers import Bidirectional
        
        self.model = Sequential([
            Input(shape=self.input_shape),
            Bidirectional(LSTM(128, return_sequences=True, activation='relu')),
            Dropout(0.2),
            Bidirectional(LSTM(64, return_sequences=True, activation='relu')),
            Dropout(0.2),
            Bidirectional(LSTM(32, activation='relu')),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dropout(0.1),
            Dense(1, activation='linear')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['mae', 'mse']
        )
        
        logger.info("Bidirectional LSTM model built successfully")
        return self.model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32, verbose: int = 1) -> Dict[str, Any]:
        """
        Train the LSTM model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=verbose
        )
        
        logger.info(f"Model training completed. Final loss: {self.history.history['loss'][-1]:.4f}")
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, 
                 y_pred: np.ndarray = None) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test labels
            y_pred: Pre-computed predictions (optional)
            
        Returns:
            Dictionary of evaluation metrics
        """
        if y_pred is None:
            y_pred = self.predict(X_test).flatten()
        
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }
        
        logger.info(f"Model Evaluation Metrics:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    def save_model(self, filepath: str = None):
        """Save trained model"""
        if self.model is None:
            raise ValueError("Model not built.")
        
        filepath = filepath or f"{self.model_name}.h5"
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load pre-trained model"""
        from tensorflow.keras.models import load_model
        self.model = load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_summary(self) -> str:
        """Get model architecture summary"""
        if self.model is None:
            return "Model not built"
        return str(self.model.summary())
