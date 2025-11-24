"""
Time Series Forecasting with LSTM and Attention Mechanism
Author: Generated for Cultus Programming Challenge
Date: November 24, 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class AttentionLayer(layers.Layer):
    """
    Custom Attention Layer for LSTM
    Implements Bahdanau-style attention mechanism
    """
    def __init__(self, units, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_context',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # Calculate attention scores
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        attention_weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)
        attention_weights = tf.expand_dims(attention_weights, -1)
        
        # Apply attention weights
        context_vector = inputs * attention_weights
        context_vector = tf.reduce_sum(context_vector, axis=1)
        
        return context_vector
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


class TimeSeriesForecaster:
    """
    LSTM with Attention Mechanism for Time Series Forecasting
    """
    def __init__(self, sequence_length=60, hidden_units=128, attention_units=64):
        self.sequence_length = sequence_length
        self.hidden_units = hidden_units
        self.attention_units = attention_units
        self.model = None
        self.scaler = MinMaxScaler()
        self.history = None
        
    def create_sequences(self, data):
        """Create sequences for time series prediction"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """Build LSTM model with Attention mechanism"""
        inputs = layers.Input(shape=input_shape)
        
        # First LSTM layer with return sequences
        lstm1 = layers.LSTM(
            self.hidden_units,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.2
        )(inputs)
        
        # Second LSTM layer with return sequences for attention
        lstm2 = layers.LSTM(
            self.hidden_units // 2,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.2
        )(lstm1)
        
        # Attention layer
        attention = AttentionLayer(self.attention_units)(lstm2)
        
        # Dense layers
        dense1 = layers.Dense(64, activation='relu')(attention)
        dense1 = layers.Dropout(0.2)(dense1)
        dense2 = layers.Dense(32, activation='relu')(dense1)
        outputs = layers.Dense(1)(dense2)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the model"""
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        return metrics, predictions


def load_stock_data(ticker='SPY', start_date=None, end_date=None):
    """Load stock data from Yahoo Finance"""
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"Downloading {ticker} data from {start_date} to {end_date}...")
    data = yf.download(ticker, start=start_date, end=end_date)
    return data


def prepare_data(data, sequence_length=60, train_size=0.7, val_size=0.15):
    """Prepare data for training"""
    # Use closing prices
    close_prices = data['Close'].values.reshape(-1, 1)
    
    # Scale data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(close_prices)
    
    # Create sequences
    forecaster = TimeSeriesForecaster(sequence_length=sequence_length)
    X, y = forecaster.create_sequences(scaled_data)
    
    # Split data
    train_size = int(len(X) * train_size)
    val_size = int(len(X) * val_size)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    return X_train, y_train, X_val, y_val, X_test, y_test, scaler


def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Train MAE')
    axes[1].plot(history.history['val_mae'], label='Val MAE')
    axes[1].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # MAPE
    axes[2].plot(history.history['mape'], label='Train MAPE')
    axes[2].plot(history.history['val_mape'], label='Val MAPE')
    axes[2].set_title('Mean Absolute Percentage Error', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('MAPE')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_predictions(y_true, y_pred, scaler, title='Predictions vs Actual'):
    """Plot predictions against actual values"""
    # Inverse transform
    y_true_orig = scaler.inverse_transform(y_true.reshape(-1, 1))
    y_pred_orig = scaler.inverse_transform(y_pred.reshape(-1, 1))
    
    plt.figure(figsize=(15, 6))
    plt.plot(y_true_orig, label='Actual', linewidth=2, alpha=0.7)
    plt.plot(y_pred_orig, label='Predicted', linewidth=2, alpha=0.7)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Stock Price', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/predictions.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_metrics(metrics):
    """Plot performance metrics"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    colors = sns.color_palette('husl', len(metrics))
    bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold')
    ax.set_ylabel('Value', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('outputs/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main execution function"""
    print("=" * 70)
    print("Time Series Forecasting with LSTM and Attention Mechanism")
    print("=" * 70)
    
    # Load data
    data = load_stock_data('SPY', start_date='2018-01-01')
    print(f"\nData shape: {data.shape}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    
    # Prepare data
    print("\nPreparing data...")
    X_train, y_train, X_val, y_val, X_test, y_test, scaler = prepare_data(
        data, sequence_length=60
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Build and train model
    print("\nBuilding model...")
    forecaster = TimeSeriesForecaster(sequence_length=60, hidden_units=128, attention_units=64)
    forecaster.scaler = scaler
    
    model = forecaster.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    print(model.summary())
    
    print("\nTraining model...")
    history = forecaster.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    metrics, predictions = forecaster.evaluate(X_test, y_test)
    
    print("\nPerformance Metrics:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")
    print("-" * 40)
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_training_history(history)
    plot_predictions(y_test, predictions, scaler)
    plot_metrics(metrics)
    
    # Save model
    print("\nSaving model...")
    forecaster.model.save('outputs/lstm_attention_model.h5')
    
    print("\n" + "=" * 70)
    print("Project completed successfully!")
    print("Check 'outputs/' folder for results and visualizations")
    print("=" * 70)


if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    main()
