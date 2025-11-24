"""
Exploratory Data Analysis for Time Series Data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')


def load_and_analyze_data(ticker='SPY', start_date='2018-01-01'):
    """Load and perform comprehensive EDA"""
    print(f"Loading {ticker} data...")
    data = yf.download(ticker, start=start_date)
    
    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)
    print(f"Shape: {data.shape}")
    print(f"\nDate Range: {data.index[0].date()} to {data.index[-1].date()}")
    print(f"Total Trading Days: {len(data)}")
    
    print("\n" + "-" * 70)
    print("Statistical Summary:")
    print("-" * 70)
    print(data.describe())
    
    print("\n" + "-" * 70)
    print("Missing Values:")
    print("-" * 70)
    print(data.isnull().sum())
    
    return data


def plot_time_series(data):
    """Plot time series data"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Close price
    axes[0, 0].plot(data.index, data['Close'], linewidth=1.5, color='#2E86AB')
    axes[0, 0].set_title('Closing Price Over Time', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Price ($)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Volume
    axes[0, 1].bar(data.index, data['Volume'], color='#A23B72', alpha=0.6, width=1)
    axes[0, 1].set_title('Trading Volume', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Volume')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Daily returns
    returns = data['Close'].pct_change()
    axes[1, 0].plot(data.index, returns, linewidth=1, color='#F18F01', alpha=0.7)
    axes[1, 0].set_title('Daily Returns', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].set_ylabel('Return (%)')
    axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Moving averages
    ma_30 = data['Close'].rolling(window=30).mean()
    ma_90 = data['Close'].rolling(window=90).mean()
    axes[1, 1].plot(data.index, data['Close'], label='Close', linewidth=1, alpha=0.7)
    axes[1, 1].plot(data.index, ma_30, label='MA-30', linewidth=2)
    axes[1, 1].plot(data.index, ma_90, label='MA-90', linewidth=2)
    axes[1, 1].set_title('Moving Averages', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price ($)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/eda_time_series.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: eda_time_series.png")


def plot_distributions(data):
    """Plot distribution analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    returns = data['Close'].pct_change().dropna()
    
    # Close price distribution
    axes[0, 0].hist(data['Close'], bins=50, color='#06A77D', alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Close Price Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Returns distribution
    axes[0, 1].hist(returns, bins=50, color='#F72585', alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Daily Returns Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Return')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Q-Q plot for returns
    stats.probplot(returns, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Returns vs Normal)', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Box plot for monthly returns
    data_copy = data.copy()
    data_copy['Month'] = data_copy.index.to_period('M')
    data_copy['Returns'] = data_copy['Close'].pct_change()
    monthly_data = data_copy.groupby('Month')['Returns'].apply(list)
    
    axes[1, 1].boxplot([x for x in monthly_data.values if len(x) > 0], 
                       labels=[str(x)[-7:] for x in monthly_data.index[-12:]])
    axes[1, 1].set_title('Monthly Returns Distribution (Last 12 Months)', 
                         fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Month')
    axes[1, 1].set_ylabel('Returns')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('outputs/eda_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: eda_distributions.png")


def plot_correlation_analysis(data):
    """Plot correlation heatmap"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    corr_data = data[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
    
    sns.heatmap(corr_data, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('outputs/eda_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: eda_correlation.png")


def calculate_statistics(data):
    """Calculate and display key statistics"""
    returns = data['Close'].pct_change().dropna()
    
    stats_dict = {
        'Mean Return': returns.mean(),
        'Std Deviation': returns.std(),
        'Skewness': returns.skew(),
        'Kurtosis': returns.kurtosis(),
        'Min Return': returns.min(),
        'Max Return': returns.max(),
        'Volatility (Annual)': returns.std() * np.sqrt(252),
        'Sharpe Ratio': (returns.mean() / returns.std()) * np.sqrt(252)
    }
    
    print("\n" + "=" * 70)
    print("KEY STATISTICS")
    print("=" * 70)
    for key, value in stats_dict.items():
        print(f"{key:<25}: {value:>12.6f}")
    print("=" * 70)
    
    return stats_dict


def main():
    """Main EDA execution"""
    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    
    # Load data
    data = load_and_analyze_data('SPY', '2018-01-01')
    
    # Calculate statistics
    stats_dict = calculate_statistics(data)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    plot_time_series(data)
    plot_distributions(data)
    plot_correlation_analysis(data)
    
    print("\n" + "=" * 70)
    print("EDA completed! Check 'outputs/' folder for visualizations.")
    print("=" * 70)


if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    main()
