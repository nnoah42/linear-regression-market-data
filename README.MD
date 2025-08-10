# Linear Regression on Market Data

This project performs simple linear regression on historical market data from a Kaggle dataset (licensed under CC0 Public Domain). The goal is to predict daily returns based on lagged returns.

## Files

- `15m_data.csv`: Raw market data (Kaggle dataset).  
- `use_these_splits.py`: Creates train/test splits of daily returns.  
- `linear_regression_lag_1.py`: Linear regression using 1 lag.  
- `linear_regression_lag2.py`: Linear regression using 2 lags with numpy.  
- `load_calc.py`: Data processing and plotting of lagged returns.

## How to run

1. Download the `15m_data.csv` file from Kaggle and place it in the project directory.  
2. Install dependencies:  
   ```bash
   pip install pandas numpy matplotlib