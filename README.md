# Value-at-Risk (VaR) Analysis Using Machine Learning

This project estimates the Value-at-Risk (VaR) of a diversified equity portfolio using both traditional Historical Simulation and a machine learning approach leveraging XGBoost regression enhanced by GARCH volatility features.

## Project Overview

The workflow consists of:

1. **Data Collection**  
   Collected daily closing prices for Apple (AAPL), Microsoft (MSFT), and Google (GOOG) from 2015 to 2025 using the `yfinance` library.

2. **Data Preprocessing**  
   Calculated daily returns, constructed a weighted portfolio (40% AAPL, 30% MSFT, 30% GOOG), and cleaned the data.

3. **Exploratory Data Analysis**  
   Computed rolling statistics to understand return behavior and volatility clustering.

4. **Historical Simulation VaR**  
   Estimated the 5th percentile of returns over a rolling 250-day window.

5. **GARCH Volatility Modeling**  
   Modeled time-varying volatility with a GARCH(1,1) model to generate volatility forecasts.

6. **Feature Engineering**  
   Created features including lagged returns, rolling averages, rolling standard deviation, and GARCH volatility.

7. **Target Variable**  
   Defined as the next-day portfolio return for prediction.

8. **Train/Test Split**  
   Used time series cross-validation (`TimeSeriesSplit`) to maintain temporal order in evaluation.

9. **XGBoost Model Training**  
   Trained and evaluated an XGBoost regression model using RMSE and MAE metrics.

10. **VaR Estimation Using Residuals**  
    Computed model-based VaR from residuals and compared it to Historical Simulation VaR.

11. **VaR Breach Analysis**  
    Analyzed breach events where actual returns fell below VaR estimates and calculated breach rates.

12. **Visualization and Reporting**  
    Plotted returns, VaR estimates, and breaches for visual inspection.

## Prerequisites

- Python 3.7 or higher
- Required Python packages:  
  `yfinance`, `pandas`, `numpy`, `matplotlib`, `arch`, `xgboost`, `scikit-learn`

Install dependencies via:

```bash
pip install yfinance pandas numpy matplotlib arch xgboost scikit-learn
