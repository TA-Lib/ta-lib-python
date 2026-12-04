# Statistic Functions
### BETA - Beta
```python
real = BETA(high, low, timeperiod=5)
```

### CORREL - Pearson's Correlation Coefficient (r)
```python
real = CORREL(high, low, timeperiod=30)
```

### KURTOSIS - Rolling Excess Kurtosis
```python
real = KURTOSIS(close, timeperiod=30)
```

### LINEARREG - Linear Regression
```python
real = LINEARREG(close, timeperiod=14)
```

### LINEARREG_ANGLE - Linear Regression Angle
```python
real = LINEARREG_ANGLE(close, timeperiod=14)
```

### LINEARREG_INTERCEPT - Linear Regression Intercept
```python
real = LINEARREG_INTERCEPT(close, timeperiod=14)
```

### LINEARREG_SLOPE - Linear Regression Slope
```python
real = LINEARREG_SLOPE(close, timeperiod=14)
```

### MEDIAN - Rolling Median
```python
real = MEDIAN(close, timeperiod=30)
```

### PERCENTILE - Percentile (nearest rank)
```python
real = PERCENTILE(close, timeperiod=100, percentile=50)
```

### PERCENTRANK - Percent Rank
```python
real = PERCENTRANK(close, timeperiod=100)
```

### SHARPE - Rolling Sharpe Ratio
```python
real = SHARPE(close, timeperiod=20, riskfreerate=0, annualization=252)
```

### SKEW - Rolling Skewness
```python
real = SKEW(close, timeperiod=30)
```

### SORTINO - Rolling Sortino Ratio
```python
real = SORTINO(close, timeperiod=20, mar=0, annualization=252)
```

### STDDEV - Standard Deviation
```python
real = STDDEV(close, timeperiod=5, nbdev=1)
```

### TSF - Time Series Forecast
```python
real = TSF(close, timeperiod=14)
```

### VAR - Variance
```python
real = VAR(close, timeperiod=5, nbdev=1)
```


[Documentation Index](../doc_index.md)
[FLOAT_RIGHTAll Function Groups](../funcs.md)
