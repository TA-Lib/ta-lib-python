# About

This is a Python wrapper for [TA-Lib](https://ta-lib.org). From the homepage:

> TA-Lib implements the standard technical analysis algorithms used across the
> industry, and is often the reference other libraries test their results
> against.
>
> * 200+ indicators: ADX, MACD, RSI, Stochastic, Bollinger Bands and more,
>   plus candlestick pattern recognition
> * Batch and streaming: compute a whole array, or update one bar at a time
>   without recomputing the history
> * Native in five languages: C/C++, Java, C#, Rust and TypeScript

`ta-lib-python` uses [Cython](https://cython.org) and [Numpy](https://numpy.org)
to efficiently and cleanly bind to the native C library.

#### [Install TA-Lib](install.md) or [Read the Docs](doc_index.md)

## Examples

Similar to TA-Lib, the function interface provides a lightweight wrapper of
the exposed TA-Lib indicators.

Each function returns an output array and have default values for their
parameters, unless specified as keyword arguments. Typically, these functions
will have an initial "lookback" period (a required number of observations
before an output is generated) set to ``NaN``.

The lookback is function-specific and may be larger than the `timeperiod`
parameter. For example, ``RSI(timeperiod=14)`` needs 15 price observations,
because the first RSI value is based on 14 consecutive price changes.

All of the following examples use the function API:

```python
import numpy
import talib

close = numpy.random.random(100)
```

Calculate a simple moving average of the close prices:

```python
output = talib.SMA(close)
```

Calculating bollinger bands, with triple exponential moving average:

```python
from talib import MA_Type

upper, middle, lower = talib.BBANDS(close, matype=MA_Type.T3)
```

Calculating momentum of the close prices, with a time period of 5:

```python
output = talib.MOM(close, timeperiod=5)
```

Functions documented as having an unstable period start with that extra
unstable-period setting at ``0``. ``get_unstable_period()`` only reports a
non-zero value after you call ``set_unstable_period()`` yourself.

Instead of a count, ``set_unstable_period()`` also takes an Auto level. With
``talib.set_unstable_period('ALL', talib.UNSTABLE_AUTO_PREC_4)`` each function
works out how many leading values to discard, so that the first 4 significant
digits of what it returns no longer depend on where your data starts;
``UNSTABLE_AUTO_PREC_8`` targets 8. ``get_unstable_period()`` then returns the
level. See [Unstable Period](https://ta-lib.org/api/unstable-period/#auto).

For incremental calculations on new bars, see [Using the Streaming API](stream.md).

## Abstract API Quick Start

If you're already familiar with using the function API, you should feel right
at home using the abstract API. Every function takes the same input, passed
as a dictionary of Numpy arrays:

```python
import numpy as np
# note that all ndarrays must be the same length!
inputs = {
    'open': np.random.random(100),
    'high': np.random.random(100),
    'low': np.random.random(100),
    'close': np.random.random(100),
    'volume': np.random.random(100)
}
```

Functions can either be imported directly or instantiated by name:

```python
from talib import abstract
sma = abstract.SMA
sma = abstract.Function('sma')
```

From there, calling functions is basically the same as the function API:

```python
from talib.abstract import *
output = SMA(input_arrays, timeperiod=25) # calculate on close prices by default
output = SMA(input_arrays, timeperiod=25, price='open') # calculate on opens
upper, middle, lower = BBANDS(input_arrays, 20, 2, 2)
slowk, slowd = STOCH(input_arrays, 5, 3, 0, 3, 0) # uses high, low, close by default
slowk, slowd = STOCH(input_arrays, 5, 3, 0, 3, 0, prices=['high', 'low', 'open'])
```

Learn about more advanced usage of TA-Lib [here](abstract.md).

## Supported Indicators and Functions

We can show all the TA functions supported by TA-Lib, either as a `list` or
as a `dict` sorted by group (e.g. "Overlap Studies", "Momentum Indicators",
etc):

```python
import talib

# list of functions
for name in talib.get_functions():
    print(name)

# dict of functions by group
for group, names in talib.get_function_groups().items():
    print(group)
    for name in names:
        print(f"  {name}")
```

### Function Groups

* [Overlap Studies](func_groups/overlap_studies.md)
* [Momentum Indicators](func_groups/momentum_indicators.md)
* [Volume Indicators](func_groups/volume_indicators.md)
* [Cycle Indicators](func_groups/cycle_indicators.md)
* [Price Transform](func_groups/price_transform.md)
* [Volatility Indicators](func_groups/volatility_indicators.md)
* [Pattern Recognition](func_groups/pattern_recognition.md)
* [Statistic Functions](func_groups/statistic_functions.md)
* [Math Transform](func_groups/math_transform.md)
* [Math Operators](func_groups/math_operators.md)

#### [Overlap Studies](func_groups/overlap_studies.md)

```text
ACCBANDS             Acceleration Bands
ALLIGATOR            Williams Alligator
ALMA                 Arnaud Legoux Moving Average
BBANDS               Bollinger Bands
CE                   Chandelier Exit
CKSP                 Chande Kroll Stop
CPR                  Central Pivot Range
DEMA                 Double Exponential Moving Average
DONCHIAN             Donchian Channels
EMA                  Exponential Moving Average
FRAMA                Fractal Adaptive Moving Average
HMA                  Hull Moving Average
HT_TRENDLINE         Hilbert Transform - Instantaneous Trendline
ICHIMOKU             Ichimoku Kinko Hyo
KAMA                 Kaufman Adaptive Moving Average
KC                   Keltner Channels
MA                   Moving average
MAENV                Moving Average Envelope
MAMA                 MESA Adaptive Moving Average
MAVP                 Moving average with variable period
MCGD                 McGinley Dynamic
MIDPOINT             MidPoint over period
MIDPRICE             Midpoint Price over period
RMA                  Wilder's Smoothed Moving Average
SAR                  Parabolic SAR
SAREXT               Parabolic SAR - Extended
SMA                  Simple Moving Average
SSF                  Ehlers SuperSmoother Filter
SUPERTREND           SuperTrend
SWAK_BUTTER          Swiss Army Knife - Butterworth Filter
SWAK_GAUSS           Swiss Army Knife - Gaussian Filter
T3                   Triple Exponential Moving Average (T3)
TEMA                 Triple Exponential Moving Average
TRIMA                Triangular Moving Average
VIDYA                Variable Index Dynamic Average
VWMA                 Volume Weighted Moving Average
WMA                  Weighted Moving Average
ZIGZAG               Zig Zag
ZLEMA                Zero-Lag Exponential Moving Average
```

#### [Momentum Indicators](func_groups/momentum_indicators.md)

```text
AC                   Accelerator/Decelerator Oscillator
ADX                  Average Directional Movement Index
ADXR                 Average Directional Movement Index Rating
AO                   Awesome Oscillator
APO                  Absolute Price Oscillator
AROON                Aroon
AROONOSC             Aroon Oscillator
ASI                  Wilder Accumulative Swing Index
BOP                  Balance Of Power
CCI                  Commodity Channel Index
CG                   Center of Gravity Oscillator
CHOP                 Choppiness Index
CHOPTR               Choppiness Index (True Range Box)
CMO                  Chande Momentum Oscillator
CMOU                 Chande Momentum Oscillator (Unsmoothed)
COPPOCK              Coppock Curve
CRSI                 Connors Relative Strength Index
CTI                  Correlation Trend Indicator
DOSC                 Derivative Oscillator
DPO                  Detrended Price Oscillator
DX                   Directional Movement Index
ER                   Kaufman Efficiency Ratio
ERI                  Elder Ray Index (Bull Power / Bear Power)
FISHER               Fisher Transform
FOSC                 Forecast Oscillator
FRACTAL              Williams Fractal
GATOR                Gator Oscillator
IBS                  Internal Bar Strength
IMI                  Intraday Momentum Index
KDJ                  KDJ Stochastic
KST                  Know Sure Thing (Pring)
KSTEXT               Know Sure Thing with controllable MA type
MACD                 Moving Average Convergence/Divergence
MACDEXT              MACD with controllable MA type
MACDFIX              Moving Average Convergence/Divergence Fix 12/26
MACDV                MACD-V, Volatility Normalised Momentum
MFI                  Money Flow Index
MINUS_DI             Minus Directional Indicator
MINUS_DM             Minus Directional Movement
MOM                  Momentum
PLUS_DI              Plus Directional Indicator
PLUS_DM              Plus Directional Movement
PPO                  Percentage Price Oscillator
PSO                  Premier Stochastic Oscillator
PSY                  Psychological Line
QSTICK               Qstick
ROC                  Rate of change : ((price/prevPrice)-1)*100
ROCP                 Rate of change Percentage: (price-prevPrice)/prevPrice
ROCR                 Rate of change ratio: (price/prevPrice)
ROCR100              Rate of change ratio 100 scale: (price/prevPrice)*100
RSI                  Relative Strength Index
SI                   Wilder Swing Index
SMI                  Stochastic Momentum Index
SQZMOM               Squeeze Momentum and Level
STC                  Schaff Trend Cycle
STOCH                Stochastic
STOCHF               Stochastic Fast
STOCHRSI             Stochastic Relative Strength Index
TRIX                 1-day Rate-Of-Change (ROC) of a Triple Smooth EMA
TSI                  True Strength Index
ULTOSC               Ultimate Oscillator
VHF                  Vertical Horizontal Filter
VORTEX               Vortex Indicator
WAD                  Williams' Accumulation/Distribution
WAVETREND            WaveTrend Oscillator
WILLR                Williams' %R
```

#### [Volume Indicators](func_groups/volume_indicators.md)

```text
AD                   Chaikin A/D Line
ADOSC                Chaikin A/D Oscillator
CMF                  Chaikin Money Flow
EFI                  Elder's Force Index
EMV                  Arms Ease of Movement
KVO                  Klinger Volume Oscillator
MARKETFI             Market Facilitation Index
NVI                  Negative Volume Index
OBV                  On Balance Volume
PVI                  Positive Volume Index
PVO                  Percentage Volume Oscillator
PVT                  Price Volume Trend
RVOL                 Relative Volume
VWAP                 Volume Weighted Average Price
```

#### [Cycle Indicators](func_groups/cycle_indicators.md)

```text
HT_DCPERIOD          Hilbert Transform - Dominant Cycle Period
HT_DCPHASE           Hilbert Transform - Dominant Cycle Phase
HT_PHASOR            Hilbert Transform - Phasor Components
HT_SINE              Hilbert Transform - SineWave
HT_TRENDMODE         Hilbert Transform - Trend vs Cycle Mode
SWAK_2PHP            Swiss Army Knife - Two-Pole High-Pass Filter
SWAK_BP              Swiss Army Knife - Band-Pass Filter
SWAK_HP              Swiss Army Knife - High-Pass Filter
```

#### [Price Transform](func_groups/price_transform.md)

```text
AVGDEV               Average Deviation
AVGPRICE             Average Price
HA                   Heikin-Ashi Candles
MEDPRICE             Median Price
TYPPRICE             Typical Price
WCLPRICE             Weighted Close Price
```

#### [Volatility Indicators](func_groups/volatility_indicators.md)

```text
ADR                  Average Day Range
ATR                  Average True Range
BBW                  Bollinger BandWidth
CVI                  Chaikin's Volatility
MASSI                Mass Index
NATR                 Normalized Average True Range
PERCENTB             Bollinger Bands %B
ROGERSSATCHELL       Rogers-Satchell Volatility
RVI                  Relative Volatility Index
RVIR                 Relative Volatility Index, refined high/low form
TRANGE               True Range
ULCER                Ulcer Index
ULCER_ROLL           Ulcer Index, rolling high
```

#### [Pattern Recognition](func_groups/pattern_recognition.md)

```text
CDL2CROWS            Two Crows
CDL3BLACKCROWS       Three Black Crows
CDL3INSIDE           Three Inside Up/Down
CDL3LINESTRIKE       Three-Line Strike
CDL3OUTSIDE          Three Outside Up/Down
CDL3STARSINSOUTH     Three Stars In The South
CDL3WHITESOLDIERS    Three Advancing White Soldiers
CDLABANDONEDBABY     Abandoned Baby
CDLADVANCEBLOCK      Advance Block
CDLBELTHOLD          Belt-hold
CDLBREAKAWAY         Breakaway
CDLCLOSINGMARUBOZU   Closing Marubozu
CDLCONCEALBABYSWALL  Concealing Baby Swallow
CDLCOUNTERATTACK     Counterattack
CDLDARKCLOUDCOVER    Dark Cloud Cover
CDLDOJI              Doji
CDLDOJISTAR          Doji Star
CDLDRAGONFLYDOJI     Dragonfly Doji
CDLENGULFING         Engulfing Pattern
CDLEVENINGDOJISTAR   Evening Doji Star
CDLEVENINGSTAR       Evening Star
CDLGAPSIDESIDEWHITE  Up/Down-gap side-by-side white lines
CDLGRAVESTONEDOJI    Gravestone Doji
CDLHAMMER            Hammer
CDLHANGINGMAN        Hanging Man
CDLHARAMI            Harami Pattern
CDLHARAMICROSS       Harami Cross Pattern
CDLHIGHWAVE          High-Wave Candle
CDLHIKKAKE           Hikkake Pattern
CDLHIKKAKEMOD        Modified Hikkake Pattern
CDLHOMINGPIGEON      Homing Pigeon
CDLIDENTICAL3CROWS   Identical Three Crows
CDLINNECK            In-Neck Pattern
CDLINVERTEDHAMMER    Inverted Hammer
CDLKICKING           Kicking
CDLKICKINGBYLENGTH   Kicking - bull/bear determined by the longer marubozu
CDLLADDERBOTTOM      Ladder Bottom
CDLLONGLEGGEDDOJI    Long Legged Doji
CDLLONGLINE          Long Line Candle
CDLMARUBOZU          Marubozu
CDLMATCHINGLOW       Matching Low
CDLMATHOLD           Mat Hold
CDLMORNINGDOJISTAR   Morning Doji Star
CDLMORNINGSTAR       Morning Star
CDLONNECK            On-Neck Pattern
CDLPIERCING          Piercing Pattern
CDLRICKSHAWMAN       Rickshaw Man
CDLRISEFALL3METHODS  Rising/Falling Three Methods
CDLSEPARATINGLINES   Separating Lines
CDLSHOOTINGSTAR      Shooting Star
CDLSHORTLINE         Short Line Candle
CDLSPINNINGTOP       Spinning Top
CDLSTALLEDPATTERN    Stalled Pattern
CDLSTICKSANDWICH     Stick Sandwich
CDLTAKURI            Takuri (Dragonfly Doji with very long lower shadow)
CDLTASUKIGAP         Tasuki Gap
CDLTHRUSTING         Thrusting Pattern
CDLTRISTAR           Tristar Pattern
CDLUNIQUE3RIVER      Unique 3 River
CDLUPSIDEGAP2CROWS   Upside Gap Two Crows
CDLXSIDEGAP3METHODS  Upside/Downside Gap Three Methods
```

#### [Statistic Functions](func_groups/statistic_functions.md)

```text
BETA                 Beta
CORREL               Pearson's Correlation Coefficient (r)
KURTOSIS             Rolling Excess Kurtosis
LINEARREG            Linear Regression
LINEARREG_ANGLE      Linear Regression Angle
LINEARREG_INTERCEPT  Linear Regression Intercept
LINEARREG_SLOPE      Linear Regression Slope
MEDIAN               Rolling Median
PERCENTILE           Percentile (nearest rank)
PERCENTRANK          Percent Rank
SHARPE               Rolling Sharpe Ratio
SKEW                 Rolling Skewness
SORTINO              Rolling Sortino Ratio
STDDEV               Standard Deviation
TSF                  Time Series Forecast
VAR                  Variance
```

#### [Math Transform](func_groups/math_transform.md)

```text
ACOS                 Vector Trigonometric ACos
ASIN                 Vector Trigonometric ASin
ATAN                 Vector Trigonometric ATan
CEIL                 Vector Ceil
COS                  Vector Trigonometric Cos
COSH                 Vector Trigonometric Cosh
EXP                  Vector Arithmetic Exp
FLOOR                Vector Floor
LN                   Vector Log Natural
LOG10                Vector Log10
SIN                  Vector Trigonometric Sin
SINH                 Vector Trigonometric Sinh
SQRT                 Vector Square Root
TAN                  Vector Trigonometric Tan
TANH                 Vector Trigonometric Tanh
```

#### [Math Operators](func_groups/math_operators.md)

```text
ADD                  Vector Arithmetic Add
CUMSUM               Cumulative Sum
DIV                  Vector Arithmetic Div
MAX                  Highest value over a specified period
MAXINDEX             Index of highest value over a specified period
MIN                  Lowest value over a specified period
MININDEX             Index of lowest value over a specified period
MINMAX               Lowest and highest values over a specified period
MINMAXINDEX          Indexes of lowest and highest values over a specified period
MULT                 Vector Arithmetic Mult
SUB                  Vector Arithmetic Subtraction
SUM                  Summation
```
