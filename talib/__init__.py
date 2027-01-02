
import atexit
from functools import cache, wraps
from inspect import signature

import numpy as np

# If polars is available, wrap talib functions so that they support
# polars.Series input
try:
    from polars import Series as _pl_Series
except ImportError as import_error:
    try:
        if not isinstance(import_error, ModuleNotFoundError) or import_error.name != 'polars':
            # Propagate the error when the module exists but failed to be imported.
            raise import_error
    # `ModuleNotFoundError` was introduced in Python 3.6.
    except NameError:
        pass

    # polars not available, nothing to wrap
    _pl_Series = None

# If pandas is available, wrap talib functions so that they support
# pandas.Series input
try:
    from pandas import Series as _pd_Series
except ImportError as import_error:
    try:
        if not isinstance(import_error, ModuleNotFoundError) or import_error.name != 'pandas':
            # Propagate the error when the module exists but failed to be imported.
            raise import_error
    # `ModuleNotFoundError` was introduced in Python 3.6.
    except NameError:
        pass

    # pandas not available, nothing to wrap
    _pd_Series = None

if _pl_Series is not None or _pd_Series is not None:

    _signature = cache(signature)
    _ndarray = np.ndarray
    _float64 = np.dtype(np.float64)
    _nan = float('nan')
    _NON_SERIES = frozenset((int, float, bool, type(None), _ndarray))

    def _pandas_values(series):
        if type(series) is _pd_Series:
            values = series._values
            if type(values) is _ndarray:
                dtype = values.dtype
                if dtype is _float64:
                    return values
                if dtype.kind != 'O':
                    return values.astype(_float64, copy=False)
                return series.to_numpy(na_value=_nan).astype(
                    _float64, copy=False)
            return series.to_numpy(dtype=_float64, na_value=_nan, copy=False)
        values = series.to_numpy()
        # Object arrays can still contain pd.NA, which float() cannot convert.
        # Leave the zero-copy float64 path alone.
        if values.dtype.kind == 'O':
            values = series.to_numpy(na_value=_nan)
        return values.astype(float, copy=False)

    def _wrap_pd(result, index):
        if type(result) is tuple:
            return tuple([_pd_Series(arr, index=index, copy=False)
                          for arr in result])
        return _pd_Series(result, index=index, copy=False)

    def _wrap_pl(result):
        if type(result) is tuple:
            return tuple([_pl_Series(arr) for arr in result])
        return _pl_Series(result)

    def _dispatch_slow(func, args, kwds):
        found_pd = False
        found_pl = False
        pos_pd_index = None
        kw_pd_index = None
        pd_count = 0
        has_kw_pd = False
        has_kw_pl = False

        for a in args:
            t = type(a)
            if t in _NON_SERIES:
                continue
            if _pd_Series is not None and isinstance(a, _pd_Series):
                found_pd = True
                pd_count += 1
                if pos_pd_index is None:
                    pos_pd_index = a.index
            elif _pl_Series is not None and isinstance(a, _pl_Series):
                found_pl = True

        if kwds:
            for v in kwds.values():
                t = type(v)
                if t in _NON_SERIES:
                    continue
                if _pd_Series is not None and isinstance(v, _pd_Series):
                    has_kw_pd = True
                    found_pd = True
                    pd_count += 1
                    kw_pd_index = v.index
                elif _pl_Series is not None and isinstance(v, _pl_Series):
                    has_kw_pl = True
                    found_pl = True

        if not (found_pd or found_pl):
            return func(*args, **kwds) if kwds else func(*args)

        if found_pl and found_pd:
            raise Exception("Cannot mix polars and pandas")

        if found_pl:
            _args = [a.to_numpy().astype(float, copy=False)
                     if isinstance(a, _pl_Series) else a for a in args]
            if has_kw_pl:
                _kwds = {k: v.to_numpy().astype(float, copy=False)
                         if isinstance(v, _pl_Series) else v
                         for k, v in kwds.items()}
                return _wrap_pl(func(*_args, **_kwds))
            return _wrap_pl(func(*_args, **kwds) if kwds else func(*_args))

        # Use the first Series in parameter order, even for reversed keywords.
        if pos_pd_index is not None:
            index = pos_pd_index
        elif pd_count == 1:
            index = kw_pd_index
        else:
            bound = _signature(func).bind(*args, **kwds)
            index = next(arg.index for arg in bound.arguments.values()
                         if isinstance(arg, _pd_Series))

        _args = [_pandas_values(a) if isinstance(a, _pd_Series) else
                 a for a in args] if args else args
        if has_kw_pd:
            _kwds = {k: _pandas_values(v) if isinstance(v, _pd_Series) else
                     v for k, v in kwds.items()}
            return _wrap_pd(func(*_args, **_kwds), index)
        return _wrap_pd(func(*_args, **kwds) if kwds else func(*_args), index)

    def _wrapper(func):
        @wraps(func)
        def wrapper(*args, **kwds):
            n = len(args)
            if n == 1:
                arg0 = args[0]
                t0 = type(arg0)
                if t0 is _ndarray:
                    if not kwds:
                        return func(arg0)
                    for v in kwds.values():
                        if type(v) not in _NON_SERIES:
                            return _dispatch_slow(func, args, kwds)
                    return func(arg0, **kwds)
                if t0 is _pd_Series:
                    index = arg0.index
                    if not kwds:
                        return _wrap_pd(func(_pandas_values(arg0)), index)
                    for v in kwds.values():
                        if type(v) not in _NON_SERIES:
                            return _dispatch_slow(func, args, kwds)
                    return _wrap_pd(func(_pandas_values(arg0), **kwds), index)
                if t0 is _pl_Series:
                    arr0 = arg0.to_numpy().astype(float, copy=False)
                    if not kwds:
                        return _wrap_pl(func(arr0))
                    for v in kwds.values():
                        if type(v) not in _NON_SERIES:
                            return _dispatch_slow(func, args, kwds)
                    return _wrap_pl(func(arr0, **kwds))
            elif n > 1 and not kwds:
                a0 = args[0]
                if type(a0) is _ndarray:
                    t1 = type(args[1])
                    if t1 is _ndarray or t1 is int or t1 is float:
                        if n == 2:
                            return func(a0, args[1])
                        t2 = type(args[2])
                        if t2 is _ndarray or t2 is int or t2 is float:
                            if n == 3:
                                return func(a0, args[1], args[2])
                            t3 = type(args[3])
                            if n == 4 and (
                                t3 is _ndarray or t3 is int or t3 is float
                            ):
                                return func(a0, args[1], args[2], args[3])
            return _dispatch_slow(func, args, kwds)

        return wrapper
else:
    _wrapper = lambda x: x


# The TA-Lib C library this wrapper is built against
TA_LIB_C_REQUIRED = '0.8.4'

try:
    from ._ta_lib import (
        _ta_initialize, _ta_shutdown, MA_Type, __ta_version__,
        _ta_set_unstable_period as set_unstable_period,
        _ta_get_unstable_period as get_unstable_period,
        UNSTABLE_AUTO_PREC_4, UNSTABLE_AUTO_PREC_8,
        _ta_set_compatibility as set_compatibility,
        _ta_get_compatibility as get_compatibility,
        InsufficientHistory,
        __TA_FUNCTION_NAMES__
    )
except ImportError as error:
    # Loading the extension resolves its symbols against whatever TA-Lib C is
    # installed. Linking never catches a too-old library -- a shared object may
    # keep undefined symbols -- so a missing function shows up here instead, as
    # "undefined symbol: TA_CMF_Lookback" or the macOS/Windows equivalent.
    raise ImportError(
        '%s\n\n'
        'talib could not load its extension module. This build requires the '
        'TA-Lib C library %s or later; an older one is missing functions this '
        'wrapper calls. See https://ta-lib.org/install/'
        % (error, TA_LIB_C_REQUIRED)
    ) from error

# import all the func and stream functions
from ._ta_lib import *

# wrap them for polars or pandas support
func = __import__("_ta_lib", globals(), locals(), __TA_FUNCTION_NAMES__, level=1)
for func_name in __TA_FUNCTION_NAMES__:
    wrapped_func = _wrapper(getattr(func, func_name))
    setattr(func, func_name, wrapped_func)
    globals()[func_name] = wrapped_func

from . import stream

__version__ = '0.8.5'

# In order to use this python library, talib (i.e. this __file__) will be
# imported at some point, either explicitly or indirectly via talib.func
# or talib.abstract. Here, we handle initializing and shutting down the
# underlying TA-Lib. Initialization happens on import, before any other TA-Lib
# functions are called. Finally, when the python process exits, we shutdown
# the underlying TA-Lib.

_ta_initialize()
atexit.register(_ta_shutdown, True)

__function_groups__ = {
    'Cycle Indicators': [
        'HT_DCPERIOD',
        'HT_DCPHASE',
        'HT_PHASOR',
        'HT_SINE',
        'HT_TRENDMODE',
        'SWAK_2PHP',
        'SWAK_BP',
        'SWAK_HP',
        ],
    'Math Operators': [
        'ADD',
        'CUMSUM',
        'DIV',
        'MAX',
        'MAXINDEX',
        'MIN',
        'MININDEX',
        'MINMAX',
        'MINMAXINDEX',
        'MULT',
        'SUB',
        'SUM',
        ],
    'Math Transform': [
        'ACOS',
        'ASIN',
        'ATAN',
        'CEIL',
        'COS',
        'COSH',
        'EXP',
        'FLOOR',
        'LN',
        'LOG10',
        'SIN',
        'SINH',
        'SQRT',
        'TAN',
        'TANH',
        ],
    'Momentum Indicators': [
        'AC',
        'ADX',
        'ADXR',
        'AO',
        'APO',
        'AROON',
        'AROONOSC',
        'ASI',
        'BOP',
        'CCI',
        'CG',
        'CHOP',
        'CHOPTR',
        'CMO',
        'CMOU',
        'COPPOCK',
        'CRSI',
        'CTI',
        'DOSC',
        'DPO',
        'DX',
        'ER',
        'ERI',
        'FISHER',
        'FOSC',
        'FRACTAL',
        'GATOR',
        'IBS',
        'IMI',
        'KDJ',
        'KST',
        'KSTEXT',
        'MACD',
        'MACDEXT',
        'MACDFIX',
        'MACDV',
        'MFI',
        'MINUS_DI',
        'MINUS_DM',
        'MOM',
        'PLUS_DI',
        'PLUS_DM',
        'PPO',
        'PSO',
        'PSY',
        'QSTICK',
        'ROC',
        'ROCP',
        'ROCR',
        'ROCR100',
        'RSI',
        'SI',
        'SMI',
        'SQZMOM',
        'STC',
        'STOCH',
        'STOCHF',
        'STOCHRSI',
        'TRIX',
        'TSI',
        'ULTOSC',
        'VHF',
        'VORTEX',
        'WAD',
        'WAVETREND',
        'WILLR',
        ],
    'Overlap Studies': [
        'ACCBANDS',
        'ALLIGATOR',
        'ALMA',
        'BBANDS',
        'CE',
        'CKSP',
        'CPR',
        'DEMA',
        'DONCHIAN',
        'EMA',
        'FRAMA',
        'HMA',
        'HT_TRENDLINE',
        'ICHIMOKU',
        'KAMA',
        'KC',
        'MA',
        'MAENV',
        'MAMA',
        'MAVP',
        'MCGD',
        'MIDPOINT',
        'MIDPRICE',
        'RMA',
        'SAR',
        'SAREXT',
        'SMA',
        'SSF',
        'SUPERTREND',
        'SWAK_BUTTER',
        'SWAK_GAUSS',
        'T3',
        'TEMA',
        'TRIMA',
        'VIDYA',
        'VWMA',
        'WMA',
        'ZIGZAG',
        'ZLEMA',
        ],
    'Pattern Recognition': [
        'CDL2CROWS',
        'CDL3BLACKCROWS',
        'CDL3INSIDE',
        'CDL3LINESTRIKE',
        'CDL3OUTSIDE',
        'CDL3STARSINSOUTH',
        'CDL3WHITESOLDIERS',
        'CDLABANDONEDBABY',
        'CDLADVANCEBLOCK',
        'CDLBELTHOLD',
        'CDLBREAKAWAY',
        'CDLCLOSINGMARUBOZU',
        'CDLCONCEALBABYSWALL',
        'CDLCOUNTERATTACK',
        'CDLDARKCLOUDCOVER',
        'CDLDOJI',
        'CDLDOJISTAR',
        'CDLDRAGONFLYDOJI',
        'CDLENGULFING',
        'CDLEVENINGDOJISTAR',
        'CDLEVENINGSTAR',
        'CDLGAPSIDESIDEWHITE',
        'CDLGRAVESTONEDOJI',
        'CDLHAMMER',
        'CDLHANGINGMAN',
        'CDLHARAMI',
        'CDLHARAMICROSS',
        'CDLHIGHWAVE',
        'CDLHIKKAKE',
        'CDLHIKKAKEMOD',
        'CDLHOMINGPIGEON',
        'CDLIDENTICAL3CROWS',
        'CDLINNECK',
        'CDLINVERTEDHAMMER',
        'CDLKICKING',
        'CDLKICKINGBYLENGTH',
        'CDLLADDERBOTTOM',
        'CDLLONGLEGGEDDOJI',
        'CDLLONGLINE',
        'CDLMARUBOZU',
        'CDLMATCHINGLOW',
        'CDLMATHOLD',
        'CDLMORNINGDOJISTAR',
        'CDLMORNINGSTAR',
        'CDLONNECK',
        'CDLPIERCING',
        'CDLRICKSHAWMAN',
        'CDLRISEFALL3METHODS',
        'CDLSEPARATINGLINES',
        'CDLSHOOTINGSTAR',
        'CDLSHORTLINE',
        'CDLSPINNINGTOP',
        'CDLSTALLEDPATTERN',
        'CDLSTICKSANDWICH',
        'CDLTAKURI',
        'CDLTASUKIGAP',
        'CDLTHRUSTING',
        'CDLTRISTAR',
        'CDLUNIQUE3RIVER',
        'CDLUPSIDEGAP2CROWS',
        'CDLXSIDEGAP3METHODS',
        ],
    'Price Transform': [
        'AVGDEV',
        'AVGPRICE',
        'HA',
        'MEDPRICE',
        'TYPPRICE',
        'WCLPRICE',
        ],
    'Statistic Functions': [
        'BETA',
        'CORREL',
        'KURTOSIS',
        'LINEARREG',
        'LINEARREG_ANGLE',
        'LINEARREG_INTERCEPT',
        'LINEARREG_SLOPE',
        'MEDIAN',
        'PERCENTILE',
        'PERCENTRANK',
        'SHARPE',
        'SKEW',
        'SORTINO',
        'STDDEV',
        'TSF',
        'VAR',
        ],
    'Volatility Indicators': [
        'ADR',
        'ATR',
        'BBW',
        'CVI',
        'MASSI',
        'NATR',
        'PERCENTB',
        'ROGERSSATCHELL',
        'RVI',
        'RVIR',
        'TRANGE',
        'ULCER',
        'ULCER_ROLL',
        ],
    'Volume Indicators': [
        'AD',
        'ADOSC',
        'CMF',
        'EFI',
        'EMV',
        'KVO',
        'MARKETFI',
        'NVI',
        'OBV',
        'PVI',
        'PVO',
        'PVT',
        'RVOL',
        'VWAP',
        ],
    }

def get_functions():
    """
    Returns a list of all the functions supported by TALIB
    """
    ret = []
    for group in __function_groups__:
        ret.extend(__function_groups__[group])
    return ret

def get_function_groups():
    """
    Returns a dict with keys of function-group names and values of lists
    of function names ie {'group_names': ['function_names']}
    """
    return {group: names.copy() for group, names in __function_groups__.items()}

__all__ = ['get_functions', 'get_function_groups', 'InsufficientHistory', 'stream'] + __TA_FUNCTION_NAMES__
