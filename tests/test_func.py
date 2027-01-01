import subprocess
import sys
import textwrap

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_array_almost_equal
import pytest

import talib
from talib import abstract, func


def test_talib_version():
    required = tuple(int(p) for p in talib.TA_LIB_C_REQUIRED.split('.'))
    installed = tuple(int(p) for p in talib.__ta_version__.split()[0].split(b'.'))
    assert installed >= required


def test_num_functions():
    assert len(talib.get_functions()) == 250
    assert len(talib.__TA_FUNCTION_NAMES__) == 250


def test_every_grouped_function_is_bound():
    # get_functions() reads the hand-written group dict; __TA_FUNCTION_NAMES__
    # comes from the C header. A count on one side cannot see a hole in the other.
    assert set(talib.get_functions()) == set(talib.__TA_FUNCTION_NAMES__)


def test_get_function_groups_returns_independent_lists():
    momentum = talib.get_function_groups()['Momentum Indicators']
    name = momentum.pop()
    try:
        assert name in talib.get_function_groups()['Momentum Indicators']
        assert name in talib.get_functions()
    finally:
        momentum.append(name)


def test_input_wrong_type():
    a1 = np.arange(10, dtype=int)
    with pytest.raises(Exception):
        func.MOM(a1)


def test_input_lengths():
    a1 = np.arange(10, dtype=float)
    a2 = np.arange(11, dtype=float)
    with pytest.raises(Exception):
        func.BOP(a2, a1, a1, a1)
    with pytest.raises(Exception):
        func.BOP(a1, a2, a1, a1)
    with pytest.raises(Exception):
        func.BOP(a1, a1, a2, a1)
    with pytest.raises(Exception):
        func.BOP(a1, a1, a1, a2)


def test_input_allnans():
    a = np.arange(20, dtype=float)
    a[:] = np.nan
    r = func.RSI(a)
    assert np.all(np.isnan(r))


@pytest.mark.skipif(sys.platform == 'win32', reason='the guard page uses mprotect')
def test_input_empty():
    # The empty inputs sit right after an inaccessible page, so a read before the
    # buffer faults at once; unguarded, it corrupts the heap silently, and an abort,
    # if any, lands much later. Hence the child process.
    script = textwrap.dedent("""
        import ctypes, mmap
        import numpy as np, talib
        from talib import abstract, func
        page = mmap.PAGESIZE
        buf = mmap.mmap(-1, 2 * page)
        start = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        assert libc.mprotect(start, page, 0) == 0, ctypes.get_errno()
        empty = np.frombuffer(buf, dtype=np.float64, count=0, offset=page)
        bars = np.linspace(10.0, 20.0, 100)
        names = ('open', 'high', 'low', 'close', 'volume', 'periods')

        def outputs(result):
            return result if isinstance(result, list) else [result]

        for name in talib.get_functions():
            got = outputs(abstract.Function(name)(dict.fromkeys(names, empty)))
            ref = outputs(abstract.Function(name)(dict.fromkeys(names, bars)))
            assert [(len(o), o.dtype) for o in got] == [(0, o.dtype) for o in ref], name
        assert len(func.MA(empty, timeperiod=1)) == 0
        for got in (func.SMA(empty, timeperiod=0), func.BBANDS(empty, nbdevup=-1e40),
                    func.MINMAXINDEX(empty, timeperiod=1)):
            assert all(len(o) == 0 for o in (got if isinstance(got, tuple) else (got,)))
        print('ok')
    """)
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, 'ok'), done.stderr[-2000:]


def test_input_nans():
    a1 = np.arange(10, dtype=float)
    a2 = np.arange(10, dtype=float)
    a2[0] = np.nan
    a2[1] = np.nan
    r1, r2 = func.AROON(a1, a2, 2)
    assert_array_equal(r1, [np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0, 0, 0])
    assert_array_equal(r2, [np.nan, np.nan, np.nan, np.nan, 100, 100, 100, 100, 100, 100])
    r1, r2 = func.AROON(a2, a1, 2)
    assert_array_equal(r1, [np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0, 0, 0])
    assert_array_equal(r2, [np.nan, np.nan, np.nan, np.nan, 100, 100, 100, 100, 100, 100])


def test_unstable_period():
    a = np.arange(10, dtype=float)
    r = func.EMA(a, 3)
    assert_array_equal(r, [np.nan, np.nan, 1, 2, 3, 4, 5, 6, 7, 8])
    talib.set_unstable_period('EMA', 5)
    r = func.EMA(a, 3)
    assert_array_equal(r, [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 6, 7, 8])
    talib.set_unstable_period('EMA', 0)


# One entry per real unstable-period id in TA-Lib C.  Each id is named after
# the function it controls, so every case simply calls that same function.
def _unstable_period_cases():
    n = 400
    rs = np.random.RandomState(1)
    close = np.cumsum(rs.randn(n)) + 100.0
    high = close + rs.rand(n) + 0.5
    low = close - rs.rand(n) - 0.5
    open_ = close + rs.rand(n) - 0.5
    return {
        'ADX': lambda: func.ADX(high, low, close),
        'ATR': lambda: func.ATR(high, low, close),
        'CMO': lambda: func.CMO(close),
        'DX': lambda: func.DX(high, low, close),
        'EMA': lambda: func.EMA(close),
        'HT_DCPERIOD': lambda: func.HT_DCPERIOD(close),
        'HT_DCPHASE': lambda: func.HT_DCPHASE(close),
        'HT_PHASOR': lambda: func.HT_PHASOR(close)[0],
        'HT_SINE': lambda: func.HT_SINE(close)[0],
        'HT_TRENDLINE': lambda: func.HT_TRENDLINE(close),
        'HT_TRENDMODE': lambda: func.HT_TRENDMODE(close),
        'KAMA': lambda: func.KAMA(close),
        'MAMA': lambda: func.MAMA(close)[0],
        'MINUS_DI': lambda: func.MINUS_DI(high, low, close),
        'MINUS_DM': lambda: func.MINUS_DM(high, low),
        'NATR': lambda: func.NATR(high, low, close),
        'PLUS_DI': lambda: func.PLUS_DI(high, low, close),
        'PLUS_DM': lambda: func.PLUS_DM(high, low),
        'RSI': lambda: func.RSI(close),
        'T3': lambda: func.T3(close),
        'RMA': lambda: func.RMA(close),
        'HA': lambda: func.HA(open_, high, low, close)[0],
        'RVI': lambda: func.RVI(close),
        'FRAMA': lambda: func.FRAMA(high, low),
        'MCGD': lambda: func.MCGD(close),
        'VIDYA': lambda: func.VIDYA(close),
        'STC': lambda: func.STC(close),
        'SWAK_GAUSS': lambda: func.SWAK_GAUSS(close),
        'SWAK_BUTTER': lambda: func.SWAK_BUTTER(close),
        'SWAK_HP': lambda: func.SWAK_HP(close),
        'SWAK_2PHP': lambda: func.SWAK_2PHP(close),
        'SWAK_BP': lambda: func.SWAK_BP(close),
        'FISHER': lambda: func.FISHER(high, low)[0],
        'SSF': lambda: func.SSF(close),
    }


UNSTABLE_PERIOD_CASES = _unstable_period_cases()


def _leading_unset(result):
    # TA-Lib writes nothing before its lookback: real outputs stay NaN there,
    # the one integer output (HT_TRENDMODE) stays 0.
    valid = ~np.isnan(result) if result.dtype.kind == 'f' else result != 0
    assert valid.any(), 'no valid output to measure'
    return int(np.argmax(valid))


# NOTE: this has to be a behavioural test.  set_unstable_period() and
# get_unstable_period() look the id up in the same table, so a wrong id
# round-trips perfectly -- which is how ta-lib-python shipped a table that
# pointed 'RSI' at PLUS_DM for two years (issue #752).  Only checking that the
# setting moves THAT function's own output can catch it.  Please do not
# "simplify" this into a get/set assertion.
@pytest.mark.parametrize('name', sorted(UNSTABLE_PERIOD_CASES))
def test_unstable_period_moves_its_own_function(name):
    call = UNSTABLE_PERIOD_CASES[name]
    talib.set_unstable_period(name, 0)
    unshifted = call()
    baseline = _leading_unset(unshifted)
    assert baseline > 0 or abstract.Function(name).lookback == 0
    try:
        talib.set_unstable_period(name, 5)
        shifted = call()
        assert _leading_unset(shifted) == baseline + 5
        # an unstable period only discards warm-up bars, so whatever both runs
        # do emit has to be identical -- this pins the shift to a pure delay
        assert_array_equal(shifted[baseline + 5:], unshifted[baseline + 5:])
    finally:
        talib.set_unstable_period(name, 0)
    assert _leading_unset(call()) == baseline


def test_unstable_period_takes_an_auto_level():
    close = np.cumsum(np.random.RandomState(2).randn(2000)) + 100.0
    talib.set_unstable_period('ALL', 0)
    plain = _leading_unset(func.EMA(close, 30))
    try:
        talib.set_unstable_period('ALL', talib.UNSTABLE_AUTO_PREC_4)
        assert talib.get_unstable_period('EMA') == talib.UNSTABLE_AUTO_PREC_4
        prec4 = _leading_unset(func.EMA(close, 30))
        talib.set_unstable_period('EMA', talib.UNSTABLE_AUTO_PREC_8)
        assert talib.get_unstable_period('EMA') == talib.UNSTABLE_AUTO_PREC_8
        prec8 = _leading_unset(func.EMA(close, 30))
    finally:
        talib.set_unstable_period('ALL', 0)
    assert plain < prec4 < prec8 < len(close)


def test_unstable_period_all():
    talib.set_unstable_period('ALL', 0)
    baseline = {name: _leading_unset(call())
                for name, call in UNSTABLE_PERIOD_CASES.items()}
    lookback = {name: abstract.Function(name).lookback for name in UNSTABLE_PERIOD_CASES}
    try:
        talib.set_unstable_period('ALL', 3)
        for name, call in UNSTABLE_PERIOD_CASES.items():
            # a function built on another unstable one moves by both
            grown = abstract.Function(name).lookback - lookback[name]
            assert grown == 3 * {'STC': 2}.get(name, 1), name
            assert _leading_unset(call()) == baseline[name] + grown, name
    finally:
        talib.set_unstable_period('ALL', 0)
    for name, call in UNSTABLE_PERIOD_CASES.items():
        assert _leading_unset(call()) == baseline[name], name


# These three are accepted for backwards compatibility only: TA-Lib C retired
# their unstable-period slots.  They must stay no-ops -- aliasing them to the
# inner ADX/RSI would give them side effects on every other function.
@pytest.mark.parametrize('name', ['ADXR', 'MFI', 'STOCHRSI'])
def test_unstable_period_retired_is_a_warning_and_a_noop(name):
    talib.set_unstable_period('ALL', 0)
    before = {n: _leading_unset(call())
              for n, call in UNSTABLE_PERIOD_CASES.items()}
    with pytest.deprecated_call():
        talib.set_unstable_period(name, 5)
    with pytest.deprecated_call():
        assert talib.get_unstable_period(name) == 0
    for n, call in UNSTABLE_PERIOD_CASES.items():
        assert _leading_unset(call()) == before[n], n


def test_MIN(series):
    result = func.MIN(series, timeperiod=4)
    i = np.where(~np.isnan(result))[0][0]
    assert len(series) == len(result)
    assert result[i + 1] == 93.780
    assert result[i + 2] == 93.780
    assert result[i + 3] == 92.530
    assert result[i + 4] == 92.530
    values = np.array([np.nan, 5., 4., 3., 5., 7.])
    result = func.MIN(values, timeperiod=2)
    assert_array_equal(result, [np.nan, np.nan, 4, 3, 3, 5])


def test_MAX(series):
    result = func.MAX(series, timeperiod=4)
    i = np.where(~np.isnan(result))[0][0]
    assert len(series) == len(result)
    assert result[i + 2] == 95.090
    assert result[i + 3] == 95.090
    assert result[i + 4] == 94.620
    assert result[i + 5] == 94.620


def test_MOM():
    values = np.array([90.0,88.0,89.0])
    result = func.MOM(values, timeperiod=1)
    assert_array_equal(result, [np.nan, -2, 1])
    result = func.MOM(values, timeperiod=2)
    assert_array_equal(result, [np.nan, np.nan, -1])
    result = func.MOM(values, timeperiod=3)
    assert_array_equal(result, [np.nan, np.nan, np.nan])
    result = func.MOM(values, timeperiod=4)
    assert_array_equal(result, [np.nan, np.nan, np.nan])


def test_BBANDS(series):
    upper, middle, lower = func.BBANDS(
        series,
        timeperiod=20,
        nbdevup=2.0,
        nbdevdn=2.0,
        matype=talib.MA_Type.EMA
    )
    i = np.where(~np.isnan(upper))[0][0]
    assert len(upper) == len(middle) == len(lower) == len(series)
    # assert abs(upper[i + 0] - 98.0734) < 1e-3
    assert abs(middle[i + 0] - 92.8910) < 1e-3
    assert abs(lower[i + 0] - 87.7086) < 1e-3
    # assert abs(upper[i + 13] - 93.674) < 1e-3
    assert abs(middle[i + 13] - 87.679) < 1e-3
    assert abs(lower[i + 13] - 81.685) < 1e-3


def test_DEMA(series):
    result = func.DEMA(series)
    i = np.where(~np.isnan(result))[0][0]
    assert len(series) == len(result)
    assert abs(result[i + 1] - 86.765) < 1e-3
    assert abs(result[i + 2] - 86.942) < 1e-3
    assert abs(result[i + 3] - 87.089) < 1e-3
    assert abs(result[i + 4] - 87.656) < 1e-3


def test_EMAEMA(series):
    result = func.EMA(series, timeperiod=2)
    result = func.EMA(result, timeperiod=2)
    i = np.where(~np.isnan(result))[0][0]
    assert len(series) == len(result)
    assert i == 2


def test_CDL3BLACKCROWS():
    o = np.array([39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 39.00, 40.32, 40.51, 38.09, 35.00, 27.66, 30.80])
    h = np.array([40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 40.84, 41.69, 40.84, 38.12, 35.50, 31.74, 32.51])
    l = np.array([35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 39.26, 36.73, 33.37, 30.03, 27.03, 28.31])
    c = np.array([40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.29, 40.46, 37.08, 33.37, 30.03, 31.46, 28.31])

    result = func.CDL3BLACKCROWS(o, h, l, c)
    assert_array_equal(result, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -100, 0, 0])


def test_RSI():
    a = np.array([0.00000024, 0.00000024, 0.00000024,
      0.00000024, 0.00000024, 0.00000023,
      0.00000024, 0.00000024, 0.00000024,
      0.00000024, 0.00000023, 0.00000024,
      0.00000023, 0.00000024, 0.00000023,
      0.00000024, 0.00000024, 0.00000023,
      0.00000023, 0.00000023], dtype='float64')
    result = func.RSI(a, 10)
    assert_array_almost_equal(result, [np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,33.333333333333329,51.351351351351347,39.491916859122398,51.84807024709005,42.25953803191981,52.101824405061215,52.101824405061215,43.043664867691085,43.043664867691085,43.043664867691085])
    result = func.RSI(a * 100000, 10)
    assert_array_almost_equal(result, [np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,33.333333333333329,51.351351351351347,39.491916859122398,51.84807024709005,42.25953803191981,52.101824405061215,52.101824405061215,43.043664867691085,43.043664867691085,43.043664867691085])


def test_MAVP():
    a = np.array([1,5,3,4,7,3,8,1,4,6], dtype=float)
    b = np.array([2,4,2,4,2,4,2,4,2,4], dtype=float)
    result = func.MAVP(a, b, minperiod=2, maxperiod=4)
    assert_array_equal(result, [np.nan,np.nan,np.nan,3.25,5.5,4.25,5.5,4.75,2.5,4.75])
    sma2 = func.SMA(a, 2)
    assert_array_equal(result[4::2], sma2[4::2])
    sma4 = func.SMA(a, 4)
    assert_array_equal(result[3::2], sma4[3::2])
    result = func.MAVP(a, b, minperiod=2, maxperiod=3)
    assert_array_equal(result, [np.nan,np.nan,4,4,5.5,4.666666666666667,5.5,4,2.5,3.6666666666666665])
    sma3 = func.SMA(a, 3)
    assert_array_equal(result[2::2], sma2[2::2])
    assert_array_equal(result[3::2], sma3[3::2])


def test_MAXINDEX():
    import talib as func
    import numpy as np
    a = np.array([1., 2, 3, 4, 5, 6, 7, 8, 7, 7, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5, 15])
    b = func.MA(a, 10)
    c = func.MAXINDEX(b, 10)
    assert_array_equal(c, [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,16,16,16,21])
    d = np.array([1., 2, 3])
    e = func.MAXINDEX(d, 10)
    assert_array_equal(e, [0,0,0])


# TA-Lib C may compute these with a vectorized math library that differs from
# numpy's in the last bits, so compare within a tolerance, not bit for bit.
MATH_TRANSFORM_DOMAINS = {
    'ACOS': (np.arccos, -0.99, 0.99),
    'ASIN': (np.arcsin, -0.99, 0.99),
    'ATAN': (np.arctan, -50.0, 50.0),
    'CEIL': (np.ceil, -50.0, 50.0),
    'COS': (np.cos, -10.0, 10.0),
    'COSH': (np.cosh, -20.0, 20.0),
    'EXP': (np.exp, -20.0, 20.0),
    'FLOOR': (np.floor, -50.0, 50.0),
    'LN': (np.log, 0.01, 1000.0),
    'LOG10': (np.log10, 0.01, 1000.0),
    'SIN': (np.sin, -10.0, 10.0),
    'SINH': (np.sinh, -20.0, 20.0),
    'SQRT': (np.sqrt, 0.01, 1000.0),
    'TAN': (np.tan, -1.4, 1.4),
    'TANH': (np.tanh, -5.0, 5.0),
}


@pytest.mark.parametrize('name', sorted(MATH_TRANSFORM_DOMAINS))
def test_math_transform_matches_numpy(name):
    reference, low, high = MATH_TRANSFORM_DOMAINS[name]
    x = np.linspace(low, high, 1001)
    assert_allclose(getattr(func, name)(x), reference(x), rtol=1e-13)


# The func API bakes each parameter's default into its own signature, while the
# abstract API reads them from the library. They have to agree, for every function.
def test_func_and_abstract_agree():
    n = 200
    rs = np.random.RandomState(4)
    close = np.cumsum(rs.randn(n)) + 100.0
    inputs = {
        'open': close + rs.rand(n) - 0.5,
        'high': close + rs.rand(n) + 0.5,
        'low': close - rs.rand(n) - 0.5,
        'close': close,
        'volume': rs.rand(n) * 1e6 + 1e5,
        'real': close,
        'real0': close,
        'real1': close + rs.rand(n),
        'periods': np.full(n, 10.0),
    }
    for name in talib.__TA_FUNCTION_NAMES__:
        function = abstract.Function(name)
        args = []
        for series in function.input_names.values():
            args += [inputs[s] for s in series] if isinstance(series, list) else [inputs[series]]
        got = getattr(func, name)(*args)
        want = function(inputs)
        got = list(got) if isinstance(got, tuple) else [got]
        want = want if isinstance(want, list) else [want]
        assert len(got) == len(want), name
        for a, b in zip(got, want):
            assert len(a) == n, name
            assert_array_equal(a, b, err_msg=name)


# The moving averages TA-Lib C added to TA_MAType after 0.6.  MA runs VIDYA
# with a CMO period of (3n+2)/4, not VIDYA's own default.
@pytest.mark.parametrize('matype,name,kwargs', [
    (talib.MA_Type.HMA, 'HMA', {}),
    (talib.MA_Type.ZLEMA, 'ZLEMA', {}),
    (talib.MA_Type.RMA, 'RMA', {}),
    (talib.MA_Type.VIDYA, 'VIDYA', {'cmoperiod': 15}),
    (talib.MA_Type.ALMA, 'ALMA', {}),
    (talib.MA_Type.SSF, 'SSF', {}),
])
def test_MA_dispatches_to_the_new_types(matype, name, kwargs):
    a = np.cumsum(np.random.RandomState(3).randn(200)) + 100.0
    assert_array_equal(func.MA(a, 20, matype), getattr(func, name)(a, 20, **kwargs))


def test_ZIGZAG_pivot_index_is_in_the_callers_coordinates():
    # Like MAXINDEX, outPivotIdx is a bar index, so leading NaN bars move it.
    rs = np.random.RandomState(5)
    close = np.cumsum(rs.randn(300)) + 100.0
    high, low = close + rs.rand(300) + 0.5, close - rs.rand(300) - 0.5
    pad = 7
    nan = np.full(pad, np.nan)
    lookback = abstract.Function('ZIGZAG').lookback
    zigzag, trend, pivot = func.ZIGZAG(high, low)
    assert len(set(pivot[lookback:])) > 1 and len(set(trend[lookback:])) > 1
    for got in (func.ZIGZAG(np.r_[nan, high], np.r_[nan, low]),
                abstract.ZIGZAG({'high': np.r_[nan, high], 'low': np.r_[nan, low]})):
        assert_array_equal(got[0][pad:], zigzag)
        assert_array_equal(got[1][pad:], trend)
        assert_array_equal(got[2][pad + lookback:], pivot[lookback:] + pad)


def test_MA_DISABLED_and_DEFAULT():
    a = np.cumsum(np.random.RandomState(3).randn(200)) + 100.0
    assert_array_equal(func.MA(a, 20, talib.MA_Type.DISABLED), a)
    # MA's own default is SMA, so it cannot tell DEFAULT from SMA. APO's is EMA.
    assert_array_equal(func.APO(a, matype=talib.MA_Type.DEFAULT),
                       func.APO(a, matype=talib.MA_Type.EMA))


def test_non_native_byteorder_and_unaligned_float64():
    from talib import stream

    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    non_native = '>f8' if sys.byteorder == 'little' else '<f8'
    swapped = values.astype(non_native)
    expected = func.SMA(values, timeperiod=2)

    assert_array_equal(func.SMA(swapped, timeperiod=2), expected)
    assert_array_equal(func.SMA(swapped[:0], timeperiod=2), expected[:0])
    assert_array_equal(func.SMA(swapped[:1], timeperiod=2), expected[:1])
    assert_array_equal(func.SMA(swapped[::-1], timeperiod=2),
                       func.SMA(values[::-1], timeperiod=2))
    assert_array_equal(func.SMA(swapped[::2], timeperiod=2),
                       func.SMA(values[::2], timeperiod=2))
    assert_array_equal(abstract.SMA({'close': swapped}, timeperiod=2), expected)
    assert (stream.SMA(swapped, timeperiod=2).value
            == stream.SMA(values, timeperiod=2).value)
    handle, filled = stream.SMA.open_and_fill(swapped, timeperiod=2)
    assert_array_equal(filled, expected)
    assert handle.value == expected[-1]

    raw = bytearray(values.nbytes + 1)
    unaligned = np.frombuffer(raw, dtype=np.float64, count=len(values), offset=1)
    unaligned[:] = values
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    assert_array_equal(func.SMA(unaligned, timeperiod=2), expected)
    assert stream.SMA(unaligned, timeperiod=2).value == expected[-1]
    assert_array_equal(func.ADD(swapped[::-1], unaligned),
                       func.ADD(values[::-1], values))

    ro_swapped = swapped.copy()
    ro_swapped.flags.writeable = False
    assert_array_equal(func.SMA(ro_swapped, timeperiod=2), expected)

    unaligned.flags.writeable = False
    assert_array_equal(func.SMA(unaligned, timeperiod=2), expected)
    assert swapped.dtype == np.dtype(non_native)
