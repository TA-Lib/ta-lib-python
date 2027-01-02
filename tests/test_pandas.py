import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd
import pytest

import talib
from talib import stream


def test_MOM():
    values = pd.Series([90.0,88.0,89.0], index=[10, 20, 30])
    result = talib.MOM(values, timeperiod=1)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan, -2, 1])
    assert_array_equal(result.index, [10, 20, 30])
    result = talib.MOM(values, timeperiod=2)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan, np.nan, -1])
    assert_array_equal(result.index, [10, 20, 30])
    result = talib.MOM(values, timeperiod=3)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan, np.nan, np.nan])
    assert_array_equal(result.index, [10, 20, 30])
    result = talib.MOM(values, timeperiod=4)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan, np.nan, np.nan])
    assert_array_equal(result.index, [10, 20, 30])


def test_MOM_leading_pd_na():
    values = pd.Series([pd.NA, 90.0, 88.0, 89.0], index=[10, 20, 30, 40], dtype=object)
    result = talib.MOM(values, timeperiod=1)
    assert_array_equal(result.values, [np.nan, np.nan, -2, 1])
    assert_array_equal(result.index, values.index)
    assert values.iloc[0] is pd.NA


def test_MOM_nullable_keyword():
    values = pd.Series([pd.NA, 90, 88, 89], index=[10, 20, 30, 40], dtype="Int64")
    result = talib.MOM(real=values, timeperiod=1)
    assert_array_equal(result.values, [np.nan, np.nan, -2, 1])
    assert_array_equal(result.index, values.index)


def test_MAVP_keyword_order_preserves_price_index():
    prices = pd.Series([1, 5, 3, 4, 7], index=range(10, 15), dtype=float)
    periods = pd.Series([2, 4, 2, 4, 2], index=range(20, 25), dtype=float)
    expected = talib.MAVP(prices, periods, minperiod=2, maxperiod=4)
    result = talib.MAVP(periods=periods, real=prices, minperiod=2, maxperiod=4)
    pd.testing.assert_series_equal(result, expected)


def test_MAVP():
    a = pd.Series([1,5,3,4,7,3,8,1,4,6], index=range(10, 20), dtype=float)
    b = pd.Series([2,4,2,4,2,4,2,4,2,4], index=range(20, 30), dtype=float)
    result = talib.MAVP(a, b, minperiod=2, maxperiod=4)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan,np.nan,np.nan,3.25,5.5,4.25,5.5,4.75,2.5,4.75])
    assert_array_equal(result.index, range(10, 20))
    sma2 = talib.SMA(a, 2)
    assert isinstance(sma2, pd.Series)
    assert_array_equal(sma2.index, range(10, 20))
    assert_array_equal(result.values[4::2], sma2.values[4::2])
    sma4 = talib.SMA(a, 4)
    assert isinstance(sma4, pd.Series)
    assert_array_equal(sma4.index, range(10, 20))
    assert_array_equal(result.values[3::2], sma4.values[3::2])
    result = talib.MAVP(a, b, minperiod=2, maxperiod=3)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.values, [np.nan,np.nan,4,4,5.5,4.666666666666667,5.5,4,2.5,3.6666666666666665])
    assert_array_equal(result.index, range(10, 20))
    sma3 = talib.SMA(a, 3)
    assert isinstance(sma3, pd.Series)
    assert_array_equal(sma3.index, range(10, 20))
    assert_array_equal(result.values[2::2], sma2.values[2::2])
    assert_array_equal(result.values[3::2], sma3.values[3::2])


def test_stream_MOM():
    values = pd.Series([90.0, 88.0, 89.0], index=[10, 20, 30])
    assert stream.MOM(values, timeperiod=1).value == 1
    assert stream.MOM(values, timeperiod=2).update(94.0) == 6

    handle, filled = stream.MOM.open_and_fill(values, timeperiod=1)
    assert isinstance(filled, pd.Series)
    assert_array_equal(filled.values, talib.MOM(values, timeperiod=1).values)
    assert_array_equal(filled.index, [10, 20, 30])
    assert handle.value == filled.iloc[-1]


def test_stream_MAVP():
    a = pd.Series([1, 5, 3, 4, 7, 3, 8, 1, 4, 6], index=range(10, 20), dtype=float)
    b = pd.Series([2, 4, 2, 4, 2, 4, 2, 4, 2, 4], index=range(20, 30), dtype=float)
    handle, filled = stream.MAVP.open_and_fill(a, b, minperiod=2, maxperiod=4)
    assert isinstance(filled, pd.Series)
    assert_array_equal(filled.values, talib.MAVP(a, b, minperiod=2, maxperiod=4).values)
    assert_array_equal(filled.index, range(10, 20))
    assert handle.value == filled.iloc[-1]


def test_wrapper_dispatch_edge_cases():
    arr = np.linspace(10.0, 20.0, 12, dtype=np.float64)
    idx_a = pd.RangeIndex(100, 112)
    idx_b = pd.RangeIndex(200, 212)
    s_a = pd.Series(arr, index=idx_a)
    s_b = pd.Series(arr * 2.0, index=idx_b)

    # Single Series keyword call preserves index and signature metadata
    res_kw = talib.SMA(real=s_a, timeperiod=3)
    pd.testing.assert_series_equal(res_kw, talib.SMA(s_a, timeperiod=3))
    assert res_kw.index.equals(idx_a)

    # Reversed multi-Series keywords pick the first Series in parameter order
    expected_mavp = talib.MAVP(s_a, s_b, minperiod=2, maxperiod=4)
    pd.testing.assert_series_equal(
        talib.MAVP(periods=s_b, real=s_a, minperiod=2, maxperiod=4),
        expected_mavp,
    )
    pd.testing.assert_series_equal(
        talib.MAVP(s_a, periods=s_b, minperiod=2, maxperiod=4),
        expected_mavp,
    )

    # Mixed ndarray and Series (positional and keyword)
    res_mix_pos = talib.ADD(s_a, arr)
    assert isinstance(res_mix_pos, pd.Series)
    assert res_mix_pos.index.equals(idx_a)
    res_mix_kw = talib.ADD(real0=arr, real1=s_b)
    assert isinstance(res_mix_kw, pd.Series)
    assert res_mix_kw.index.equals(idx_b)

    # Non-native byteorder, strided slice, nullable Float64/Int64, empty Series
    swapped = pd.Series(arr.astype('>f8' if np.little_endian else '<f8'),
                        index=idx_a)
    pd.testing.assert_series_equal(
        talib.SMA(swapped, timeperiod=3), talib.SMA(s_a, timeperiod=3))

    full = np.zeros(24, dtype=np.float64)
    full[::2] = arr
    strided = pd.Series(full, index=range(24))[::2]
    strided.index = idx_a
    pd.testing.assert_series_equal(
        talib.SMA(strided, timeperiod=3), talib.SMA(s_a, timeperiod=3))

    flt = pd.Series([pd.NA, 10.0, 11.0, 12.0, 13.0, 14.0],
                    index=range(6), dtype="Float64")
    res_flt = talib.SMA(flt, timeperiod=2)
    assert_array_equal(res_flt.to_numpy(),
                       talib.SMA(np.array([np.nan, 10., 11., 12., 13., 14.]),
                                 timeperiod=2))
    assert res_flt.index.equals(flt.index)

    empty_s = pd.Series([], dtype=np.float64, index=pd.Index([], dtype=int))
    res_empty = talib.SMA(empty_s, timeperiod=3)
    assert isinstance(res_empty, pd.Series)
    assert len(res_empty) == 0
    assert res_empty.index.equals(empty_s.index)

    # Subclass of pd.Series still works
    class CustomSeries(pd.Series):
        pass

    sub = CustomSeries(arr, index=idx_a)
    pd.testing.assert_series_equal(
        talib.SMA(sub, timeperiod=3), talib.SMA(s_a, timeperiod=3))

    # Passing pandas together with polars fails
    pl = pytest.importorskip('polars')
    with pytest.raises(Exception, match='Cannot mix polars and pandas'):
        talib.ADD(s_a, pl.Series(arr))
    with pytest.raises(Exception, match='Cannot mix polars and pandas'):
        talib.MAVP(s_a, periods=pl.Series(arr), minperiod=2, maxperiod=4)
