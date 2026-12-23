import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd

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
