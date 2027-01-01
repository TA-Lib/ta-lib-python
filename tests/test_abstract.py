from concurrent.futures import ThreadPoolExecutor
import re
import threading

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_raises

try:
    from collections import OrderedDict
except ImportError: # handle python 2.6 and earlier
    from ordereddict import OrderedDict

import talib
from talib import abstract, func


def assert_array_not_equal(x, y):
    assert_raises(AssertionError, assert_array_equal, x, y)


def test_pararmeters():
    parameters = abstract.MACD.parameters
    assert all(type(v) == int for k, v in parameters.items())


def test_pandas(ford_2012):
    import pandas
    input_df = pandas.DataFrame(ford_2012)
    input_dict = dict((k, pandas.Series(v)) for k, v in ford_2012.items())

    expected_k, expected_d = func.STOCH(ford_2012['high'], ford_2012['low'], ford_2012['close']) # 5, 3, 0, 3, 0
    output = abstract.Function('stoch', input_df).outputs
    assert isinstance(output, pandas.DataFrame)
    assert_array_equal(expected_k, output['slowk'])
    assert_array_equal(expected_d, output['slowd'])
    output = abstract.Function('stoch', input_dict).outputs
    assert isinstance(output, list)
    assert_array_equal(expected_k, output[0])
    assert_array_equal(expected_d, output[1])

    expected = func.SMA(ford_2012['close'], 10)
    output = abstract.Function('sma', input_df, 10).outputs
    assert isinstance(output, pandas.Series)
    assert_array_equal(expected, output)
    output = abstract.Function('sma', input_dict, 10).outputs
    assert isinstance(output, np.ndarray)
    assert_array_equal(expected, output)


def test_pandas_series(ford_2012):
    import pandas
    input_df = pandas.DataFrame(ford_2012)
    output = talib.SMA(input_df['close'], 10)
    expected = pandas.Series(func.SMA(ford_2012['close'], 10),
                             index=input_df.index)
    pandas.testing.assert_series_equal(output, expected)

    # Test kwargs
    output = talib.SMA(real=input_df['close'], timeperiod=10)
    pandas.testing.assert_series_equal(output, expected)

    # Test talib.func API
    output = func.SMA(input_df['close'], timeperiod=10)
    pandas.testing.assert_series_equal(output, expected)

    # Test multiple outputs such as from BBANDS
    _, output, _ = talib.BBANDS(input_df['close'], 10)
    expected = pandas.Series(func.BBANDS(ford_2012['close'], 10)[1],
                             index=input_df.index)
    pandas.testing.assert_series_equal(output, expected)


def test_pandas_object_series_with_na():
    import pandas
    index = pandas.date_range('2024-01-01', periods=4)
    close = pandas.Series([pandas.NA, 12., 14., 19.], dtype=object, index=index)
    expected = pandas.Series([np.nan, np.nan, 13., 16.5], index=index)

    result = abstract.SMA(close.to_frame('close'), timeperiod=2)
    pandas.testing.assert_series_equal(result, expected)
    assert_array_equal(abstract.SMA({'close': close}, timeperiod=2), expected.to_numpy())
    assert close.iloc[0] is pandas.NA


def test_SMA(ford_2012):
    expected = func.SMA(ford_2012['close'], 10)
    assert_array_equal(expected, abstract.Function('sma', ford_2012, 10).outputs)
    assert_array_equal(expected, abstract.Function('sma')(ford_2012, 10, price='close'))
    assert_array_equal(expected, abstract.Function('sma')(ford_2012, timeperiod=10))
    expected = func.SMA(ford_2012['open'], 10)
    assert_array_equal(expected, abstract.Function('sma', ford_2012, 10, price='open').outputs)
    assert_array_equal(expected, abstract.Function('sma', price='low')(ford_2012, 10, price='open'))
    assert_array_not_equal(expected, abstract.Function('sma', ford_2012, 10, price='open')(timeperiod=20))
    assert_array_not_equal(expected, abstract.Function('sma', ford_2012)(10, price='close'))
    assert_array_not_equal(expected, abstract.Function('sma', 10)(ford_2012, price='high'))
    assert_array_not_equal(expected, abstract.Function('sma', price='low')(ford_2012, 10))
    input_arrays = {'foobarbaz': ford_2012['open']}
    assert_array_equal(expected, abstract.SMA(input_arrays, 10, price='foobarbaz'))


def test_STOCH(ford_2012):
    # check defaults match
    expected_k, expected_d = func.STOCH(ford_2012['high'], ford_2012['low'], ford_2012['close']) # 5, 3, 0, 3, 0
    got_k, got_d = abstract.Function('stoch', ford_2012).outputs
    assert_array_equal(expected_k, got_k)
    assert_array_equal(expected_d, got_d)

    expected_k, expected_d = func.STOCH(ford_2012['high'], ford_2012['low'], ford_2012['close'])
    got_k, got_d = abstract.Function('stoch', ford_2012)(5, 3, 0, 3, 0)
    assert_array_equal(expected_k, got_k)
    assert_array_equal(expected_d, got_d)

    expected_k, expected_d = func.STOCH(ford_2012['high'], ford_2012['low'], ford_2012['close'], 15)
    got_k, got_d = abstract.Function('stoch', ford_2012)(15, 5, 0, 5, 0)
    assert_array_not_equal(expected_k, got_k)
    assert_array_not_equal(expected_d, got_d)

    expected_k, expected_d = func.STOCH(ford_2012['high'], ford_2012['low'], ford_2012['close'], 15, 5, 1, 5, 1)
    got_k, got_d = abstract.Function('stoch', ford_2012)(15, 5, 1, 5, 1)
    assert_array_equal(expected_k, got_k)
    assert_array_equal(expected_d, got_d)


def test_doji_candle(ford_2012):
    expected = func.CDLDOJI(ford_2012['open'], ford_2012['high'], ford_2012['low'], ford_2012['close'])
    got = abstract.Function('CDLDOJI').run(ford_2012)
    assert_array_equal(got, expected)


def test_MAVP(ford_2012):
    mavp = abstract.MAVP
    with pytest.raises(Exception):
        mavp.set_input_arrays(ford_2012)
    input_d = {}
    input_d['close'] = ford_2012['close']
    input_d['periods'] = np.arange(30)
    assert mavp.set_input_arrays(input_d)
    assert mavp.input_arrays == input_d


def test_info():
    stochrsi = abstract.Function('STOCHRSI')
    stochrsi.input_names = {'price': 'open'}
    stochrsi.parameters = {'fastd_matype': talib.MA_Type.EMA}
    expected = {
        'display_name': 'Stochastic Relative Strength Index',
        'function_flags': ['Function has a streaming API'],
        'group': 'Momentum Indicators',
        'input_names': OrderedDict([('price', 'open')]),
        'name': 'STOCHRSI',
        'output_flags': OrderedDict([
            ('fastk', ['Line', 'Output can be positive',
                       'Output can be zero']),
            ('fastd', ['Dashed Line', 'Output can be positive',
                       'Output can be negative', 'Output can be zero']),
            ]),
        'output_names': ['fastk', 'fastd'],
        'parameters': OrderedDict([
            ('timeperiod', 14),
            ('fastk_period', 5),
            ('fastd_period', 3),
            ('fastd_matype', 1),
            ]),
        }
    assert expected == stochrsi.info

    expected = {
        'display_name': 'Bollinger Bands',
        'function_flags': ['Output scale same as input',
                           'Function has a streaming API'],
        'group': 'Overlap Studies',
        'input_names': OrderedDict([('price', 'close')]),
        'name': 'BBANDS',
        'output_flags': OrderedDict([
            ('upperband', ['Values represent an upper limit']),
            ('middleband', ['Line']),
            ('lowerband', ['Values represent a lower limit']),
            ]),
        'output_names': ['upperband', 'middleband', 'lowerband'],
        'parameters': OrderedDict([
            ('timeperiod', 20),
            ('nbdevup', 2),
            ('nbdevdn', 2),
            ('matype', 0),
            ]),
        }
    assert expected == abstract.Function('BBANDS').info


_TA_VERSION = tuple(int(p) for p in talib.__ta_version__.split()[0].split(b'.'))


@pytest.mark.skipif(_TA_VERSION < (0, 8, 2),
                    reason='these flags are newer than TA-Lib C 0.8.1')
def test_flags_newer_than_0_8_1():
    # From 0.8.4 a pattern output carries no display hint.
    line = ['Line'] if _TA_VERSION < (0, 8, 4) else []
    pattern = line + [
               'Bull/Bear Pattern (Bearish < 0, Neutral = 0, Bullish > 0)',
               'Output can be positive',
               'Output can be negative',
               'Output can be zero']
    assert abstract.Function('CDLENGULFING').output_flags == OrderedDict([
        ('integer', pattern + ['Weak Pattern (+/-80 = a weaker form of the pattern)']),
        ])
    assert abstract.Function('CDLHIKKAKE').output_flags == OrderedDict([
        ('integer', line + [
                     'Bull/Bear Pattern (Bearish < 0, Neutral = 0, Bullish > 0)',
                     'Confirmation Pattern (+/-200 = this bar confirms an earlier pattern)',
                     'Output can be positive',
                     'Output can be negative',
                     'Output can be zero']),
        ])

    dpo = abstract.Function('DPO')
    assert 'An output is display-shifted' in dpo.function_flags
    assert dpo.output_flags == OrderedDict([
        ('real', ['Line', 'Output can be positive', 'Output can be negative',
                  'Output can be zero', 'Output is display-shifted']),
        ])

    if _TA_VERSION >= (0, 8, 4):
        assert abstract.Function('CDLSPINNINGTOP').output_flags == OrderedDict([
            ('integer', ['Output can be positive',
                         'Output can be negative',
                         'Output can be zero',
                         'Color Pattern (Black candle < 0, None = 0, White candle > 0)']),
            ])

    ln_flags = abstract.Function('LN').function_flags
    assert 'Uses a transcendental math function' in ln_flags
    assert 'Input must be positive' in ln_flags


def test_input_flags_name_only_price_series():
    # TA-Lib C 0.8.4 adds sign flags (0x100, 0x200, 0x400) to an input's flags
    # word, and a later release may add more bits: none names a price series.
    series = talib._ta_lib._input_price_series
    assert series(0) is None
    assert series(0x100 | 0x200 | 0x400) is None
    assert series(0x2 | 0x4 | 0x8 | 0x100 | 0x400) == ['high', 'low', 'close']
    assert series(0x8 | 0x10000) == ['close']


def test_input_names():
    expected = OrderedDict([('price', 'close')])
    assert expected == abstract.Function('MAMA').input_names

    # test setting input_names
    obv = abstract.Function('OBV')
    expected = OrderedDict([
        ('price', 'open'),
        ('prices', ['volume']),
        ])
    obv.input_names = expected
    assert obv.input_names == expected

    obv.input_names = {
        'price': 'open',
        'prices': ['volume'],
        }
    assert obv.input_names == expected


def test_input_arrays(ford_2012):
    mama = abstract.Function('MAMA')

    # test default setting
    assert mama.get_input_arrays() == {}

    # test setting/getting input_arrays
    assert mama.set_input_arrays(ford_2012)
    assert mama.get_input_arrays() == ford_2012
    with pytest.raises(Exception):
        mama.set_input_arrays({'hello': 'fail', 'world': 'bye'})

    # test only required keys are needed
    willr = abstract.Function('WILLR')
    reqd = willr.input_names['prices']
    input_d = dict([(key, ford_2012[key]) for key in reqd])
    assert willr.set_input_arrays(input_d)
    assert willr.input_arrays == input_d

    # test extraneous keys are ignored
    input_d['extra_stuffs'] = 'you should never see me'
    input_d['date'] = np.random.rand(100)
    assert willr.set_input_arrays(input_d)

    # test missing keys get detected
    input_d['open'] = ford_2012['open']
    input_d.pop('close')
    with pytest.raises(Exception):
        willr.set_input_arrays(input_d)

    # test changing input_names on the Function
    willr.input_names = {'prices': ['high', 'low', 'open']}
    assert willr.set_input_arrays(input_d)


def test_parameters():
    stoch = abstract.Function('STOCH')
    expected = OrderedDict([
        ('fastk_period', 5),
        ('slowk_period', 3),
        ('slowk_matype', 0),
        ('slowd_period', 3),
        ('slowd_matype', 0),
        ])
    assert expected == stoch.parameters

    stoch.parameters = {'fastk_period': 10}
    expected['fastk_period'] = 10
    assert expected == stoch.parameters

    stoch.parameters = {'slowk_period': 8, 'slowd_period': 5}
    expected['slowk_period'] = 8
    expected['slowd_period'] = 5
    assert expected == stoch.parameters

    stoch.parameters = {'slowd_matype': talib.MA_Type.T3}
    expected['slowd_matype'] = 8
    assert expected == stoch.parameters

    stoch.parameters = {
        'slowk_matype': talib.MA_Type.WMA,
        'slowd_matype': talib.MA_Type.EMA,
        }
    expected['slowk_matype'] = 2
    expected['slowd_matype'] = 1
    assert expected == stoch.parameters


def test_lookback():
    assert abstract.Function('SMA', 10).lookback == 9

    stochrsi = abstract.Function('stochrsi', 20, 5, 3)
    assert stochrsi.lookback == 26


def test_call_supports_same_signature_as_func_module(ford_2012):
    adx = abstract.Function('ADX')

    expected = func.ADX(ford_2012['open'], ford_2012['high'], ford_2012['low'])
    output = adx(ford_2012['open'], ford_2012['high'], ford_2012['low'])
    assert_array_equal(expected, output)

    expected_error = re.escape('Too many price arguments: expected 3 (high, low, close)')

    with pytest.raises(TypeError, match=expected_error):
        adx(ford_2012['open'], ford_2012['high'], ford_2012['low'], ford_2012['close'])

    expected_error = re.escape('Not enough price arguments: expected 3 (high, low, close)')

    with pytest.raises(TypeError, match=expected_error):
        adx(ford_2012['open'], ford_2012['high'])


def test_parameter_type_checking(ford_2012):
    sma = abstract.Function('SMA', timeperiod=10)

    expected_error = re.escape('Invalid parameter value for timeperiod (expected int, got float)')

    with pytest.raises(TypeError, match=expected_error):
        sma(ford_2012['close'], 35.5)

    with pytest.raises(TypeError, match=expected_error):
        abstract.Function('SMA', timeperiod=35.5)

    with pytest.raises(TypeError, match=expected_error):
        sma.parameters = {'timeperiod': 35.5}

    with pytest.raises(TypeError, match=expected_error):
        sma.set_parameters(timeperiod=35.5)


def test_real_parameter_accepts_any_real_number(ford_2012):
    expected = func.BBANDS(ford_2012['close'], 20, 3.0, 1.0)
    bbands = abstract.Function('BBANDS')

    for up, dn in ((3, 1), (np.int64(3), np.int64(1)),
                   (np.float32(3.0), np.float32(1.0))):
        assert_array_equal(expected, bbands(ford_2012, 20, up, dn))
        assert_array_equal(expected, bbands(ford_2012, nbdevup=up,
                                            nbdevdn=dn, timeperiod=20))

    bbands.set_parameters(timeperiod=20, nbdevup=3, nbdevdn=np.int64(1))
    assert bbands.parameters['nbdevup'] == 3.0
    assert type(bbands.parameters['nbdevup']) is float
    assert type(bbands.parameters['nbdevdn']) is float
    assert_array_equal(expected, bbands(ford_2012))

    bbands.set_parameters(nbdevup=np.float64(3.0))
    assert type(bbands.parameters['nbdevup']) is np.float64

    with pytest.raises(TypeError, match=re.escape(
            'Invalid parameter value for nbdevup (expected float, got str)')):
        bbands(ford_2012, nbdevup='2')


def test_integer_parameter_accepts_any_integer(ford_2012):
    expected = func.SMA(ford_2012['close'], 10)

    sma = abstract.Function('SMA', timeperiod=np.int64(10))
    assert type(sma.parameters['timeperiod']) is int
    assert sma.lookback == 9
    assert_array_equal(expected, sma(ford_2012))
    assert_array_equal(expected, abstract.SMA(ford_2012, np.int32(10)))

    class Period(int):
        pass
    sma.set_parameters(timeperiod=Period(10))
    assert type(sma.parameters['timeperiod']) is Period

    with pytest.raises(TypeError, match=re.escape(
            'Invalid parameter value for timeperiod (expected int, got float64)')):
        sma(ford_2012, timeperiod=np.float64(10))


def test_call_doesnt_cache_parameters(ford_2012):
    sma = abstract.Function('SMA', timeperiod=10)

    expected = func.SMA(ford_2012['open'], 20)
    output = sma(ford_2012, timeperiod=20, price='open')
    assert_array_equal(expected, output)

    expected = func.SMA(ford_2012['close'], 20)
    output = sma(ford_2012, timeperiod=20)
    assert_array_equal(expected, output)

    expected = func.SMA(ford_2012['close'], 10)
    output = sma(ford_2012)
    assert_array_equal(expected, output)


def test_failed_call_doesnt_cache_parameters(ford_2012):
    sma = abstract.Function('SMA', timeperiod=10)
    expected = func.SMA(ford_2012['close'], 10)

    with pytest.raises(Exception, match='TA_BAD_PARAM'):
        sma(ford_2012, timeperiod=0)
    assert_array_equal(expected, sma(ford_2012))

    with pytest.raises(Exception, match='missing required data key'):
        sma(ford_2012, timeperiod=20, price='missing')
    assert_array_equal(expected, sma(ford_2012))
    assert sma.parameters == {'timeperiod': 10}
    assert sma.input_names == {'price': 'close'}


def test_rejected_set_parameters_changes_nothing():
    macd = abstract.Function('MACD')
    with pytest.raises(TypeError):
        macd.set_parameters(fastperiod=5, slowperiod='26')
    assert macd.parameters == {'fastperiod': 12, 'slowperiod': 26,
                               'signalperiod': 9}


def test_set_parameters_leaves_the_dict_passed_in_alone():
    parameters = {'fastperiod': 5}
    macd = abstract.Function('MACD')
    macd.set_parameters(parameters, slowperiod=20)
    assert macd.parameters == {'fastperiod': 5, 'slowperiod': 20,
                               'signalperiod': 9}
    assert parameters == {'fastperiod': 5}


def test_call_without_arguments():
    with pytest.raises(TypeError, match='Not enough price arguments'):
        abstract.Function('SMA')()

    with pytest.raises(TypeError, match='Not enough price arguments'):
        abstract.Function('SMA')(10)


def test_threading():
    start = threading.Barrier(4)

    def worker(i):
        close = np.random.default_rng(i).random(999 + i * 1000)
        expected = talib.RSI(close, timeperiod=10 + i)
        start.wait()
        for _ in range(20):
            # Share one Function instance, with different inputs and parameters
            # in each thread, to exercise its thread-local state.
            result = abstract.RSI({'close': close}, timeperiod=10 + i)
            assert_array_equal(result, expected)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
@pytest.mark.parametrize("empty", [False, True])
def test_run_with_dataframe(frame_type, empty):
    module = pytest.importorskip(frame_type)
    values = np.array([] if empty else [2.0, 4.0, 6.0, 8.0])
    frame = module.DataFrame({"close": values})
    indicator = abstract.Function('SMA', timeperiod=2)
    result = indicator.run(frame)
    assert isinstance(result, module.Series)
    assert_array_equal(result.to_numpy(), talib.SMA(values, timeperiod=2))
    if frame_type == 'pandas':
        assert result.index.equals(frame.index)
    assert_array_equal(indicator.run().to_numpy(), result.to_numpy())


def test_rejected_set_function_args_changes_nothing(ford_2012):
    macd = abstract.Function('MACD')
    expected_macd = func.MACD(ford_2012['close'])
    macd(ford_2012)
    assert macd._Function__local.outputs_valid

    with pytest.raises(TypeError):
        macd.set_function_args(fastperiod=5, slowperiod='26')
    assert macd.parameters == {'fastperiod': 12, 'slowperiod': 26,
                               'signalperiod': 9}
    assert macd.info['parameters'] == macd.parameters
    assert macd._Function__local.outputs_valid
    assert_array_equal(macd.outputs[0], expected_macd[0])

    with pytest.raises(TypeError):
        macd.set_function_args(5, '26')
    assert macd.parameters == {'fastperiod': 12, 'slowperiod': 26,
                               'signalperiod': 9}
    assert macd.info['parameters'] == macd.parameters
    assert macd._Function__local.outputs_valid

    other_data = {'close': ford_2012['open']}
    with pytest.raises(TypeError):
        macd.set_function_args(ford_2012, 5, '26', price='open')
    assert macd.input_arrays == ford_2012
    assert macd.input_names == {'price': 'close'}
    assert macd.info['input_names'] == {'price': 'close'}
    assert macd.parameters == {'fastperiod': 12, 'slowperiod': 26,
                               'signalperiod': 9}
    assert macd.info['parameters'] == macd.parameters
    assert macd._Function__local.outputs_valid
    assert_array_equal(macd.outputs[0], expected_macd[0])

    sma = abstract.Function('SMA', timeperiod=10)
    expected_sma = func.SMA(ford_2012['close'], 10)
    sma(ford_2012)
    assert sma._Function__local.outputs_valid

    with pytest.raises(TypeError):
        sma.set_function_args(price='open', timeperiod='bad')
    assert sma.input_names == {'price': 'close'}
    assert sma.info['input_names'] == {'price': 'close'}
    assert sma._Function__local.outputs_valid
    assert_array_equal(sma.outputs, expected_sma)

    with pytest.raises(Exception, match='missing required data key'):
        sma.set_function_args({'high': ford_2012['high']}, price='open')
    assert sma.input_arrays == ford_2012
    assert sma.input_names == {'price': 'close'}
    assert sma.info['input_names'] == {'price': 'close'}
    assert sma._Function__local.outputs_valid
    assert_array_equal(sma.outputs, expected_sma)

    # Valid calls keep existing precedence and update metadata and outputs.
    macd.set_function_args(other_data, 5, 26, signalperiod=4)
    assert macd.input_arrays == other_data
    assert macd.parameters == {'fastperiod': 5, 'slowperiod': 26,
                               'signalperiod': 4}
    assert macd.info['parameters'] == macd.parameters
    assert_array_equal(macd.outputs[0],
                       func.MACD(other_data['close'], 5, 26, 4)[0])
