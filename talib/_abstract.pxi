'''
This file Copyright (c) 2013 Brian A Cappello <briancappello at gmail>
'''
import threading
try:
    from collections import OrderedDict
except ImportError: # handle python 2.6 and earlier
    from ordereddict import OrderedDict
from cython.operator cimport dereference as deref
import numbers
import numpy
import operator
import sys

cimport numpy as np
cimport _ta_lib as lib
# NOTE: _ta_check_success, MA_Type is defined in _common.pxi

np.import_array() # Initialize the NumPy C API

_FLOAT64_DTYPE = numpy.dtype(numpy.float64)
_NAN = float('nan')
_INT_OPT_TYPES = frozenset((lib.TA_OptInput_IntegerList,
                            lib.TA_OptInput_IntegerRange))
_REAL_OPT_TYPES = frozenset((lib.TA_OptInput_RealList,
                             lib.TA_OptInput_RealRange))

# lookup for TALIB input parameters which don't define expected price series inputs
_INPUT_PRICE_SERIES_DEFAULTS = {'price':   'close',
                                'price0':  'high',
                                'price1':  'low',
                                'periods': 'periods', # only used by MAVP; not a price series!
                                }

_INPUT_ARRAYS_TYPES = [dict]
_ARRAY_TYPES = [np.ndarray]

# allow use of pandas.DataFrame for input arrays
try:
    import pandas
    from . import _pandas_values
    _INPUT_ARRAYS_TYPES.append(pandas.DataFrame)
    _ARRAY_TYPES.append(pandas.Series)
    _PANDAS_DATAFRAME = pandas.DataFrame
    _PANDAS_SERIES = pandas.Series
except ImportError as import_error:
    try:
        if not isinstance(import_error, ModuleNotFoundError) or import_error.name != 'pandas':
            # Propagate the error when the module exists but failed to be imported.
            raise import_error
    # `ModuleNotFoundError` was introduced in Python 3.6.
    except NameError:
        pass
    _PANDAS_DATAFRAME = None
    _PANDAS_SERIES = None

# allow use of polars.DataFrame for input arrays
try:
    import polars
    _INPUT_ARRAYS_TYPES.append(polars.DataFrame)
    _ARRAY_TYPES.append(polars.Series)
    _POLARS_DATAFRAME = polars.DataFrame
    _POLARS_SERIES = polars.Series
except ImportError as import_error:
    try:
        if not isinstance(import_error, ModuleNotFoundError) or import_error.name != 'polars':
            # Propagate the error when the module exists but failed to be imported.
            raise import_error
    # `ModuleNotFoundError` was introduced in Python 3.6.
    except NameError:
        pass

    _POLARS_DATAFRAME = None
    _POLARS_SERIES = None

_INPUT_ARRAYS_TYPES = tuple(_INPUT_ARRAYS_TYPES)
_ARRAY_TYPES = tuple(_ARRAY_TYPES)


if sys.version >= '3':

    def str2bytes(s):
        return bytes(s, 'ascii')

    def bytes2str(b):
        return b.decode('ascii')

else:

    def str2bytes(s):
        return s

    def bytes2str(b):
        return b

class Function(object):
    """
    This is a pythonic wrapper around TALIB's abstract interface. It is
    intended to simplify using individual TALIB functions by providing a
    unified interface for setting/controlling input data, setting function
    parameters and retrieving results. Input data consists of a ``dict`` of
    ``numpy`` arrays (or a ``pandas.DataFrame`` or ``polars.DataFrame``), one
    array for each of open, high, low, close and volume. This can be set with
    the set_input_arrays() method. Which keyed array(s) are used as inputs when
    calling the function is controlled using the input_names property.

    This class gets initialized with a TALIB function name and optionally an
    input_arrays object. It provides the following primary functions for
    setting inputs and retrieving results:

    ---- input_array/TA-function-parameter set-only functions -----
    - set_input_arrays(input_arrays)
    - set_function_args([input_arrays,] [param_args_andor_kwargs])

    Documentation for param_args_andor_kwargs can be seen by printing the
    Function instance or programmatically via the info, input_names and
    parameters properties.

    ----- result-returning functions -----
    - the outputs property wraps a method which ensures results are always valid
    - run([input_arrays]) # calls set_input_arrays and returns self.outputs
    - FunctionInstance([input_arrays,] [param_args_andor_kwargs]) # calls set_function_args and returns self.outputs
    """

    def __init__(self, function_name, func_object, *args, **kwargs):
        # make sure the function_name is valid and define all of our variables
        self.__name = function_name.upper()
        self.__namestr = self.__name
        self.__name = str2bytes(self.__name)

        # thread-local storage
        self.__localdata = threading.local()

        # finish initializing: query the TALIB abstract interface and set arguments
        self.set_function_args(*args, **kwargs)
        self.func_object = func_object

    @property
    def __local(self):
        local = self.__localdata
        if not hasattr(local, 'info'):
            local.info = None
            local.input_arrays = {}

            # dictionaries of function args. keys are input/opt_input/output parameter names
            local.input_names = OrderedDict()
            local.opt_inputs = OrderedDict()
            local.outputs = OrderedDict()
            local.outputs_valid = False

            # function info
            local.info = _ta_getFuncInfo(self.__name)

            # inputs (price series names)
            for i in xrange(local.info.pop('num_inputs')):
                info = _ta_getInputParameterInfo(self.__name, i)
                input_name = info['name']
                if info['price_series'] is None:
                    info['price_series'] = _INPUT_PRICE_SERIES_DEFAULTS[input_name]
                local.input_names[input_name] = info
            local.info['input_names'] = self.input_names

            # optional inputs (function parameters)
            for i in xrange(local.info.pop('num_opt_inputs')):
                info = _ta_getOptInputParameterInfo(self.__name, i)
                param_name = info['name']
                local.opt_inputs[param_name] = info
            local.info['parameters'] = self.parameters

            # outputs
            local.info['output_flags'] = OrderedDict()
            for i in xrange(local.info.pop('num_outputs')):
                info = _ta_getOutputParameterInfo(self.__name, i)
                output_name = info['name']
                local.info['output_flags'][output_name] = info['flags']
                local.outputs[output_name] = None
            local.info['output_names'] = self.output_names
        return local

    @property
    def info(self):
        """
        Returns a copy of the function's info dict.
        """
        return self.__local.info.copy()

    @property
    def function_flags(self):
        """
        Returns any function flags defined for this indicator function.
        """
        return self.__local.info['function_flags']

    @property
    def output_flags(self):
        """
        Returns the flags for each output for this indicator function.
        """
        return self.__local.info['output_flags'].copy()

    def get_input_names(self):
        """
        Returns the dict of input price series names that specifies which
        of the ndarrays in input_arrays will be used to calculate the function.
        """
        local = self.__local
        ret = OrderedDict()
        for input_name in local.input_names:
            ret[input_name] = local.input_names[input_name]['price_series']
        return ret

    def set_input_names(self, input_names):
        """
        Sets the input price series names to use.
        """
        local = self.__local
        for input_name, price_series in input_names.items():
            local.input_names[input_name]['price_series'] = price_series
            local.info['input_names'][input_name] = price_series
        local.outputs_valid = False

    input_names = property(get_input_names, set_input_names)

    def get_input_arrays(self):
        """
        Returns a copy of the dict of input arrays in use.
        """
        local = self.__local
        if _POLARS_DATAFRAME is not None \
            and isinstance(local.input_arrays, _POLARS_DATAFRAME):
            return local.input_arrays.clone()
        else:
            return local.input_arrays.copy()

    def set_input_arrays(self, input_arrays):
        """
        Sets the dict of input_arrays to use. Returns True/False for
        subclasses:

        If input_arrays is a dict with the keys open, high, low, close and
        volume, it is assigned as the input_array to use and this function
        returns True, returning False otherwise. If you implement your own
        data type and wish to subclass Function, you should wrap this function
        with an if-statement:

        class CustomFunction(Function):
            def __init__(self, function_name):
                Function.__init__(self, function_name)

            def set_input_arrays(self, input_data):
                if Function.set_input_arrays(self, input_data):
                    return True
                elif isinstance(input_data, some_module.CustomDataType):
                    input_arrays = Function.get_input_arrays(self)
                    # convert input_data to input_arrays and then call the super
                    Function.set_input_arrays(self, input_arrays)
                    return True
                return False
        """
        if not isinstance(input_arrays, _INPUT_ARRAYS_TYPES):
            return False
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        missing_keys = []
        if _PANDAS_DATAFRAME is not None and \
                type(input_arrays) is _PANDAS_DATAFRAME:
            cols = input_arrays.columns
            for key in self.__input_price_series_names():
                if key not in cols:
                    missing_keys.append(key)
        elif _POLARS_DATAFRAME is not None and \
                type(input_arrays) is _POLARS_DATAFRAME:
            cols = input_arrays.columns
            for key in self.__input_price_series_names():
                if key not in cols:
                    missing_keys.append(key)
        else:
            for key in self.__input_price_series_names():
                if key not in input_arrays:
                    missing_keys.append(key)
        if not missing_keys:
            local.input_arrays = input_arrays
            local.outputs_valid = False
            return True
        raise Exception('input_arrays parameter missing required data '
                        'key%s: %s' % ('s' if len(missing_keys) > 1 else '',
                                       ', '.join(missing_keys)))

    input_arrays = property(get_input_arrays, set_input_arrays)

    def get_parameters(self):
        """
        Returns the function's optional parameters and their default values.
        """
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        ret = OrderedDict()
        for opt_input, opt_info in local.opt_inputs.items():
            value = opt_info['value']
            ret[opt_input] = opt_info['default_value'] if value is None else value
        return ret

    def set_parameters(self, parameters=None, **kwargs):
        """
        Sets the function parameter values.
        """
        local = self.__local
        parameters = dict(parameters or {}, **kwargs)
        updates = [(param, self.__opt_input_value(param, value))
                   for param, value in parameters.items()]
        for param, value in updates:
            if value is not None:
                local.opt_inputs[param]['value'] = value
        local.outputs_valid = False
        local.info['parameters'] = self.parameters

    parameters = property(get_parameters, set_parameters)

    def set_function_args(self, *args, **kwargs):
        """
        optional args:[input_arrays,] [parameter_args,] [input_price_series_kwargs,] [parameter_kwargs]
        """
        local = self.__local
        update_info = False

        for key in kwargs:
            if key in local.opt_inputs:
                value = self.__opt_input_value(key, kwargs[key])
                if value is not None:
                    local.opt_inputs[key]['value'] = value
                    update_info = True
            elif key in local.input_names:
                local.input_names[key]['price_series'] = kwargs[key]
                local.info['input_names'][key] = kwargs[key]

        if args:
            skip_first = 0
            if self.set_input_arrays(args[0]):
                skip_first = 1
            if len(args) > skip_first:
                for i, param_name in enumerate(local.opt_inputs):
                    i += skip_first
                    if i < len(args):
                        value = self.__opt_input_value(param_name, args[i])
                        if value is not None:
                            local.opt_inputs[param_name]['value'] = value
                            update_info = True

        if args or kwargs:
            if update_info:
                local.info['parameters'] = self.parameters
            local.outputs_valid = False

    @property
    def lookback(self):
        """
        Returns the lookback window size for the function with the parameter
        values that are currently set.
        """
        local = self.__local
        cdef lib.TA_ParamHolder *holder
        holder = __ta_paramHolderAlloc(self.__name)
        for i, opt_input in enumerate(local.opt_inputs):
            value = self.__get_opt_input_value(opt_input)
            type_ = local.opt_inputs[opt_input]['type']
            if type_ == lib.TA_OptInput_RealRange or type_ == lib.TA_OptInput_RealList:
                __ta_setOptInputParamReal(holder, i, value)
            elif type_ == lib.TA_OptInput_IntegerRange or type_ == lib.TA_OptInput_IntegerList:
                __ta_setOptInputParamInteger(holder, i, value)

        try:
            lookback = __ta_getLookback(holder)
        finally:
            __ta_paramHolderFree(holder)
        return lookback

    @property
    def output_names(self):
        """
        Returns a list of the output names returned by this function.
        """
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        return list(local.outputs)

    @property
    def outputs(self):
        """
        Returns the TA function values for the currently set input_arrays and
        parameters. Returned values are a ndarray if there is only one output
        or a list of ndarrays for more than one output.
        """
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        if not local.outputs_valid:
            self.__call_function()
        ret = list(local.outputs.values())
        if _PANDAS_DATAFRAME is not None and \
                isinstance(local.input_arrays, _PANDAS_DATAFRAME):
            index = local.input_arrays.index
            if len(ret) == 1:
                return _PANDAS_SERIES(ret[0], index=index)
            else:
                return _PANDAS_DATAFRAME(numpy.column_stack(ret),
                                         index=index,
                                         columns=self.output_names)
        elif _POLARS_DATAFRAME is not None and \
                isinstance(local.input_arrays, _POLARS_DATAFRAME):
            if len(ret) == 1:
                return _POLARS_SERIES(ret[0])
            else:
                return _POLARS_DATAFRAME(numpy.column_stack(ret),
                                         schema=self.output_names)
        else:
            return ret[0] if len(ret) == 1 else ret

    def run(self, input_arrays=None):
        """
        run([input_arrays=None])

        This is a shortcut to the outputs property that also allows setting
        the input_arrays dict.
        """
        if input_arrays is not None:
            self.set_input_arrays(input_arrays)
        self.__call_function()
        return self.outputs

    def __call__(self, *args, **kwargs):
        """
        func_instance([input_arrays,] [parameter_args,] [input_price_series_kwargs,] [parameter_kwargs])

        This is a shortcut to the outputs property that also allows setting
        the input_arrays dict and function parameters.
        """
        local = self.__local
        # do not cache ta-func parameters passed to __call__
        opt_input_values = [(param_name, local.opt_inputs[param_name]['value'])
                            for param_name in local.opt_inputs.keys()]
        price_series_name_values = [(n, local.input_names[n]['price_series'])
                                    for n in local.input_names]

        # allow calling with same signature as talib.func module functions
        args = list(args)
        input_arrays = {}
        if args and isinstance(args[0], _INPUT_ARRAYS_TYPES) and (
                not kwargs or all(k not in local.input_names for k in kwargs)):
            if not self.set_input_arrays(args[0]):
                input_price_series_names = self.__input_price_series_names()
                existing = local.input_arrays
                if _PANDAS_DATAFRAME is not None and \
                        isinstance(existing, _PANDAS_DATAFRAME):
                    no_existing = len(existing) == 0
                elif _POLARS_DATAFRAME is not None and \
                        isinstance(existing, _POLARS_DATAFRAME):
                    no_existing = existing.is_empty()
                else:
                    no_existing = not bool(existing)
                if no_existing:
                    msg = 'Not enough price arguments: expected %d (%s)' % (
                        len(input_price_series_names),
                        ', '.join(input_price_series_names))
                    raise TypeError(msg)
            elif len(args) > 1:
                args = list(args[1:])
            else:
                args = []
        else:
            input_price_series_names = self.__input_price_series_names()
            if args:
                for i, arg in enumerate(args):
                    if not isinstance(arg, _ARRAY_TYPES):
                        break

                    try:
                        input_arrays[input_price_series_names[i]] = arg
                    except IndexError:
                        msg = 'Too many price arguments: expected %d (%s)' % (
                            len(input_price_series_names),
                            ', '.join(input_price_series_names))
                        raise TypeError(msg)

            existing = local.input_arrays
            if _PANDAS_DATAFRAME is not None and \
                    isinstance(existing, _PANDAS_DATAFRAME):
                no_existing_input_arrays = len(existing) == 0
            elif _POLARS_DATAFRAME is not None and \
                    isinstance(existing, _POLARS_DATAFRAME):
                no_existing_input_arrays = existing.is_empty()
            else:
                no_existing_input_arrays = not bool(existing)

            if len(input_arrays) == len(input_price_series_names):
                self.set_input_arrays(input_arrays)
                args = args[len(input_arrays):]
            elif len(input_arrays) or (no_existing_input_arrays and (
                    not args or not isinstance(args[0], _INPUT_ARRAYS_TYPES))):
                msg = 'Not enough price arguments: expected %d (%s)' % (
                    len(input_price_series_names),
                    ', '.join(input_price_series_names))
                raise TypeError(msg)

        try:
            self.set_function_args(*args, **kwargs)
            self.__call_function()
        finally:
            # restore opt_input values to as they were before this call
            for param_name, value in opt_input_values:
                local.opt_inputs[param_name]['value'] = value
            local.info['parameters'] = self.parameters

            # restore input names values to as they were before this call
            for input_name, value in price_series_name_values:
                local.input_names[input_name]['price_series'] = value
                local.info['input_names'][input_name] = value

        return self.outputs

    # figure out which price series names we're using for inputs
    def __input_price_series_names(self):
        local = self.__local
        input_price_series_names = []
        for input_name in local.input_names:
            price_series = local.input_names[input_name]['price_series']
            if isinstance(price_series, list): # TALIB-supplied input names
                for name in price_series:
                    input_price_series_names.append(name)
            else: # name came from _INPUT_PRICE_SERIES_DEFAULTS
                input_price_series_names.append(price_series)
        return input_price_series_names

    def __call_function(self):
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        input_price_series_names = self.__input_price_series_names()
        input_arrays = local.input_arrays

        # populate the ordered args we'll call the function with
        args = []
        ia_type = type(input_arrays)
        if _PANDAS_DATAFRAME is not None and ia_type is _PANDAS_DATAFRAME:
            cols = input_arrays.columns
            mgr = getattr(input_arrays, '_mgr', None)
            if mgr is not None:
                for price_series in input_price_series_names:
                    loc = cols.get_loc(price_series)
                    if type(loc) is int:
                        col_vals = mgr.iget_values(loc)
                        if type(col_vals) is np.ndarray:
                            dtype = col_vals.dtype
                            if dtype is _FLOAT64_DTYPE:
                                args.append(col_vals)
                            elif dtype.kind != 'O':
                                args.append(col_vals.astype(
                                    _FLOAT64_DTYPE, copy=False))
                            else:
                                args.append(_pandas_values(
                                    input_arrays[price_series]))
                        else:
                            args.append(col_vals.to_numpy(
                                dtype=_FLOAT64_DTYPE, na_value=_NAN,
                                copy=False))
                    else:
                        args.append(_pandas_values(
                            input_arrays[price_series]))
            else:
                for price_series in input_price_series_names:
                    args.append(_pandas_values(input_arrays[price_series]))
        elif ia_type is dict:
            for price_series in input_price_series_names:
                series = input_arrays[price_series]
                st = type(series)
                if st is np.ndarray:
                    pass
                elif _PANDAS_SERIES is not None and st is _PANDAS_SERIES:
                    series = _pandas_values(series)
                elif _POLARS_SERIES is not None and st is _POLARS_SERIES:
                    arr = series.to_numpy()
                    series = arr if arr.dtype is _FLOAT64_DTYPE else \
                        arr.astype(_FLOAT64_DTYPE, copy=False)
                elif _PANDAS_SERIES is not None and \
                        isinstance(series, _PANDAS_SERIES):
                    series = _pandas_values(series)
                elif _POLARS_SERIES is not None and \
                        isinstance(series, _POLARS_SERIES):
                    series = series.to_numpy().astype(float, copy=False)
                args.append(series)
        elif _POLARS_DATAFRAME is not None and ia_type is _POLARS_DATAFRAME:
            for price_series in input_price_series_names:
                arr = input_arrays.get_column(price_series).to_numpy()
                args.append(arr if arr.dtype is _FLOAT64_DTYPE else
                            arr.astype(_FLOAT64_DTYPE, copy=False))
        else:
            for price_series in input_price_series_names:
                series = input_arrays[price_series]
                if _PANDAS_SERIES is not None and \
                        isinstance(series, _PANDAS_SERIES):
                    series = _pandas_values(series)
                elif _POLARS_SERIES is not None and \
                        isinstance(series, _POLARS_SERIES):
                    series = series.to_numpy().astype(float, copy=False)
                args.append(series)

        opt_inputs = local.opt_inputs
        if opt_inputs:
            for opt_info in opt_inputs.values():
                value = opt_info['value']
                if value is None:
                    value = opt_info['default_value']
                args.append(value)

        # Use the func module to actually call the function.
        results = self.func_object(*args)
        outputs = local.outputs
        if type(results) is np.ndarray:
            for output in outputs:
                outputs[output] = results
                break
        else:
            for i, output in enumerate(outputs):
                outputs[output] = results[i]
        local.outputs_valid = True

    def __opt_input_value(self, input_name, value):
        """
        Returns value (None included) as given if it is of its parameter's
        type, converted if it is another number of that kind; otherwise raises
        TypeError.
        """
        local = self.__localdata
        if not hasattr(local, 'info'):
            local = self.__local
        type_ = local.opt_inputs[input_name]['type']
        if type_ in _INT_OPT_TYPES:
            type_, kind, convert = int, numbers.Integral, operator.index
        elif type_ in _REAL_OPT_TYPES:
            type_, kind, convert = float, numbers.Real, float

        if value is None or isinstance(value, type_):
            return value
        if isinstance(value, kind):
            return convert(value)
        raise TypeError(
            'Invalid parameter value for %s (expected %s, got %s)' % (
                input_name, type_.__name__, type(value).__name__))

    def __get_opt_input_value(self, input_name):
        """
        Returns the user-set value if there is one, otherwise the default.
        """
        local = self.__local
        value = local.opt_inputs[input_name]['value']
        if value is None:
            value = local.opt_inputs[input_name]['default_value']
        return value

    def __repr__(self):
        return '%s' % self.info

    def __unicode__(self):
        return unicode(self.__str__())

    def __str__(self):
        return _get_defaults_and_docs(self.info)[1] # docstring includes defaults


######################  INTERNAL python-level functions  #######################
# These map 1-1 with native C TALIB abstract interface calls. Their names
# are the same except for having the leading 4 characters lowercased (and
# the Alloc/Free function pairs which have been combined into single get
# functions)
#
# These are TA function information-discovery calls. The Function class
# encapsulates these functions into an easy-to-use, pythonic interface. It's
# therefore recommended over using these functions directly.

def _ta_getGroupTable():
    """
    Returns the list of available TALIB function group names. *slow*
    """
    cdef lib.TA_StringTable *table
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GroupTableAlloc(&table)
        _ta_check_success('TA_GroupTableAlloc', retCode)
        try:
            groups = []
            for i in xrange(table.size):
                groups.append(deref(&table.string[i]))
        finally:
            with nogil:
                retCode = lib.TA_GroupTableFree(table)
            _ta_check_success('TA_GroupTableFree', retCode)
    return groups

def _ta_getFuncTable(char *group):
    """
    Returns a list of the functions for the specified group name. *slow*
    """
    cdef lib.TA_StringTable *table
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_FuncTableAlloc(group, &table)
        _ta_check_success('TA_FuncTableAlloc', retCode)
        try:
            functions = []
            for i in xrange(table.size):
                functions.append(deref(&table.string[i]))
        finally:
            with nogil:
                retCode = lib.TA_FuncTableFree(table)
            _ta_check_success('TA_FuncTableFree', retCode)
    return functions

def __get_flags(int flag, dict flags_lookup_dict):
    """
    TA-LIB provides hints for multiple flags as a bitwise-ORed int.
    This function returns the flags from flag found in the provided
    flags_lookup_dict.
    """
    # A bit with no description means the installed ta-lib is newer than this
    # build knows about; skip it rather than raising.
    if flag < 1:
        return None
    return [description
            for bit, description in sorted(flags_lookup_dict.items())
            if bit & flag]

TA_FUNC_FLAGS = {
    1: 'A period of 1 performs no smoothing',
    2: 'An output is display-shifted',
    4: 'Uses a transcendental math function',
    8: 'Input must be positive',
    16777216: 'Output scale same as input',
    33554432: 'Function has a streaming API',
    67108864: 'Output is over volume',
    134217728: 'Function has an unstable period',
    268435456: 'Output is a candlestick',
    536870912: 'Output is path-dependent',
    1073741824: 'Output can be NaN or infinite',
}

# when no TA_IN_PRICE_* bit is set, the function (should) work on any reasonable input ndarray
TA_INPUT_FLAGS = {
    1: 'open',
    2: 'high',
    4: 'low',
    8: 'close',
    16: 'volume',
    32: 'openInterest',
    64: 'timeStamp'
}

# The TA_IN_PRICE_* bits. Any other bit of an input's flags word, such as the
# sign flags TA_IN_POSITIVE/NEGATIVE/ZERO, names no price series.
_TA_IN_PRICE_MASK = 0x7F

def _input_price_series(int flags):
    """
    The price series an input's flags word names, or None when it names none
    (a real or integer input, which then takes its default series).
    """
    return __get_flags(flags & _TA_IN_PRICE_MASK, TA_INPUT_FLAGS)

TA_OUTPUT_FLAGS = {
    1: 'Line',
    2: 'Dotted Line',
    4: 'Dashed Line',
    8: 'Dot',
    16: 'Histogram',
    32: 'Pattern (Bool)',
    64: 'Bull/Bear Pattern (Bearish < 0, Neutral = 0, Bullish > 0)',
    128: 'Confirmation Pattern (+/-200 = this bar confirms an earlier pattern)',
    256: 'Output can be positive',
    512: 'Output can be negative',
    1024: 'Output can be zero',
    2048: 'Values represent an upper limit',
    4096: 'Values represent a lower limit',
    8192: 'Output is optional (nullable)',
    16384: 'Output is display-shifted',
    32768: 'Weak Pattern (+/-80 = a weaker form of the pattern)',
    65536: 'Value is a bar index into the input arrays',
    131072: 'Segmented line (never connect across a change of the integer output)',
    262144: 'Color Pattern (Black candle < 0, None = 0, White candle > 0)',
}

def _ta_getFuncInfo(char *function_name):
    """
    Returns the info dict for the function. It has the following keys: name,
    group, help, flags, num_inputs, num_opt_inputs and num_outputs.
    """
    cdef const lib.TA_FuncInfo *info
    cdef const lib.TA_FuncHandle *handle = __ta_getFuncHandle(function_name)
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetFuncInfo(handle, &info)
    _ta_check_success('TA_GetFuncInfo', retCode)

    return {
        'name': bytes2str(info.name),
        'group': bytes2str(info.group),
        'display_name': bytes2str(info.hint),
        'function_flags': __get_flags(info.flags, TA_FUNC_FLAGS),
        'num_inputs': int(info.nbInput),
        'num_opt_inputs': int(info.nbOptInput),
        'num_outputs': int(info.nbOutput)
    }

def _ta_getInputParameterInfo(char *function_name, int idx):
    """
    Returns the function's input info dict for the given index. It has two
    keys: name and flags.
    """
    cdef const lib.TA_InputParameterInfo *info
    cdef const lib.TA_FuncHandle *handle = __ta_getFuncHandle(function_name)
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetInputParameterInfo(handle, idx, &info)
    _ta_check_success('TA_GetInputParameterInfo', retCode)

    name = bytes2str(info.paramName)
    name = name[len('in'):].lower()
    if 'real' in name:
        name = name.replace('real', 'price')
    elif 'price' in name:
        name = 'prices'

    return {
        'name': name,
        'price_series': _input_price_series(info.flags)
    }

def _ta_getOptInputParameterInfo(char *function_name, int idx):
    """
    Returns the function's opt_input info dict for the given index. It has the
    following keys: name, display_name, type, help, default_value and value.
    """
    cdef const lib.TA_OptInputParameterInfo *info
    cdef const lib.TA_FuncHandle *handle = __ta_getFuncHandle(function_name)
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetOptInputParameterInfo(handle, idx, &info)
    _ta_check_success('TA_GetOptInputParameterInfo', retCode)

    name = bytes2str(info.paramName)
    name = name[len('optIn'):].lower()
    default_value = int(info.defaultValue) if info.type > 1 else info.defaultValue

    return {
        'name': name,
        'display_name': bytes2str(info.displayName),
        'type': info.type,
        'help': bytes2str(info.hint),
        'default_value': default_value,
        'value': None
    }

def _ta_getOutputParameterInfo(char *function_name, int idx):
    """
    Returns the function's output info dict for the given index. It has two
    keys: name and flags.
    """
    cdef const lib.TA_OutputParameterInfo *info
    cdef const lib.TA_FuncHandle *handle = __ta_getFuncHandle(function_name)
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetOutputParameterInfo(handle, idx, &info)
    _ta_check_success('TA_GetOutputParameterInfo', retCode)

    name = bytes2str(info.paramName)
    name = name[len('out'):].lower()
    # chop off leading 'real' if a descriptive name follows
    if 'real' in name and name not in ['real', 'real0', 'real1']:
        name = name[len('real'):]

    return {
        'name': name,
        'flags': __get_flags(info.flags, TA_OUTPUT_FLAGS)
    }

def _get_defaults_and_docs(func_info):
    """
    Returns a tuple with two outputs: defaults, a dict of parameter defaults,
    and documentation, a formatted docstring for the function.
    .. Note: func_info should come from Function.info, *not* _ta_getFuncInfo.
    """
    defaults = {}
    func_line = [func_info['name'], '(']
    func_args = ['[input_arrays]']
    docs = []
    docs.append('%(display_name)s (%(group)s)\n' % func_info)

    input_names = func_info['input_names']
    docs.append('Inputs:')
    for input_name in input_names:
        value = input_names[input_name]
        if not isinstance(value, list):
            value = '(any ndarray)'
        docs.append('    %s: %s' % (input_name, value))

    params = func_info['parameters']
    if params:
        docs.append('Parameters:')
    for param in params:
        docs.append('    %s: %s' % (param, params[param]))
        func_args.append('[%s=%s]' % (param, params[param]))
        defaults[param] = params[param]
        if param.endswith('matype'):
            docs[-1] = ' '.join([docs[-1], '(%s)' % MA_Type[params[param]]])

    outputs = func_info['output_names']
    candlestick = 'Output is a candlestick' in (func_info['function_flags'] or [])
    docs.append('Outputs:')
    for output in outputs:
        if output == 'integer' and candlestick:
            output = 'integer (values are -100, 0 or 100)'
        docs.append('    %s' % output)

    func_line.append(', '.join(func_args))
    func_line.append(')\n')
    docs.insert(0, ''.join(func_line))
    documentation = '\n'.join(docs)
    return defaults, documentation


###############    PRIVATE C-level-only functions    ###########################
# These map 1-1 with native C TALIB abstract interface calls. Their names are the
# same except for having the leading 4 characters lowercased.

# These functions are for:
# - Getting TALIB handle and paramholder pointers
# - Setting TALIB paramholder optInput values and calling the lookback function

cdef const lib.TA_FuncHandle*  __ta_getFuncHandle(char *function_name):
    """
    Returns a pointer to a function handle for the given function name
    """
    cdef const lib.TA_FuncHandle *handle
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetFuncHandle(function_name, &handle)
    _ta_check_success('TA_GetFuncHandle', retCode)
    return handle

cdef lib.TA_ParamHolder* __ta_paramHolderAlloc(char *function_name):
    """
    Returns a pointer to a parameter holder for the given function name
    """
    cdef lib.TA_ParamHolder *holder
    cdef const lib.TA_FuncHandle *handle = __ta_getFuncHandle(function_name)
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_ParamHolderAlloc(handle, &holder)
    _ta_check_success('TA_ParamHolderAlloc', retCode)
    return holder

cdef int __ta_paramHolderFree(lib.TA_ParamHolder *params):
    """
    Frees the memory allocated by __ta_paramHolderAlloc (call when done with the parameter holder)
    WARNING: Not properly calling this function will cause memory leaks!
    """
    cdef TA_RetCode retCode
    with nogil:
        retCode = lib.TA_ParamHolderFree(params)
    _ta_check_success('TA_ParamHolderFree', retCode)

cdef int __ta_setOptInputParamInteger(lib.TA_ParamHolder *holder, int idx, int value):
    cdef TA_RetCode retCode
    with nogil:
        retCode = lib.TA_SetOptInputParamInteger(holder, idx, value)
    _ta_check_success('TA_SetOptInputParamInteger', retCode)

cdef int __ta_setOptInputParamReal(lib.TA_ParamHolder *holder, int idx, double value):
    cdef TA_RetCode retCode
    with nogil:
        retCode = lib.TA_SetOptInputParamReal(holder, idx, value)
    _ta_check_success('TA_SetOptInputParamReal', retCode)

cdef int __ta_getLookback(lib.TA_ParamHolder *holder):
    cdef int lookback
    cdef TA_RetCode retCode
    with _TA_ReadLease():
        with nogil:
            retCode = lib.TA_GetLookback(holder, &lookback)
    _ta_check_success('TA_GetLookback', retCode)
    return lookback
