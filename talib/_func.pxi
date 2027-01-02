cimport numpy as np
from numpy import nan
from cython import boundscheck, wraparound

# _ta_check_success: defined in _common.pxi

cdef double NaN = nan

cdef extern from "numpy/arrayobject.h":
    int PyArray_TYPE(np.ndarray)
    np.ndarray PyArray_EMPTY(int, np.npy_intp*, int, int)
    int PyArray_FLAGS(np.ndarray)
    np.ndarray PyArray_GETCONTIGUOUS(np.ndarray)

np.import_array() # Initialize the NumPy C API

cimport _ta_lib as lib
from _ta_lib cimport TA_RetCode

cdef np.ndarray check_array(np.ndarray real):
    if PyArray_TYPE(real) != np.NPY_DOUBLE:
        raise Exception("input array type is not double")
    if real.ndim != 1:
        raise Exception("input array has wrong dimensions")
    if not (PyArray_FLAGS(real) & np.NPY_ARRAY_C_CONTIGUOUS):
        real = PyArray_GETCONTIGUOUS(real)
    return real

cdef np.npy_intp check_length2(np.ndarray a1, np.ndarray a2) except -1:
    cdef:
        np.npy_intp length
    length = a1.shape[0]
    if length != a2.shape[0]:
        raise Exception("input array lengths are different")
    return length

cdef np.npy_intp check_length3(np.ndarray a1, np.ndarray a2, np.ndarray a3) except -1:
    cdef:
        np.npy_intp length
    length = a1.shape[0]
    if length != a2.shape[0]:
        raise Exception("input array lengths are different")
    if length != a3.shape[0]:
        raise Exception("input array lengths are different")
    return length

cdef np.npy_intp check_length4(np.ndarray a1, np.ndarray a2, np.ndarray a3, np.ndarray a4) except -1:
    cdef:
        np.npy_intp length
    length = a1.shape[0]
    if length != a2.shape[0]:
        raise Exception("input array lengths are different")
    if length != a3.shape[0]:
        raise Exception("input array lengths are different")
    if length != a4.shape[0]:
        raise Exception("input array lengths are different")
    return length

cdef np.npy_int check_begidx1(np.npy_intp length, double* a1) noexcept nogil:
    cdef:
        double val
    for i from 0 <= i < length:
        val = a1[i]
        if val != val:
            continue
        return i
    else:
        return length - 1

cdef np.npy_int check_begidx2(np.npy_intp length, double* a1, double* a2) noexcept nogil:
    cdef:
        double val
    for i from 0 <= i < length:
        val = a1[i]
        if val != val:
            continue
        val = a2[i]
        if val != val:
            continue
        return i
    else:
        return length - 1

cdef np.npy_int check_begidx3(np.npy_intp length, double* a1, double* a2, double* a3) noexcept nogil:
    cdef:
        double val
    for i from 0 <= i < length:
        val = a1[i]
        if val != val:
            continue
        val = a2[i]
        if val != val:
            continue
        val = a3[i]
        if val != val:
            continue
        return i
    else:
        return length - 1

cdef np.npy_int check_begidx4(np.npy_intp length, double* a1, double* a2, double* a3, double* a4) noexcept nogil:
    cdef:
        double val
    for i from 0 <= i < length:
        val = a1[i]
        if val != val:
            continue
        val = a2[i]
        if val != val:
            continue
        val = a3[i]
        if val != val:
            continue
        val = a4[i]
        if val != val:
            continue
        return i
    else:
        return length - 1

from libc.string cimport memset

cdef np.ndarray make_double_array(np.npy_intp length, int lookback):
    cdef:
        np.ndarray outreal
        double* outreal_data
        np.npy_intp n_fill
    outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
    if lookback > 0:
        outreal_data = <double*>outreal.data
        n_fill = lookback if lookback < length else length
        with nogil:
            for i from 0 <= i < n_fill:
                outreal_data[i] = NaN
    return outreal

cdef np.ndarray make_int_array(np.npy_intp length, int lookback):
    cdef:
        np.ndarray outinteger
        int* outinteger_data
        np.npy_intp n_fill
    outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
    if lookback > 0:
        outinteger_data = <int*>outinteger.data
        n_fill = lookback if lookback < length else length
        with nogil:
            memset(outinteger_data, 0, <size_t>n_fill * sizeof(int))
    return outinteger


@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AC( np.ndarray high not None , np.ndarray low not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int signalperiod=-2**31 ):
    """ AC(high, low[, fastperiod=?, slowperiod=?, signalperiod=?])

    Accelerator/Decelerator Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        fastperiod: 5
        slowperiod: 34
        signalperiod: 5
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AC_Lookback(fastperiod, slowperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AC( 0 , endidx , <double *>(high.data) , <double *>(low.data) , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_AC_Lookback(fastperiod, slowperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AC( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ACCBANDS( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ ACCBANDS(high, low, close[, timeperiod=?])

    Acceleration Bands (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 20
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ACCBANDS_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_ACCBANDS( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ACCBANDS_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_ACCBANDS( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ACCBANDS", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ACOS( np.ndarray real not None ):
    """ ACOS(real)

    Vector Trigonometric ACos (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ACOS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ACOS( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ACOS_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ACOS( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ACOS", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AD( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None ):
    """ AD(high, low, close, volume)

    Chaikin A/D Line (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AD( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_AD_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AD( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AD", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ADD( np.ndarray real0 not None , np.ndarray real1 not None ):
    """ ADD(real0, real1)

    Vector Arithmetic Add (Math Operators)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ADD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADD( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_ADD_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADD( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ADD", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ADOSC( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None , int fastperiod=-2**31 , int slowperiod=-2**31 ):
    """ ADOSC(high, low, close, volume[, fastperiod=?, slowperiod=?])

    Chaikin A/D Oscillator (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Parameters:
        fastperiod: 3
        slowperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ADOSC_Lookback(fastperiod, slowperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADOSC( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_ADOSC_Lookback(fastperiod, slowperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADOSC( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ADOSC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ADR( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ ADR(high, low[, timeperiod=?])

    Average Day Range (Volatility Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ADR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_ADR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ADR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ADX( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ ADX(high, low, close[, timeperiod=?])

    Average Directional Movement Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ADX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADX( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ADX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADX( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ADX", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ADXR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ ADXR(high, low, close[, timeperiod=?])

    Average Directional Movement Index Rating (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ADXR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADXR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ADXR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ADXR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ADXR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ALLIGATOR( np.ndarray high not None , np.ndarray low not None , int jawperiod=-2**31 , int jawshift=-2**31 , int teethperiod=-2**31 , int teethshift=-2**31 , int lipsperiod=-2**31 , int lipsshift=-2**31 ):
    """ ALLIGATOR(high, low[, jawperiod=?, jawshift=?, teethperiod=?, teethshift=?, lipsperiod=?, lipsshift=?])

    Williams Alligator (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        jawperiod: 13
        jawshift: 8
        teethperiod: 8
        teethshift: 5
        lipsperiod: 5
        lipsshift: 3
    Outputs:
        jaw
        teeth
        lips
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outjaw
        np.ndarray outteeth
        np.ndarray outlips
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outjaw = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outteeth = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlips = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ALLIGATOR_Lookback(jawperiod, jawshift, teethperiod, teethshift, lipsperiod, lipsshift)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outjaw.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outteeth.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlips.data)[i] = NaN
                retCode = lib.TA_ALLIGATOR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , jawperiod , jawshift , teethperiod , teethshift , lipsperiod , lipsshift , &outbegidx , &outnbelement , <double *>(outjaw.data)+(lookback if lookback > 0 else 0) , <double *>(outteeth.data)+(lookback if lookback > 0 else 0) , <double *>(outlips.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_ALLIGATOR_Lookback(jawperiod, jawshift, teethperiod, teethshift, lipsperiod, lipsshift)
            endidx = <int>length - begidx - 1
            outjaw = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outteeth = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlips = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outjaw.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outteeth.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlips.data)[i] = NaN
                retCode = lib.TA_ALLIGATOR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , jawperiod , jawshift , teethperiod , teethshift , lipsperiod , lipsshift , &outbegidx , &outnbelement , <double *>(outjaw.data)+(lookback if lookback > 0 else 0) , <double *>(outteeth.data)+(lookback if lookback > 0 else 0) , <double *>(outlips.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ALLIGATOR", retCode)
    return outjaw , outteeth , outlips 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ALMA( np.ndarray real not None , int timeperiod=-2**31 , double sigma=6.0 , double offset=0.85 ):
    """ ALMA(real[, timeperiod=?, sigma=?, offset=?])

    Arnaud Legoux Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 9
        sigma: 6.0
        offset: 0.85
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ALMA_Lookback(timeperiod, sigma, offset)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ALMA( 0 , endidx , <double *>(real.data) , timeperiod , sigma , offset , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ALMA_Lookback(timeperiod, sigma, offset)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ALMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , sigma , offset , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ALMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AO( np.ndarray high not None , np.ndarray low not None , int fastperiod=-2**31 , int slowperiod=-2**31 ):
    """ AO(high, low[, fastperiod=?, slowperiod=?])

    Awesome Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        fastperiod: 5
        slowperiod: 34
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AO_Lookback(fastperiod, slowperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AO( 0 , endidx , <double *>(high.data) , <double *>(low.data) , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_AO_Lookback(fastperiod, slowperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AO( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def APO( np.ndarray real not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int matype=1 ):
    """ APO(real[, fastperiod=?, slowperiod=?, matype=?])

    Absolute Price Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastperiod: 12
        slowperiod: 26
        matype: 1 (Exponential Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_APO_Lookback(fastperiod, slowperiod, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_APO( 0 , endidx , <double *>(real.data) , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_APO_Lookback(fastperiod, slowperiod, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_APO( 0 , endidx , <double *>(real.data)+begidx , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_APO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AROON( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ AROON(high, low[, timeperiod=?])

    Aroon (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        aroondown
        aroonup
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outaroondown
        np.ndarray outaroonup
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outaroondown = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outaroonup = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AROON_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outaroondown.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outaroonup.data)[i] = NaN
                retCode = lib.TA_AROON( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outaroondown.data)+(lookback if lookback > 0 else 0) , <double *>(outaroonup.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_AROON_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outaroondown = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outaroonup = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outaroondown.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outaroonup.data)[i] = NaN
                retCode = lib.TA_AROON( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outaroondown.data)+(lookback if lookback > 0 else 0) , <double *>(outaroonup.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AROON", retCode)
    return outaroondown , outaroonup 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AROONOSC( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ AROONOSC(high, low[, timeperiod=?])

    Aroon Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AROONOSC_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AROONOSC( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_AROONOSC_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AROONOSC( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AROONOSC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ASI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double limitmove=-4e37 ):
    """ ASI(open, high, low, close[, limitmove=?])

    Wilder Accumulative Swing Index (Momentum Indicators)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        limitmove: 3.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ASI_Lookback(limitmove)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ASI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , limitmove , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ASI_Lookback(limitmove)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ASI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , limitmove , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ASI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ASIN( np.ndarray real not None ):
    """ ASIN(real)

    Vector Trigonometric ASin (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ASIN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ASIN( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ASIN_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ASIN( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ASIN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ATAN( np.ndarray real not None ):
    """ ATAN(real)

    Vector Trigonometric ATan (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ATAN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ATAN( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ATAN_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ATAN( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ATAN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ATR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ ATR(high, low, close[, timeperiod=?])

    Average True Range (Volatility Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ATR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ATR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ATR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ATR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ATR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AVGDEV( np.ndarray real not None , int timeperiod=-2**31 ):
    """ AVGDEV(real[, timeperiod=?])

    Average Deviation (Price Transform)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AVGDEV_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AVGDEV( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_AVGDEV_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AVGDEV( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AVGDEV", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def AVGPRICE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ AVGPRICE(open, high, low, close)

    Average Price (Price Transform)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_AVGPRICE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AVGPRICE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_AVGPRICE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_AVGPRICE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_AVGPRICE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def BBANDS( np.ndarray real not None , int timeperiod=-2**31 , double nbdevup=-4e37 , double nbdevdn=-4e37 , int matype=0 ):
    """ BBANDS(real[, timeperiod=?, nbdevup=?, nbdevdn=?, matype=?])

    Bollinger Bands (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        nbdevup: 2.0
        nbdevdn: 2.0
        matype: 0 (Simple Moving Average)
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_BBANDS_Lookback(timeperiod, nbdevup, nbdevdn, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_BBANDS( 0 , endidx , <double *>(real.data) , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_BBANDS_Lookback(timeperiod, nbdevup, nbdevdn, matype)
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_BBANDS( 0 , endidx , <double *>(real.data)+begidx , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_BBANDS", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def BBW( np.ndarray real not None , int timeperiod=-2**31 , double nbdevup=-4e37 , double nbdevdn=-4e37 , int matype=0 ):
    """ BBW(real[, timeperiod=?, nbdevup=?, nbdevdn=?, matype=?])

    Bollinger BandWidth (Volatility Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        nbdevup: 2.0
        nbdevdn: 2.0
        matype: 0 (Simple Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_BBW_Lookback(timeperiod, nbdevup, nbdevdn, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BBW( 0 , endidx , <double *>(real.data) , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_BBW_Lookback(timeperiod, nbdevup, nbdevdn, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BBW( 0 , endidx , <double *>(real.data)+begidx , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_BBW", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def BETA( np.ndarray real0 not None , np.ndarray real1 not None , int timeperiod=-2**31 ):
    """ BETA(real0, real1[, timeperiod=?])

    Beta (Statistic Functions)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Parameters:
        timeperiod: 5
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_BETA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BETA( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_BETA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BETA( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_BETA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def BOP( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ BOP(open, high, low, close)

    Balance Of Power (Momentum Indicators)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_BOP_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BOP( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_BOP_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_BOP( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_BOP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CCI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ CCI(high, low, close[, timeperiod=?])

    Commodity Channel Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CCI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CCI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CCI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CCI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CCI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL2CROWS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL2CROWS(open, high, low, close)

    Two Crows (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL2CROWS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL2CROWS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL2CROWS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL2CROWS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL2CROWS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3BLACKCROWS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3BLACKCROWS(open, high, low, close)

    Three Black Crows (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3BLACKCROWS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3BLACKCROWS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3BLACKCROWS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3BLACKCROWS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3BLACKCROWS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3INSIDE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3INSIDE(open, high, low, close)

    Three Inside Up/Down (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3INSIDE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3INSIDE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3INSIDE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3INSIDE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3INSIDE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3LINESTRIKE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3LINESTRIKE(open, high, low, close)

    Three-Line Strike (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3LINESTRIKE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3LINESTRIKE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3LINESTRIKE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3LINESTRIKE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3LINESTRIKE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3OUTSIDE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3OUTSIDE(open, high, low, close)

    Three Outside Up/Down (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3OUTSIDE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3OUTSIDE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3OUTSIDE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3OUTSIDE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3OUTSIDE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3STARSINSOUTH( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3STARSINSOUTH(open, high, low, close)

    Three Stars In The South (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3STARSINSOUTH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3STARSINSOUTH( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3STARSINSOUTH_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3STARSINSOUTH( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3STARSINSOUTH", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDL3WHITESOLDIERS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDL3WHITESOLDIERS(open, high, low, close)

    Three Advancing White Soldiers (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDL3WHITESOLDIERS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3WHITESOLDIERS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDL3WHITESOLDIERS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDL3WHITESOLDIERS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDL3WHITESOLDIERS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLABANDONEDBABY( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.3 ):
    """ CDLABANDONEDBABY(open, high, low, close[, penetration=?])

    Abandoned Baby (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.3
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLABANDONEDBABY_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLABANDONEDBABY( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLABANDONEDBABY_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLABANDONEDBABY( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLABANDONEDBABY", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLADVANCEBLOCK( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLADVANCEBLOCK(open, high, low, close)

    Advance Block (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLADVANCEBLOCK_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLADVANCEBLOCK( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLADVANCEBLOCK_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLADVANCEBLOCK( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLADVANCEBLOCK", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLBELTHOLD( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLBELTHOLD(open, high, low, close)

    Belt-hold (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLBELTHOLD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLBELTHOLD( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLBELTHOLD_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLBELTHOLD( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLBELTHOLD", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLBREAKAWAY( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLBREAKAWAY(open, high, low, close)

    Breakaway (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLBREAKAWAY_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLBREAKAWAY( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLBREAKAWAY_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLBREAKAWAY( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLBREAKAWAY", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLCLOSINGMARUBOZU( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLCLOSINGMARUBOZU(open, high, low, close)

    Closing Marubozu (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLCLOSINGMARUBOZU_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCLOSINGMARUBOZU( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLCLOSINGMARUBOZU_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCLOSINGMARUBOZU( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLCLOSINGMARUBOZU", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLCONCEALBABYSWALL( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLCONCEALBABYSWALL(open, high, low, close)

    Concealing Baby Swallow (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLCONCEALBABYSWALL_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCONCEALBABYSWALL( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLCONCEALBABYSWALL_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCONCEALBABYSWALL( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLCONCEALBABYSWALL", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLCOUNTERATTACK( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLCOUNTERATTACK(open, high, low, close)

    Counterattack (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLCOUNTERATTACK_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCOUNTERATTACK( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLCOUNTERATTACK_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLCOUNTERATTACK( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLCOUNTERATTACK", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLDARKCLOUDCOVER( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.5 ):
    """ CDLDARKCLOUDCOVER(open, high, low, close[, penetration=?])

    Dark Cloud Cover (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.5
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLDARKCLOUDCOVER_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDARKCLOUDCOVER( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLDARKCLOUDCOVER_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDARKCLOUDCOVER( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLDARKCLOUDCOVER", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLDOJI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLDOJI(open, high, low, close)

    Doji (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLDOJI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDOJI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLDOJI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDOJI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLDOJI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLDOJISTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLDOJISTAR(open, high, low, close)

    Doji Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLDOJISTAR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDOJISTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLDOJISTAR_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDOJISTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLDOJISTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLDRAGONFLYDOJI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLDRAGONFLYDOJI(open, high, low, close)

    Dragonfly Doji (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLDRAGONFLYDOJI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDRAGONFLYDOJI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLDRAGONFLYDOJI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLDRAGONFLYDOJI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLDRAGONFLYDOJI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLENGULFING( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLENGULFING(open, high, low, close)

    Engulfing Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLENGULFING_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLENGULFING( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLENGULFING_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLENGULFING( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLENGULFING", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLEVENINGDOJISTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.3 ):
    """ CDLEVENINGDOJISTAR(open, high, low, close[, penetration=?])

    Evening Doji Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.3
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLEVENINGDOJISTAR_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLEVENINGDOJISTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLEVENINGDOJISTAR_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLEVENINGDOJISTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLEVENINGDOJISTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLEVENINGSTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.3 ):
    """ CDLEVENINGSTAR(open, high, low, close[, penetration=?])

    Evening Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.3
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLEVENINGSTAR_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLEVENINGSTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLEVENINGSTAR_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLEVENINGSTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLEVENINGSTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLGAPSIDESIDEWHITE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLGAPSIDESIDEWHITE(open, high, low, close)

    Up/Down-gap side-by-side white lines (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLGAPSIDESIDEWHITE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLGAPSIDESIDEWHITE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLGAPSIDESIDEWHITE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLGAPSIDESIDEWHITE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLGAPSIDESIDEWHITE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLGRAVESTONEDOJI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLGRAVESTONEDOJI(open, high, low, close)

    Gravestone Doji (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLGRAVESTONEDOJI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLGRAVESTONEDOJI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLGRAVESTONEDOJI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLGRAVESTONEDOJI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLGRAVESTONEDOJI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHAMMER( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHAMMER(open, high, low, close)

    Hammer (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHAMMER_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHAMMER( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHAMMER_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHAMMER( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHAMMER", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHANGINGMAN( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHANGINGMAN(open, high, low, close)

    Hanging Man (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHANGINGMAN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHANGINGMAN( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHANGINGMAN_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHANGINGMAN( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHANGINGMAN", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHARAMI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHARAMI(open, high, low, close)

    Harami Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHARAMI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHARAMI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHARAMI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHARAMI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHARAMI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHARAMICROSS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHARAMICROSS(open, high, low, close)

    Harami Cross Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHARAMICROSS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHARAMICROSS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHARAMICROSS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHARAMICROSS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHARAMICROSS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHIGHWAVE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHIGHWAVE(open, high, low, close)

    High-Wave Candle (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHIGHWAVE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIGHWAVE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHIGHWAVE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIGHWAVE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHIGHWAVE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHIKKAKE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHIKKAKE(open, high, low, close)

    Hikkake Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHIKKAKE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIKKAKE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHIKKAKE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIKKAKE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHIKKAKE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHIKKAKEMOD( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHIKKAKEMOD(open, high, low, close)

    Modified Hikkake Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHIKKAKEMOD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIKKAKEMOD( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHIKKAKEMOD_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHIKKAKEMOD( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHIKKAKEMOD", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLHOMINGPIGEON( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLHOMINGPIGEON(open, high, low, close)

    Homing Pigeon (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLHOMINGPIGEON_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHOMINGPIGEON( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLHOMINGPIGEON_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLHOMINGPIGEON( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLHOMINGPIGEON", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLIDENTICAL3CROWS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLIDENTICAL3CROWS(open, high, low, close)

    Identical Three Crows (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLIDENTICAL3CROWS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLIDENTICAL3CROWS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLIDENTICAL3CROWS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLIDENTICAL3CROWS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLIDENTICAL3CROWS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLINNECK( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLINNECK(open, high, low, close)

    In-Neck Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLINNECK_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLINNECK( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLINNECK_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLINNECK( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLINNECK", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLINVERTEDHAMMER( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLINVERTEDHAMMER(open, high, low, close)

    Inverted Hammer (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLINVERTEDHAMMER_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLINVERTEDHAMMER( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLINVERTEDHAMMER_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLINVERTEDHAMMER( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLINVERTEDHAMMER", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLKICKING( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLKICKING(open, high, low, close)

    Kicking (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLKICKING_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLKICKING( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLKICKING_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLKICKING( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLKICKING", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLKICKINGBYLENGTH( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLKICKINGBYLENGTH(open, high, low, close)

    Kicking - bull/bear determined by the longer marubozu (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLKICKINGBYLENGTH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLKICKINGBYLENGTH( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLKICKINGBYLENGTH_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLKICKINGBYLENGTH( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLKICKINGBYLENGTH", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLLADDERBOTTOM( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLLADDERBOTTOM(open, high, low, close)

    Ladder Bottom (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLLADDERBOTTOM_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLADDERBOTTOM( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLLADDERBOTTOM_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLADDERBOTTOM( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLLADDERBOTTOM", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLLONGLEGGEDDOJI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLLONGLEGGEDDOJI(open, high, low, close)

    Long Legged Doji (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLLONGLEGGEDDOJI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLONGLEGGEDDOJI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLLONGLEGGEDDOJI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLONGLEGGEDDOJI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLLONGLEGGEDDOJI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLLONGLINE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLLONGLINE(open, high, low, close)

    Long Line Candle (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLLONGLINE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLONGLINE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLLONGLINE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLLONGLINE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLLONGLINE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLMARUBOZU( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLMARUBOZU(open, high, low, close)

    Marubozu (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLMARUBOZU_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMARUBOZU( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLMARUBOZU_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMARUBOZU( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLMARUBOZU", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLMATCHINGLOW( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLMATCHINGLOW(open, high, low, close)

    Matching Low (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLMATCHINGLOW_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMATCHINGLOW( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLMATCHINGLOW_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMATCHINGLOW( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLMATCHINGLOW", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLMATHOLD( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.5 ):
    """ CDLMATHOLD(open, high, low, close[, penetration=?])

    Mat Hold (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.5
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLMATHOLD_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMATHOLD( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLMATHOLD_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMATHOLD( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLMATHOLD", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLMORNINGDOJISTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.3 ):
    """ CDLMORNINGDOJISTAR(open, high, low, close[, penetration=?])

    Morning Doji Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.3
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLMORNINGDOJISTAR_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMORNINGDOJISTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLMORNINGDOJISTAR_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMORNINGDOJISTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLMORNINGDOJISTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLMORNINGSTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double penetration=0.3 ):
    """ CDLMORNINGSTAR(open, high, low, close[, penetration=?])

    Morning Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        penetration: 0.3
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLMORNINGSTAR_Lookback(penetration)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMORNINGSTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLMORNINGSTAR_Lookback(penetration)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLMORNINGSTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , penetration , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLMORNINGSTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLONNECK( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLONNECK(open, high, low, close)

    On-Neck Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLONNECK_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLONNECK( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLONNECK_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLONNECK( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLONNECK", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLPIERCING( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLPIERCING(open, high, low, close)

    Piercing Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLPIERCING_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLPIERCING( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLPIERCING_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLPIERCING( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLPIERCING", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLRICKSHAWMAN( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLRICKSHAWMAN(open, high, low, close)

    Rickshaw Man (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLRICKSHAWMAN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLRICKSHAWMAN( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLRICKSHAWMAN_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLRICKSHAWMAN( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLRICKSHAWMAN", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLRISEFALL3METHODS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLRISEFALL3METHODS(open, high, low, close)

    Rising/Falling Three Methods (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLRISEFALL3METHODS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLRISEFALL3METHODS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLRISEFALL3METHODS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLRISEFALL3METHODS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLRISEFALL3METHODS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSEPARATINGLINES( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSEPARATINGLINES(open, high, low, close)

    Separating Lines (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSEPARATINGLINES_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSEPARATINGLINES( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSEPARATINGLINES_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSEPARATINGLINES( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSEPARATINGLINES", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSHOOTINGSTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSHOOTINGSTAR(open, high, low, close)

    Shooting Star (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSHOOTINGSTAR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSHOOTINGSTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSHOOTINGSTAR_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSHOOTINGSTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSHOOTINGSTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSHORTLINE( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSHORTLINE(open, high, low, close)

    Short Line Candle (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSHORTLINE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSHORTLINE( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSHORTLINE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSHORTLINE( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSHORTLINE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSPINNINGTOP( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSPINNINGTOP(open, high, low, close)

    Spinning Top (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSPINNINGTOP_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSPINNINGTOP( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSPINNINGTOP_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSPINNINGTOP( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSPINNINGTOP", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSTALLEDPATTERN( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSTALLEDPATTERN(open, high, low, close)

    Stalled Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSTALLEDPATTERN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSTALLEDPATTERN( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSTALLEDPATTERN_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSTALLEDPATTERN( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSTALLEDPATTERN", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLSTICKSANDWICH( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLSTICKSANDWICH(open, high, low, close)

    Stick Sandwich (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLSTICKSANDWICH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSTICKSANDWICH( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLSTICKSANDWICH_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLSTICKSANDWICH( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLSTICKSANDWICH", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLTAKURI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLTAKURI(open, high, low, close)

    Takuri (Dragonfly Doji with very long lower shadow) (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLTAKURI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTAKURI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLTAKURI_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTAKURI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLTAKURI", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLTASUKIGAP( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLTASUKIGAP(open, high, low, close)

    Tasuki Gap (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLTASUKIGAP_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTASUKIGAP( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLTASUKIGAP_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTASUKIGAP( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLTASUKIGAP", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLTHRUSTING( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLTHRUSTING(open, high, low, close)

    Thrusting Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLTHRUSTING_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTHRUSTING( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLTHRUSTING_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTHRUSTING( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLTHRUSTING", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLTRISTAR( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLTRISTAR(open, high, low, close)

    Tristar Pattern (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLTRISTAR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTRISTAR( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLTRISTAR_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLTRISTAR( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLTRISTAR", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLUNIQUE3RIVER( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLUNIQUE3RIVER(open, high, low, close)

    Unique 3 River (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLUNIQUE3RIVER_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLUNIQUE3RIVER( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLUNIQUE3RIVER_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLUNIQUE3RIVER( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLUNIQUE3RIVER", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLUPSIDEGAP2CROWS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLUPSIDEGAP2CROWS(open, high, low, close)

    Upside Gap Two Crows (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLUPSIDEGAP2CROWS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLUPSIDEGAP2CROWS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLUPSIDEGAP2CROWS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLUPSIDEGAP2CROWS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLUPSIDEGAP2CROWS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CDLXSIDEGAP3METHODS( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CDLXSIDEGAP3METHODS(open, high, low, close)

    Upside/Downside Gap Three Methods (Pattern Recognition)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        integer (values are -100, 0 or 100)
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CDLXSIDEGAP3METHODS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLXSIDEGAP3METHODS( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CDLXSIDEGAP3METHODS_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_CDLXSIDEGAP3METHODS( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CDLXSIDEGAP3METHODS", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CE( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , double multiplier=3.0 ):
    """ CE(high, low, close[, timeperiod=?, multiplier=?])

    Chandelier Exit (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 22
        multiplier: 3.0
    Outputs:
        long
        short
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreallong
        np.ndarray outrealshort
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreallong = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealshort = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CE_Lookback(timeperiod, multiplier)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreallong.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealshort.data)[i] = NaN
                retCode = lib.TA_CE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , multiplier , &outbegidx , &outnbelement , <double *>(outreallong.data)+(lookback if lookback > 0 else 0) , <double *>(outrealshort.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CE_Lookback(timeperiod, multiplier)
            endidx = <int>length - begidx - 1
            outreallong = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealshort = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreallong.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealshort.data)[i] = NaN
                retCode = lib.TA_CE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , multiplier , &outbegidx , &outnbelement , <double *>(outreallong.data)+(lookback if lookback > 0 else 0) , <double *>(outrealshort.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CE", retCode)
    return outreallong , outrealshort 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CEIL( np.ndarray real not None ):
    """ CEIL(real)

    Vector Ceil (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CEIL_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CEIL( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CEIL_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CEIL( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CEIL", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CG( np.ndarray real not None , int timeperiod=-2**31 ):
    """ CG(real[, timeperiod=?])

    Center of Gravity Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CG_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CG( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CG_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CG( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CG", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CHOP( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ CHOP(high, low, close[, timeperiod=?])

    Choppiness Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CHOP_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CHOP( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CHOP_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CHOP( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CHOP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CHOPTR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ CHOPTR(high, low, close[, timeperiod=?])

    Choppiness Index (True Range Box) (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CHOPTR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CHOPTR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CHOPTR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CHOPTR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CHOPTR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CKSP( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , double multiplier=1.0 , int stopperiod=-2**31 ):
    """ CKSP(high, low, close[, timeperiod=?, multiplier=?, stopperiod=?])

    Chande Kroll Stop (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 10
        multiplier: 1.0
        stopperiod: 9
    Outputs:
        highstop
        lowstop
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outhighstop
        np.ndarray outlowstop
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outhighstop = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlowstop = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CKSP_Lookback(timeperiod, multiplier, stopperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outhighstop.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlowstop.data)[i] = NaN
                retCode = lib.TA_CKSP( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , multiplier , stopperiod , &outbegidx , &outnbelement , <double *>(outhighstop.data)+(lookback if lookback > 0 else 0) , <double *>(outlowstop.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CKSP_Lookback(timeperiod, multiplier, stopperiod)
            endidx = <int>length - begidx - 1
            outhighstop = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlowstop = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outhighstop.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlowstop.data)[i] = NaN
                retCode = lib.TA_CKSP( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , multiplier , stopperiod , &outbegidx , &outnbelement , <double *>(outhighstop.data)+(lookback if lookback > 0 else 0) , <double *>(outlowstop.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CKSP", retCode)
    return outhighstop , outlowstop 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CMF( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None , int timeperiod=-2**31 ):
    """ CMF(high, low, close, volume[, timeperiod=?])

    Chaikin Money Flow (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CMF_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMF( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_CMF_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMF( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CMF", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CMO( np.ndarray real not None , int timeperiod=-2**31 ):
    """ CMO(real[, timeperiod=?])

    Chande Momentum Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CMO_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMO( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CMO_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMO( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CMO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CMOU( np.ndarray real not None , int timeperiod=-2**31 ):
    """ CMOU(real[, timeperiod=?])

    Chande Momentum Oscillator (Unsmoothed) (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CMOU_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMOU( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CMOU_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CMOU( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CMOU", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def COPPOCK( np.ndarray real not None , int wmaperiod=-2**31 , int roc1period=-2**31 , int roc2period=-2**31 ):
    """ COPPOCK(real[, wmaperiod=?, roc1period=?, roc2period=?])

    Coppock Curve (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        wmaperiod: 10
        roc1period: 11
        roc2period: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_COPPOCK_Lookback(wmaperiod, roc1period, roc2period)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COPPOCK( 0 , endidx , <double *>(real.data) , wmaperiod , roc1period , roc2period , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_COPPOCK_Lookback(wmaperiod, roc1period, roc2period)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COPPOCK( 0 , endidx , <double *>(real.data)+begidx , wmaperiod , roc1period , roc2period , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_COPPOCK", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CORREL( np.ndarray real0 not None , np.ndarray real1 not None , int timeperiod=-2**31 ):
    """ CORREL(real0, real1[, timeperiod=?])

    Pearson's Correlation Coefficient (r) (Statistic Functions)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CORREL_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CORREL( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_CORREL_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CORREL( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CORREL", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def COS( np.ndarray real not None ):
    """ COS(real)

    Vector Trigonometric Cos (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_COS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COS( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_COS_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COS( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_COS", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def COSH( np.ndarray real not None ):
    """ COSH(real)

    Vector Trigonometric Cosh (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_COSH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COSH( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_COSH_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_COSH( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_COSH", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CPR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ CPR(high, low, close)

    Central Pivot Range (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CPR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_CPR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_CPR_Lookback()
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_CPR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CPR", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CRSI( np.ndarray real not None , int timeperiod=-2**31 , int streakperiod=-2**31 , int rankperiod=-2**31 ):
    """ CRSI(real[, timeperiod=?, streakperiod=?, rankperiod=?])

    Connors Relative Strength Index (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 3
        streakperiod: 2
        rankperiod: 100
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CRSI_Lookback(timeperiod, streakperiod, rankperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CRSI( 0 , endidx , <double *>(real.data) , timeperiod , streakperiod , rankperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CRSI_Lookback(timeperiod, streakperiod, rankperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CRSI( 0 , endidx , <double *>(real.data)+begidx , timeperiod , streakperiod , rankperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CRSI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CTI( np.ndarray real not None , int timeperiod=-2**31 ):
    """ CTI(real[, timeperiod=?])

    Correlation Trend Indicator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CTI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CTI( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CTI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CTI( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CTI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CUMSUM( np.ndarray real not None ):
    """ CUMSUM(real)

    Cumulative Sum (Math Operators)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CUMSUM_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CUMSUM( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_CUMSUM_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CUMSUM( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CUMSUM", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def CVI( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 , int rocperiod=-2**31 ):
    """ CVI(high, low[, timeperiod=?, rocperiod=?])

    Chaikin's Volatility (Volatility Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 10
        rocperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_CVI_Lookback(timeperiod, rocperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CVI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , rocperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_CVI_Lookback(timeperiod, rocperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_CVI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , rocperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_CVI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DEMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ DEMA(real[, timeperiod=?])

    Double Exponential Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DEMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DEMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_DEMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DEMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DEMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DIV( np.ndarray real0 not None , np.ndarray real1 not None ):
    """ DIV(real0, real1)

    Vector Arithmetic Div (Math Operators)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DIV_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DIV( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_DIV_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DIV( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DIV", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DONCHIAN( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ DONCHIAN(high, low[, timeperiod=?])

    Donchian Channels (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 20
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DONCHIAN_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_DONCHIAN( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_DONCHIAN_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_DONCHIAN( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DONCHIAN", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DOSC( np.ndarray real not None , int timeperiod=-2**31 , int firstperiod=-2**31 , int secondperiod=-2**31 , int signalperiod=-2**31 ):
    """ DOSC(real[, timeperiod=?, firstperiod=?, secondperiod=?, signalperiod=?])

    Derivative Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
        firstperiod: 5
        secondperiod: 3
        signalperiod: 9
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DOSC_Lookback(timeperiod, firstperiod, secondperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DOSC( 0 , endidx , <double *>(real.data) , timeperiod , firstperiod , secondperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_DOSC_Lookback(timeperiod, firstperiod, secondperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DOSC( 0 , endidx , <double *>(real.data)+begidx , timeperiod , firstperiod , secondperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DOSC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DPO( np.ndarray real not None , int timeperiod=-2**31 ):
    """ DPO(real[, timeperiod=?])

    Detrended Price Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DPO_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DPO( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_DPO_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DPO( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DPO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def DX( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ DX(high, low, close[, timeperiod=?])

    Directional Movement Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_DX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DX( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_DX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_DX( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_DX", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def EFI( np.ndarray close not None , np.ndarray volume not None , int timeperiod=-2**31 ):
    """ EFI(close, volume[, timeperiod=?])

    Elder's Force Index (Volume Indicators)

    Inputs:
        prices: ['close', 'volume']
    Parameters:
        timeperiod: 13
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    close = check_array(close)
    volume = check_array(volume)
    length = check_length2(close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_EFI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EFI( 0 , endidx , <double *>(close.data) , <double *>(volume.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_EFI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EFI( 0 , endidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_EFI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def EMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ EMA(real[, timeperiod=?])

    Exponential Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_EMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_EMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_EMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def EMV( np.ndarray high not None , np.ndarray low not None , np.ndarray volume not None , int timeperiod=-2**31 , double volumedivisor=-4e37 ):
    """ EMV(high, low, volume[, timeperiod=?, volumedivisor=?])

    Arms Ease of Movement (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'volume']
    Parameters:
        timeperiod: 14
        volumedivisor: 10000.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    volume = check_array(volume)
    length = check_length3(high, low, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_EMV_Lookback(timeperiod, volumedivisor)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EMV( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(volume.data) , timeperiod , volumedivisor , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(volume.data))
                lookback = begidx + lib.TA_EMV_Lookback(timeperiod, volumedivisor)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EMV( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(volume.data)+begidx , timeperiod , volumedivisor , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_EMV", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ER( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ER(real[, timeperiod=?])

    Kaufman Efficiency Ratio (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ER_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ER( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ER_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ER( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ER", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ERI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ ERI(high, low, close[, timeperiod=?])

    Elder Ray Index (Bull Power / Bear Power) (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 13
    Outputs:
        bullpower
        bearpower
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outbullpower
        np.ndarray outbearpower
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outbullpower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outbearpower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ERI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outbullpower.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outbearpower.data)[i] = NaN
                retCode = lib.TA_ERI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outbullpower.data)+(lookback if lookback > 0 else 0) , <double *>(outbearpower.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ERI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outbullpower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outbearpower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outbullpower.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outbearpower.data)[i] = NaN
                retCode = lib.TA_ERI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outbullpower.data)+(lookback if lookback > 0 else 0) , <double *>(outbearpower.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ERI", retCode)
    return outbullpower , outbearpower 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def EXP( np.ndarray real not None ):
    """ EXP(real)

    Vector Arithmetic Exp (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_EXP_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EXP( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_EXP_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_EXP( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_EXP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def FISHER( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ FISHER(high, low[, timeperiod=?])

    Fisher Transform (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 10
    Outputs:
        fisher
        trigger
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outfisher
        np.ndarray outtrigger
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outfisher = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrigger = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_FISHER_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfisher.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outtrigger.data)[i] = NaN
                retCode = lib.TA_FISHER( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outfisher.data)+(lookback if lookback > 0 else 0) , <double *>(outtrigger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_FISHER_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outfisher = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrigger = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfisher.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outtrigger.data)[i] = NaN
                retCode = lib.TA_FISHER( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outfisher.data)+(lookback if lookback > 0 else 0) , <double *>(outtrigger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_FISHER", retCode)
    return outfisher , outtrigger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def FLOOR( np.ndarray real not None ):
    """ FLOOR(real)

    Vector Floor (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_FLOOR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FLOOR( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_FLOOR_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FLOOR( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_FLOOR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def FOSC( np.ndarray real not None , int timeperiod=-2**31 ):
    """ FOSC(real[, timeperiod=?])

    Forecast Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 5
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_FOSC_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FOSC( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_FOSC_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FOSC( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_FOSC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def FRACTAL( np.ndarray high not None , np.ndarray low not None , int leftbars=-2**31 , int rightbars=-2**31 ):
    """ FRACTAL(high, low[, leftbars=?, rightbars=?])

    Williams Fractal (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        leftbars: 2
        rightbars: 2
    Outputs:
        swinghigh
        swinglow
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outswinghigh
        np.ndarray outswinglow
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_int_array(0, 0), make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outswinghigh = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outswinglow = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_FRACTAL_Lookback(leftbars, rightbars)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outswinghigh.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outswinglow.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_FRACTAL( 0 , endidx , <double *>(high.data) , <double *>(low.data) , leftbars , rightbars , &outbegidx , &outnbelement , <int *>(outswinghigh.data)+(lookback if lookback > 0 else 0) , <int *>(outswinglow.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_FRACTAL_Lookback(leftbars, rightbars)
            endidx = <int>length - begidx - 1
            outswinghigh = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outswinglow = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outswinghigh.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outswinglow.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_FRACTAL( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , leftbars , rightbars , &outbegidx , &outnbelement , <int *>(outswinghigh.data)+(lookback if lookback > 0 else 0) , <int *>(outswinglow.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_FRACTAL", retCode)
    return outswinghigh , outswinglow 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def FRAMA( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ FRAMA(high, low[, timeperiod=?])

    Fractal Adaptive Moving Average (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 16
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_FRAMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FRAMA( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_FRAMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_FRAMA( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_FRAMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def GATOR( np.ndarray high not None , np.ndarray low not None , int jawperiod=-2**31 , int jawshift=-2**31 , int teethperiod=-2**31 , int teethshift=-2**31 , int lipsperiod=-2**31 , int lipsshift=-2**31 ):
    """ GATOR(high, low[, jawperiod=?, jawshift=?, teethperiod=?, teethshift=?, lipsperiod=?, lipsshift=?])

    Gator Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        jawperiod: 13
        jawshift: 8
        teethperiod: 8
        teethshift: 5
        lipsperiod: 5
        lipsshift: 3
    Outputs:
        upper
        lower
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outupper
        np.ndarray outlower
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outupper = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_GATOR_Lookback(jawperiod, jawshift, teethperiod, teethshift, lipsperiod, lipsshift)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outupper.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlower.data)[i] = NaN
                retCode = lib.TA_GATOR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , jawperiod , jawshift , teethperiod , teethshift , lipsperiod , lipsshift , &outbegidx , &outnbelement , <double *>(outupper.data)+(lookback if lookback > 0 else 0) , <double *>(outlower.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_GATOR_Lookback(jawperiod, jawshift, teethperiod, teethshift, lipsperiod, lipsshift)
            endidx = <int>length - begidx - 1
            outupper = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outlower = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outupper.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outlower.data)[i] = NaN
                retCode = lib.TA_GATOR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , jawperiod , jawshift , teethperiod , teethshift , lipsperiod , lipsshift , &outbegidx , &outnbelement , <double *>(outupper.data)+(lookback if lookback > 0 else 0) , <double *>(outlower.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_GATOR", retCode)
    return outupper , outlower 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HA( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ HA(open, high, low, close)

    Heikin-Ashi Candles (Price Transform)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Outputs:
        haopen
        hahigh
        halow
        haclose
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outhaopen
        np.ndarray outhahigh
        np.ndarray outhalow
        np.ndarray outhaclose
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outhaopen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhahigh = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhalow = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhaclose = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HA_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outhaopen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhahigh.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhalow.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhaclose.data)[i] = NaN
                retCode = lib.TA_HA( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outhaopen.data)+(lookback if lookback > 0 else 0) , <double *>(outhahigh.data)+(lookback if lookback > 0 else 0) , <double *>(outhalow.data)+(lookback if lookback > 0 else 0) , <double *>(outhaclose.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_HA_Lookback()
            endidx = <int>length - begidx - 1
            outhaopen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhahigh = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhalow = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outhaclose = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outhaopen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhahigh.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhalow.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outhaclose.data)[i] = NaN
                retCode = lib.TA_HA( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outhaopen.data)+(lookback if lookback > 0 else 0) , <double *>(outhahigh.data)+(lookback if lookback > 0 else 0) , <double *>(outhalow.data)+(lookback if lookback > 0 else 0) , <double *>(outhaclose.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HA", retCode)
    return outhaopen , outhahigh , outhalow , outhaclose 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ HMA(real[, timeperiod=?])

    Hull Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_DCPERIOD( np.ndarray real not None ):
    """ HT_DCPERIOD(real)

    Hilbert Transform - Dominant Cycle Period (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_DCPERIOD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_DCPERIOD( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_DCPERIOD_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_DCPERIOD( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_DCPERIOD", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_DCPHASE( np.ndarray real not None ):
    """ HT_DCPHASE(real)

    Hilbert Transform - Dominant Cycle Phase (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_DCPHASE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_DCPHASE( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_DCPHASE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_DCPHASE( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_DCPHASE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_PHASOR( np.ndarray real not None ):
    """ HT_PHASOR(real)

    Hilbert Transform - Phasor Components (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Outputs:
        inphase
        quadrature
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinphase
        np.ndarray outquadrature
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinphase = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outquadrature = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_PHASOR_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outinphase.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outquadrature.data)[i] = NaN
                retCode = lib.TA_HT_PHASOR( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outinphase.data)+(lookback if lookback > 0 else 0) , <double *>(outquadrature.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_PHASOR_Lookback()
            endidx = <int>length - begidx - 1
            outinphase = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outquadrature = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outinphase.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outquadrature.data)[i] = NaN
                retCode = lib.TA_HT_PHASOR( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outinphase.data)+(lookback if lookback > 0 else 0) , <double *>(outquadrature.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_PHASOR", retCode)
    return outinphase , outquadrature 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_SINE( np.ndarray real not None ):
    """ HT_SINE(real)

    Hilbert Transform - SineWave (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Outputs:
        sine
        leadsine
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outsine
        np.ndarray outleadsine
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outsine = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outleadsine = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_SINE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsine.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outleadsine.data)[i] = NaN
                retCode = lib.TA_HT_SINE( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outsine.data)+(lookback if lookback > 0 else 0) , <double *>(outleadsine.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_SINE_Lookback()
            endidx = <int>length - begidx - 1
            outsine = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outleadsine = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsine.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outleadsine.data)[i] = NaN
                retCode = lib.TA_HT_SINE( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outsine.data)+(lookback if lookback > 0 else 0) , <double *>(outleadsine.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_SINE", retCode)
    return outsine , outleadsine 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_TRENDLINE( np.ndarray real not None ):
    """ HT_TRENDLINE(real)

    Hilbert Transform - Instantaneous Trendline (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_TRENDLINE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_TRENDLINE( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_TRENDLINE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_HT_TRENDLINE( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_TRENDLINE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def HT_TRENDMODE( np.ndarray real not None ):
    """ HT_TRENDMODE(real)

    Hilbert Transform - Trend vs Cycle Mode (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Outputs:
        integer
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_HT_TRENDMODE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_HT_TRENDMODE( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_HT_TRENDMODE_Lookback()
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_HT_TRENDMODE( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_HT_TRENDMODE", retCode)
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def IBS( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ IBS(high, low, close)

    Internal Bar Strength (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_IBS_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_IBS( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_IBS_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_IBS( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_IBS", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ICHIMOKU( np.ndarray high not None , np.ndarray low not None , int tenkanperiod=-2**31 , int kijunperiod=-2**31 , int senkoubperiod=-2**31 ):
    """ ICHIMOKU(high, low[, tenkanperiod=?, kijunperiod=?, senkoubperiod=?])

    Ichimoku Kinko Hyo (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        tenkanperiod: 9
        kijunperiod: 26
        senkoubperiod: 52
    Outputs:
        tenkansen
        kijunsen
        senkouspana
        senkouspanb
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outtenkansen
        np.ndarray outkijunsen
        np.ndarray outsenkouspana
        np.ndarray outsenkouspanb
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outtenkansen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkijunsen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsenkouspana = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsenkouspanb = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ICHIMOKU_Lookback(tenkanperiod, kijunperiod, senkoubperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outtenkansen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkijunsen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsenkouspana.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsenkouspanb.data)[i] = NaN
                retCode = lib.TA_ICHIMOKU( 0 , endidx , <double *>(high.data) , <double *>(low.data) , tenkanperiod , kijunperiod , senkoubperiod , &outbegidx , &outnbelement , <double *>(outtenkansen.data)+(lookback if lookback > 0 else 0) , <double *>(outkijunsen.data)+(lookback if lookback > 0 else 0) , <double *>(outsenkouspana.data)+(lookback if lookback > 0 else 0) , <double *>(outsenkouspanb.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_ICHIMOKU_Lookback(tenkanperiod, kijunperiod, senkoubperiod)
            endidx = <int>length - begidx - 1
            outtenkansen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkijunsen = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsenkouspana = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsenkouspanb = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outtenkansen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkijunsen.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsenkouspana.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsenkouspanb.data)[i] = NaN
                retCode = lib.TA_ICHIMOKU( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , tenkanperiod , kijunperiod , senkoubperiod , &outbegidx , &outnbelement , <double *>(outtenkansen.data)+(lookback if lookback > 0 else 0) , <double *>(outkijunsen.data)+(lookback if lookback > 0 else 0) , <double *>(outsenkouspana.data)+(lookback if lookback > 0 else 0) , <double *>(outsenkouspanb.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ICHIMOKU", retCode)
    return outtenkansen , outkijunsen , outsenkouspana , outsenkouspanb 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def IMI( np.ndarray open not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ IMI(open, close[, timeperiod=?])

    Intraday Momentum Index (Momentum Indicators)

    Inputs:
        prices: ['open', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    close = check_array(close)
    length = check_length2(open, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_IMI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_IMI( 0 , endidx , <double *>(open.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(open.data), <double*>(close.data))
                lookback = begidx + lib.TA_IMI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_IMI( 0 , endidx , <double *>(open.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_IMI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KAMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ KAMA(real[, timeperiod=?])

    Kaufman Adaptive Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KAMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_KAMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_KAMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_KAMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KAMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KC( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , int atrperiod=-2**31 , double nbdev=-4e37 ):
    """ KC(high, low, close[, timeperiod=?, atrperiod=?, nbdev=?])

    Keltner Channels (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 20
        atrperiod: 10
        nbdev: 2.0
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KC_Lookback(timeperiod, atrperiod, nbdev)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_KC( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , atrperiod , nbdev , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_KC_Lookback(timeperiod, atrperiod, nbdev)
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_KC( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , atrperiod , nbdev , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KC", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KDJ( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int fastk_period=-2**31 , int slowk_period=-2**31 , int slowk_matype=13 , int slowd_period=-2**31 , int slowd_matype=13 ):
    """ KDJ(high, low, close[, fastk_period=?, slowk_period=?, slowk_matype=?, slowd_period=?, slowd_matype=?])

    KDJ Stochastic (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        fastk_period: 9
        slowk_period: 3
        slowk_matype: 13 (Wilder's Smoothed Moving Average)
        slowd_period: 3
        slowd_matype: 13 (Wilder's Smoothed Moving Average)
    Outputs:
        k
        d
        j
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outk
        np.ndarray outd
        np.ndarray outj
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outj = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KDJ_Lookback(fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outj.data)[i] = NaN
                retCode = lib.TA_KDJ( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , fastk_period , slowk_period , slowk_matype , slowd_period , slowd_matype , &outbegidx , &outnbelement , <double *>(outk.data)+(lookback if lookback > 0 else 0) , <double *>(outd.data)+(lookback if lookback > 0 else 0) , <double *>(outj.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_KDJ_Lookback(fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype)
            endidx = <int>length - begidx - 1
            outk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outj = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outj.data)[i] = NaN
                retCode = lib.TA_KDJ( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , fastk_period , slowk_period , slowk_matype , slowd_period , slowd_matype , &outbegidx , &outnbelement , <double *>(outk.data)+(lookback if lookback > 0 else 0) , <double *>(outd.data)+(lookback if lookback > 0 else 0) , <double *>(outj.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KDJ", retCode)
    return outk , outd , outj 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KST( np.ndarray real not None , int roc1period=-2**31 , int roc2period=-2**31 , int roc3period=-2**31 , int roc4period=-2**31 , int sma1period=-2**31 , int sma2period=-2**31 , int sma3period=-2**31 , int sma4period=-2**31 , int signalperiod=-2**31 ):
    """ KST(real[, roc1period=?, roc2period=?, roc3period=?, roc4period=?, sma1period=?, sma2period=?, sma3period=?, sma4period=?, signalperiod=?])

    Know Sure Thing (Pring) (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        roc1period: 10
        roc2period: 15
        roc3period: 20
        roc4period: 30
        sma1period: 10
        sma2period: 10
        sma3period: 10
        sma4period: 15
        signalperiod: 9
    Outputs:
        kst
        kstsignal
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outkst
        np.ndarray outkstsignal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outkst = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkstsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KST_Lookback(roc1period, roc2period, roc3period, roc4period, sma1period, sma2period, sma3period, sma4period, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkst.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkstsignal.data)[i] = NaN
                retCode = lib.TA_KST( 0 , endidx , <double *>(real.data) , roc1period , roc2period , roc3period , roc4period , sma1period , sma2period , sma3period , sma4period , signalperiod , &outbegidx , &outnbelement , <double *>(outkst.data)+(lookback if lookback > 0 else 0) , <double *>(outkstsignal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_KST_Lookback(roc1period, roc2period, roc3period, roc4period, sma1period, sma2period, sma3period, sma4period, signalperiod)
            endidx = <int>length - begidx - 1
            outkst = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkstsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkst.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkstsignal.data)[i] = NaN
                retCode = lib.TA_KST( 0 , endidx , <double *>(real.data)+begidx , roc1period , roc2period , roc3period , roc4period , sma1period , sma2period , sma3period , sma4period , signalperiod , &outbegidx , &outnbelement , <double *>(outkst.data)+(lookback if lookback > 0 else 0) , <double *>(outkstsignal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KST", retCode)
    return outkst , outkstsignal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KSTEXT( np.ndarray real not None , int roc1period=-2**31 , int roc2period=-2**31 , int roc3period=-2**31 , int roc4period=-2**31 , int ma1period=-2**31 , int ma2period=-2**31 , int ma3period=-2**31 , int ma4period=-2**31 , int signalperiod=-2**31 , int rocmatype=0 , int signalmatype=0 ):
    """ KSTEXT(real[, roc1period=?, roc2period=?, roc3period=?, roc4period=?, ma1period=?, ma2period=?, ma3period=?, ma4period=?, signalperiod=?, rocmatype=?, signalmatype=?])

    Know Sure Thing with controllable MA type (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        roc1period: 10
        roc2period: 15
        roc3period: 20
        roc4period: 30
        ma1period: 10
        ma2period: 10
        ma3period: 10
        ma4period: 15
        signalperiod: 9
        rocmatype: 0 (Simple Moving Average)
        signalmatype: 0 (Simple Moving Average)
    Outputs:
        kst
        kstsignal
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outkst
        np.ndarray outkstsignal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outkst = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkstsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KSTEXT_Lookback(roc1period, roc2period, roc3period, roc4period, ma1period, ma2period, ma3period, ma4period, signalperiod, rocmatype, signalmatype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkst.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkstsignal.data)[i] = NaN
                retCode = lib.TA_KSTEXT( 0 , endidx , <double *>(real.data) , roc1period , roc2period , roc3period , roc4period , ma1period , ma2period , ma3period , ma4period , signalperiod , rocmatype , signalmatype , &outbegidx , &outnbelement , <double *>(outkst.data)+(lookback if lookback > 0 else 0) , <double *>(outkstsignal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_KSTEXT_Lookback(roc1period, roc2period, roc3period, roc4period, ma1period, ma2period, ma3period, ma4period, signalperiod, rocmatype, signalmatype)
            endidx = <int>length - begidx - 1
            outkst = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkstsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkst.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkstsignal.data)[i] = NaN
                retCode = lib.TA_KSTEXT( 0 , endidx , <double *>(real.data)+begidx , roc1period , roc2period , roc3period , roc4period , ma1period , ma2period , ma3period , ma4period , signalperiod , rocmatype , signalmatype , &outbegidx , &outnbelement , <double *>(outkst.data)+(lookback if lookback > 0 else 0) , <double *>(outkstsignal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KSTEXT", retCode)
    return outkst , outkstsignal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KURTOSIS( np.ndarray real not None , int timeperiod=-2**31 ):
    """ KURTOSIS(real[, timeperiod=?])

    Rolling Excess Kurtosis (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KURTOSIS_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_KURTOSIS( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_KURTOSIS_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_KURTOSIS( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KURTOSIS", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def KVO( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int signalperiod=-2**31 ):
    """ KVO(high, low, close, volume[, fastperiod=?, slowperiod=?, signalperiod=?])

    Klinger Volume Oscillator (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Parameters:
        fastperiod: 34
        slowperiod: 55
        signalperiod: 13
    Outputs:
        kvo
        kvosignal
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outkvo
        np.ndarray outkvosignal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outkvo = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkvosignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_KVO_Lookback(fastperiod, slowperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkvo.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkvosignal.data)[i] = NaN
                retCode = lib.TA_KVO( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outkvo.data)+(lookback if lookback > 0 else 0) , <double *>(outkvosignal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_KVO_Lookback(fastperiod, slowperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outkvo = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outkvosignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outkvo.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outkvosignal.data)[i] = NaN
                retCode = lib.TA_KVO( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outkvo.data)+(lookback if lookback > 0 else 0) , <double *>(outkvosignal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_KVO", retCode)
    return outkvo , outkvosignal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LINEARREG( np.ndarray real not None , int timeperiod=-2**31 ):
    """ LINEARREG(real[, timeperiod=?])

    Linear Regression (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LINEARREG_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LINEARREG_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LINEARREG", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LINEARREG_ANGLE( np.ndarray real not None , int timeperiod=-2**31 ):
    """ LINEARREG_ANGLE(real[, timeperiod=?])

    Linear Regression Angle (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LINEARREG_ANGLE_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_ANGLE( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LINEARREG_ANGLE_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_ANGLE( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LINEARREG_ANGLE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LINEARREG_INTERCEPT( np.ndarray real not None , int timeperiod=-2**31 ):
    """ LINEARREG_INTERCEPT(real[, timeperiod=?])

    Linear Regression Intercept (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LINEARREG_INTERCEPT_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_INTERCEPT( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LINEARREG_INTERCEPT_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_INTERCEPT( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LINEARREG_INTERCEPT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LINEARREG_SLOPE( np.ndarray real not None , int timeperiod=-2**31 ):
    """ LINEARREG_SLOPE(real[, timeperiod=?])

    Linear Regression Slope (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LINEARREG_SLOPE_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_SLOPE( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LINEARREG_SLOPE_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LINEARREG_SLOPE( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LINEARREG_SLOPE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LN( np.ndarray real not None ):
    """ LN(real)

    Vector Log Natural (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LN( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LN_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LN( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def LOG10( np.ndarray real not None ):
    """ LOG10(real)

    Vector Log10 (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_LOG10_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LOG10( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_LOG10_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_LOG10( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_LOG10", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MA( np.ndarray real not None , int timeperiod=-2**31 , int matype=0 ):
    """ MA(real[, timeperiod=?, matype=?])

    Moving average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
        matype: 0 (Simple Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MA_Lookback(timeperiod, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MA( 0 , endidx , <double *>(real.data) , timeperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MA_Lookback(timeperiod, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MACD( np.ndarray real not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int signalperiod=-2**31 ):
    """ MACD(real[, fastperiod=?, slowperiod=?, signalperiod=?])

    Moving Average Convergence/Divergence (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastperiod: 12
        slowperiod: 26
        signalperiod: 9
    Outputs:
        macd
        macdsignal
        macdhist
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmacd
        np.ndarray outmacdsignal
        np.ndarray outmacdhist
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MACD_Lookback(fastperiod, slowperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACD( 0 , endidx , <double *>(real.data) , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MACD_Lookback(fastperiod, slowperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACD( 0 , endidx , <double *>(real.data)+begidx , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MACD", retCode)
    return outmacd , outmacdsignal , outmacdhist 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MACDEXT( np.ndarray real not None , int fastperiod=-2**31 , int fastmatype=0 , int slowperiod=-2**31 , int slowmatype=0 , int signalperiod=-2**31 , int signalmatype=0 ):
    """ MACDEXT(real[, fastperiod=?, fastmatype=?, slowperiod=?, slowmatype=?, signalperiod=?, signalmatype=?])

    MACD with controllable MA type (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastperiod: 12
        fastmatype: 0 (Simple Moving Average)
        slowperiod: 26
        slowmatype: 0 (Simple Moving Average)
        signalperiod: 9
        signalmatype: 0 (Simple Moving Average)
    Outputs:
        macd
        macdsignal
        macdhist
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmacd
        np.ndarray outmacdsignal
        np.ndarray outmacdhist
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MACDEXT_Lookback(fastperiod, fastmatype, slowperiod, slowmatype, signalperiod, signalmatype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACDEXT( 0 , endidx , <double *>(real.data) , fastperiod , fastmatype , slowperiod , slowmatype , signalperiod , signalmatype , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MACDEXT_Lookback(fastperiod, fastmatype, slowperiod, slowmatype, signalperiod, signalmatype)
            endidx = <int>length - begidx - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACDEXT( 0 , endidx , <double *>(real.data)+begidx , fastperiod , fastmatype , slowperiod , slowmatype , signalperiod , signalmatype , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MACDEXT", retCode)
    return outmacd , outmacdsignal , outmacdhist 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MACDFIX( np.ndarray real not None , int signalperiod=-2**31 ):
    """ MACDFIX(real[, signalperiod=?])

    Moving Average Convergence/Divergence Fix 12/26 (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        signalperiod: 9
    Outputs:
        macd
        macdsignal
        macdhist
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmacd
        np.ndarray outmacdsignal
        np.ndarray outmacdhist
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MACDFIX_Lookback(signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACDFIX( 0 , endidx , <double *>(real.data) , signalperiod , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MACDFIX_Lookback(signalperiod)
            endidx = <int>length - begidx - 1
            outmacd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacd.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdhist.data)[i] = NaN
                retCode = lib.TA_MACDFIX( 0 , endidx , <double *>(real.data)+begidx , signalperiod , &outbegidx , &outnbelement , <double *>(outmacd.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdhist.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MACDFIX", retCode)
    return outmacd , outmacdsignal , outmacdhist 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MACDV( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int signalperiod=-2**31 ):
    """ MACDV(high, low, close[, fastperiod=?, slowperiod=?, signalperiod=?])

    MACD-V, Volatility Normalised Momentum (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        fastperiod: 12
        slowperiod: 26
        signalperiod: 9
    Outputs:
        macdv
        macdvsignal
        macdvhist
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmacdv
        np.ndarray outmacdvsignal
        np.ndarray outmacdvhist
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmacdv = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdvsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdvhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MACDV_Lookback(fastperiod, slowperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdv.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdvsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdvhist.data)[i] = NaN
                retCode = lib.TA_MACDV( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outmacdv.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdvsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdvhist.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_MACDV_Lookback(fastperiod, slowperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outmacdv = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdvsignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmacdvhist = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdv.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdvsignal.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmacdvhist.data)[i] = NaN
                retCode = lib.TA_MACDV( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outmacdv.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdvsignal.data)+(lookback if lookback > 0 else 0) , <double *>(outmacdvhist.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MACDV", retCode)
    return outmacdv , outmacdvsignal , outmacdvhist 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MAENV( np.ndarray real not None , int timeperiod=-2**31 , double percentup=-4e37 , double percentdn=-4e37 , int matype=0 ):
    """ MAENV(real[, timeperiod=?, percentup=?, percentdn=?, matype=?])

    Moving Average Envelope (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        percentup: 10.0
        percentdn: 10.0
        matype: 0 (Simple Moving Average)
    Outputs:
        upperband
        middleband
        lowerband
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outrealupperband
        np.ndarray outrealmiddleband
        np.ndarray outreallowerband
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MAENV_Lookback(timeperiod, percentup, percentdn, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_MAENV( 0 , endidx , <double *>(real.data) , timeperiod , percentup , percentdn , matype , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MAENV_Lookback(timeperiod, percentup, percentdn, matype)
            endidx = <int>length - begidx - 1
            outrealupperband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outrealmiddleband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outreallowerband = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outrealupperband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outrealmiddleband.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outreallowerband.data)[i] = NaN
                retCode = lib.TA_MAENV( 0 , endidx , <double *>(real.data)+begidx , timeperiod , percentup , percentdn , matype , &outbegidx , &outnbelement , <double *>(outrealupperband.data)+(lookback if lookback > 0 else 0) , <double *>(outrealmiddleband.data)+(lookback if lookback > 0 else 0) , <double *>(outreallowerband.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MAENV", retCode)
    return outrealupperband , outrealmiddleband , outreallowerband 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MAMA( np.ndarray real not None , double fastlimit=-4e37 , double slowlimit=-4e37 ):
    """ MAMA(real[, fastlimit=?, slowlimit=?])

    MESA Adaptive Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastlimit: 0.5
        slowlimit: 0.05
    Outputs:
        mama
        fama
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmama
        np.ndarray outfama
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmama = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfama = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MAMA_Lookback(fastlimit, slowlimit)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmama.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfama.data)[i] = NaN
                retCode = lib.TA_MAMA( 0 , endidx , <double *>(real.data) , fastlimit , slowlimit , &outbegidx , &outnbelement , <double *>(outmama.data)+(lookback if lookback > 0 else 0) , <double *>(outfama.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MAMA_Lookback(fastlimit, slowlimit)
            endidx = <int>length - begidx - 1
            outmama = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfama = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmama.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfama.data)[i] = NaN
                retCode = lib.TA_MAMA( 0 , endidx , <double *>(real.data)+begidx , fastlimit , slowlimit , &outbegidx , &outnbelement , <double *>(outmama.data)+(lookback if lookback > 0 else 0) , <double *>(outfama.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MAMA", retCode)
    return outmama , outfama 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MARKETFI( np.ndarray high not None , np.ndarray low not None , np.ndarray volume not None ):
    """ MARKETFI(high, low, volume)

    Market Facilitation Index (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    volume = check_array(volume)
    length = check_length3(high, low, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MARKETFI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MARKETFI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(volume.data))
                lookback = begidx + lib.TA_MARKETFI_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MARKETFI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MARKETFI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MASSI( np.ndarray high not None , np.ndarray low not None , int fastperiod=-2**31 , int slowperiod=-2**31 ):
    """ MASSI(high, low[, fastperiod=?, slowperiod=?])

    Mass Index (Volatility Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        fastperiod: 9
        slowperiod: 25
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MASSI_Lookback(fastperiod, slowperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MASSI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_MASSI_Lookback(fastperiod, slowperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MASSI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , fastperiod , slowperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MASSI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MAVP( np.ndarray real not None , np.ndarray periods not None , int minperiod=-2**31 , int maxperiod=-2**31 , int matype=0 ):
    """ MAVP(real, periods[, minperiod=?, maxperiod=?, matype=?])

    Moving average with variable period (Overlap Studies)

    Inputs:
        real: (any ndarray)
        periods: (any ndarray)
    Parameters:
        minperiod: 2
        maxperiod: 30
        matype: 0 (Simple Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    periods = check_array(periods)
    length = check_length2(real, periods)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0] and (<double*>(periods.data))[0] == (<double*>(periods.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MAVP_Lookback(minperiod, maxperiod, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MAVP( 0 , endidx , <double *>(real.data) , <double *>(periods.data) , minperiod , maxperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real.data), <double*>(periods.data))
                lookback = begidx + lib.TA_MAVP_Lookback(minperiod, maxperiod, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MAVP( 0 , endidx , <double *>(real.data)+begidx , <double *>(periods.data)+begidx , minperiod , maxperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MAVP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MAX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MAX(real[, timeperiod=?])

    Highest value over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MAX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MAX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MAX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MAX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MAX", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MAXINDEX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MAXINDEX(real[, timeperiod=?])

    Index of highest value over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        integer
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MAXINDEX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MAXINDEX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MAXINDEX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MAXINDEX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MAXINDEX", retCode)
    if begidx:
        outinteger_data = <int*>outinteger.data
        with nogil:
            for i from lookback <= i < length:
                outinteger_data[i] += begidx
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MCGD( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MCGD(real[, timeperiod=?])

    McGinley Dynamic (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MCGD_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MCGD( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MCGD_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MCGD( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MCGD", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MEDIAN( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MEDIAN(real[, timeperiod=?])

    Rolling Median (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MEDIAN_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MEDIAN( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MEDIAN_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MEDIAN( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MEDIAN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MEDPRICE( np.ndarray high not None , np.ndarray low not None ):
    """ MEDPRICE(high, low)

    Median Price (Price Transform)

    Inputs:
        prices: ['high', 'low']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MEDPRICE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MEDPRICE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_MEDPRICE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MEDPRICE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MEDPRICE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MFI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None , int timeperiod=-2**31 ):
    """ MFI(high, low, close, volume[, timeperiod=?])

    Money Flow Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MFI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MFI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_MFI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MFI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MFI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MIDPOINT( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MIDPOINT(real[, timeperiod=?])

    MidPoint over period (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MIDPOINT_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIDPOINT( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MIDPOINT_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIDPOINT( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MIDPOINT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MIDPRICE( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ MIDPRICE(high, low[, timeperiod=?])

    Midpoint Price over period (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MIDPRICE_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIDPRICE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_MIDPRICE_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIDPRICE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MIDPRICE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MIN( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MIN(real[, timeperiod=?])

    Lowest value over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MIN_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIN( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MIN_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MIN( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MIN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MININDEX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MININDEX(real[, timeperiod=?])

    Index of lowest value over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        integer
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outinteger
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MININDEX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MININDEX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MININDEX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outinteger = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outinteger.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MININDEX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <int *>(outinteger.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MININDEX", retCode)
    if begidx:
        outinteger_data = <int*>outinteger.data
        with nogil:
            for i from lookback <= i < length:
                outinteger_data[i] += begidx
    return outinteger 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MINMAX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MINMAX(real[, timeperiod=?])

    Lowest and highest values over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        min
        max
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmin
        np.ndarray outmax
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmin = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmax = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MINMAX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmin.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmax.data)[i] = NaN
                retCode = lib.TA_MINMAX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outmin.data)+(lookback if lookback > 0 else 0) , <double *>(outmax.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MINMAX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outmin = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outmax = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmin.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outmax.data)[i] = NaN
                retCode = lib.TA_MINMAX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outmin.data)+(lookback if lookback > 0 else 0) , <double *>(outmax.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MINMAX", retCode)
    return outmin , outmax 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MINMAXINDEX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MINMAXINDEX(real[, timeperiod=?])

    Indexes of lowest and highest values over a specified period (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        minidx
        maxidx
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outminidx
        np.ndarray outmaxidx
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_int_array(0, 0), make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outminidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outmaxidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MINMAXINDEX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outminidx.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outmaxidx.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MINMAXINDEX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <int *>(outminidx.data)+(lookback if lookback > 0 else 0) , <int *>(outmaxidx.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MINMAXINDEX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outminidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outmaxidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    memset(<int*>outminidx.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outmaxidx.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_MINMAXINDEX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <int *>(outminidx.data)+(lookback if lookback > 0 else 0) , <int *>(outmaxidx.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MINMAXINDEX", retCode)
    if begidx:
        outminidx_data = <int*>outminidx.data
        with nogil:
            for i from lookback <= i < length:
                outminidx_data[i] += begidx
    if begidx:
        outmaxidx_data = <int*>outmaxidx.data
        with nogil:
            for i from lookback <= i < length:
                outmaxidx_data[i] += begidx
    return outminidx , outmaxidx 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MINUS_DI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ MINUS_DI(high, low, close[, timeperiod=?])

    Minus Directional Indicator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MINUS_DI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MINUS_DI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_MINUS_DI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MINUS_DI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MINUS_DI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MINUS_DM( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ MINUS_DM(high, low[, timeperiod=?])

    Minus Directional Movement (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MINUS_DM_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MINUS_DM( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_MINUS_DM_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MINUS_DM( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MINUS_DM", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MOM( np.ndarray real not None , int timeperiod=-2**31 ):
    """ MOM(real[, timeperiod=?])

    Momentum (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MOM_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MOM( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_MOM_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MOM( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MOM", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def MULT( np.ndarray real0 not None , np.ndarray real1 not None ):
    """ MULT(real0, real1)

    Vector Arithmetic Mult (Math Operators)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_MULT_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MULT( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_MULT_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_MULT( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_MULT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def NATR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ NATR(high, low, close[, timeperiod=?])

    Normalized Average True Range (Volatility Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_NATR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_NATR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_NATR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_NATR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_NATR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def NVI( np.ndarray close not None , np.ndarray volume not None ):
    """ NVI(close, volume)

    Negative Volume Index (Volume Indicators)

    Inputs:
        prices: ['close', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    close = check_array(close)
    volume = check_array(volume)
    length = check_length2(close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_NVI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_NVI( 0 , endidx , <double *>(close.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_NVI_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_NVI( 0 , endidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_NVI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def OBV( np.ndarray real not None , np.ndarray volume not None ):
    """ OBV(real, volume)

    On Balance Volume (Volume Indicators)

    Inputs:
        real: (any ndarray)
        prices: ['volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    volume = check_array(volume)
    length = check_length2(real, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_OBV_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_OBV( 0 , endidx , <double *>(real.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real.data), <double*>(volume.data))
                lookback = begidx + lib.TA_OBV_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_OBV( 0 , endidx , <double *>(real.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_OBV", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PERCENTB( np.ndarray real not None , int timeperiod=-2**31 , double nbdevup=-4e37 , double nbdevdn=-4e37 , int matype=0 ):
    """ PERCENTB(real[, timeperiod=?, nbdevup=?, nbdevdn=?, matype=?])

    Bollinger Bands %B (Volatility Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        nbdevup: 2.0
        nbdevdn: 2.0
        matype: 0 (Simple Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PERCENTB_Lookback(timeperiod, nbdevup, nbdevdn, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTB( 0 , endidx , <double *>(real.data) , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_PERCENTB_Lookback(timeperiod, nbdevup, nbdevdn, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTB( 0 , endidx , <double *>(real.data)+begidx , timeperiod , nbdevup , nbdevdn , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PERCENTB", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PERCENTILE( np.ndarray real not None , int timeperiod=-2**31 , double percentile=50.0 ):
    """ PERCENTILE(real[, timeperiod=?, percentile=?])

    Percentile (nearest rank) (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 100
        percentile: 50.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PERCENTILE_Lookback(timeperiod, percentile)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTILE( 0 , endidx , <double *>(real.data) , timeperiod , percentile , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_PERCENTILE_Lookback(timeperiod, percentile)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTILE( 0 , endidx , <double *>(real.data)+begidx , timeperiod , percentile , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PERCENTILE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PERCENTRANK( np.ndarray real not None , int timeperiod=-2**31 ):
    """ PERCENTRANK(real[, timeperiod=?])

    Percent Rank (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 100
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PERCENTRANK_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTRANK( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_PERCENTRANK_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PERCENTRANK( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PERCENTRANK", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PLUS_DI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ PLUS_DI(high, low, close[, timeperiod=?])

    Plus Directional Indicator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PLUS_DI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PLUS_DI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_PLUS_DI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PLUS_DI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PLUS_DI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PLUS_DM( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 ):
    """ PLUS_DM(high, low[, timeperiod=?])

    Plus Directional Movement (Momentum Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PLUS_DM_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PLUS_DM( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_PLUS_DM_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PLUS_DM( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PLUS_DM", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PPO( np.ndarray real not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int matype=1 ):
    """ PPO(real[, fastperiod=?, slowperiod=?, matype=?])

    Percentage Price Oscillator (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastperiod: 12
        slowperiod: 26
        matype: 1 (Exponential Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PPO_Lookback(fastperiod, slowperiod, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PPO( 0 , endidx , <double *>(real.data) , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_PPO_Lookback(fastperiod, slowperiod, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PPO( 0 , endidx , <double *>(real.data)+begidx , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PPO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PSO( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int fastk_period=-2**31 , int emaperiod=-2**31 ):
    """ PSO(high, low, close[, fastk_period=?, emaperiod=?])

    Premier Stochastic Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        fastk_period: 8
        emaperiod: 5
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PSO_Lookback(fastk_period, emaperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PSO( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , fastk_period , emaperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_PSO_Lookback(fastk_period, emaperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PSO( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , fastk_period , emaperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PSO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PSY( np.ndarray real not None , int timeperiod=-2**31 ):
    """ PSY(real[, timeperiod=?])

    Psychological Line (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 12
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PSY_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PSY( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_PSY_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PSY( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PSY", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PVI( np.ndarray close not None , np.ndarray volume not None ):
    """ PVI(close, volume)

    Positive Volume Index (Volume Indicators)

    Inputs:
        prices: ['close', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    close = check_array(close)
    volume = check_array(volume)
    length = check_length2(close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PVI_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVI( 0 , endidx , <double *>(close.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_PVI_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVI( 0 , endidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PVI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PVO( np.ndarray volume not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int matype=1 ):
    """ PVO(volume[, fastperiod=?, slowperiod=?, matype=?])

    Percentage Volume Oscillator (Volume Indicators)

    Inputs:
        prices: ['volume']
    Parameters:
        fastperiod: 12
        slowperiod: 26
        matype: 1 (Exponential Moving Average)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    volume = check_array(volume)
    length = volume.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PVO_Lookback(fastperiod, slowperiod, matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVO( 0 , endidx , <double *>(volume.data) , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(volume.data))
                lookback = begidx + lib.TA_PVO_Lookback(fastperiod, slowperiod, matype)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVO( 0 , endidx , <double *>(volume.data)+begidx , fastperiod , slowperiod , matype , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PVO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def PVT( np.ndarray close not None , np.ndarray volume not None ):
    """ PVT(close, volume)

    Price Volume Trend (Volume Indicators)

    Inputs:
        prices: ['close', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    close = check_array(close)
    volume = check_array(volume)
    length = check_length2(close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_PVT_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVT( 0 , endidx , <double *>(close.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_PVT_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_PVT( 0 , endidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_PVT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def QSTICK( np.ndarray open not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ QSTICK(open, close[, timeperiod=?])

    Qstick (Momentum Indicators)

    Inputs:
        prices: ['open', 'close']
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    close = check_array(close)
    length = check_length2(open, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_QSTICK_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_QSTICK( 0 , endidx , <double *>(open.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(open.data), <double*>(close.data))
                lookback = begidx + lib.TA_QSTICK_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_QSTICK( 0 , endidx , <double *>(open.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_QSTICK", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def RMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ RMA(real[, timeperiod=?])

    Wilder's Smoothed Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_RMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_RMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_RMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ROC( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ROC(real[, timeperiod=?])

    Rate of change : ((real/prevPrice)-1)*100 (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ROC_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROC( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ROC_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROC( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ROC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ROCP( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ROCP(real[, timeperiod=?])

    Rate of change Percentage: (real-prevPrice)/prevPrice (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ROCP_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCP( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ROCP_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCP( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ROCP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ROCR( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ROCR(real[, timeperiod=?])

    Rate of change ratio: (real/prevPrice) (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ROCR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCR( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ROCR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCR( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ROCR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ROCR100( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ROCR100(real[, timeperiod=?])

    Rate of change ratio 100 scale: (real/prevPrice)*100 (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ROCR100_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCR100( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ROCR100_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROCR100( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ROCR100", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ROGERSSATCHELL( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , double annualization=252.0 ):
    """ ROGERSSATCHELL(open, high, low, close[, timeperiod=?, annualization=?])

    Rogers-Satchell Volatility (Volatility Indicators)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        timeperiod: 10
        annualization: 252.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ROGERSSATCHELL_Lookback(timeperiod, annualization)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROGERSSATCHELL( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ROGERSSATCHELL_Lookback(timeperiod, annualization)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ROGERSSATCHELL( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ROGERSSATCHELL", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def RSI( np.ndarray real not None , int timeperiod=-2**31 ):
    """ RSI(real[, timeperiod=?])

    Relative Strength Index (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_RSI_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RSI( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_RSI_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RSI( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_RSI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def RVI( np.ndarray real not None , int timeperiod=-2**31 , int stddevperiod=-2**31 ):
    """ RVI(real[, timeperiod=?, stddevperiod=?])

    Relative Volatility Index (Volatility Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
        stddevperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_RVI_Lookback(timeperiod, stddevperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVI( 0 , endidx , <double *>(real.data) , timeperiod , stddevperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_RVI_Lookback(timeperiod, stddevperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVI( 0 , endidx , <double *>(real.data)+begidx , timeperiod , stddevperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_RVI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def RVIR( np.ndarray high not None , np.ndarray low not None , int timeperiod=-2**31 , int stddevperiod=-2**31 ):
    """ RVIR(high, low[, timeperiod=?, stddevperiod=?])

    Relative Volatility Index, refined high/low form (Volatility Indicators)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        timeperiod: 14
        stddevperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_RVIR_Lookback(timeperiod, stddevperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVIR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , timeperiod , stddevperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_RVIR_Lookback(timeperiod, stddevperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVIR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , timeperiod , stddevperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_RVIR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def RVOL( np.ndarray volume not None , int timeperiod=-2**31 ):
    """ RVOL(volume[, timeperiod=?])

    Relative Volume (Volume Indicators)

    Inputs:
        prices: ['volume']
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    volume = check_array(volume)
    length = volume.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_RVOL_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVOL( 0 , endidx , <double *>(volume.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(volume.data))
                lookback = begidx + lib.TA_RVOL_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_RVOL( 0 , endidx , <double *>(volume.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_RVOL", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SAR( np.ndarray high not None , np.ndarray low not None , double acceleration=0.02 , double maximum=0.2 ):
    """ SAR(high, low[, acceleration=?, maximum=?])

    Parabolic SAR (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        acceleration: 0.02
        maximum: 0.2
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SAR_Lookback(acceleration, maximum)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SAR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , acceleration , maximum , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_SAR_Lookback(acceleration, maximum)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SAR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , acceleration , maximum , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SAR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SAREXT( np.ndarray high not None , np.ndarray low not None , double startvalue=-4e37 , double offsetonreverse=-4e37 , double accelerationinitlong=-4e37 , double accelerationlong=-4e37 , double accelerationmaxlong=-4e37 , double accelerationinitshort=-4e37 , double accelerationshort=-4e37 , double accelerationmaxshort=-4e37 ):
    """ SAREXT(high, low[, startvalue=?, offsetonreverse=?, accelerationinitlong=?, accelerationlong=?, accelerationmaxlong=?, accelerationinitshort=?, accelerationshort=?, accelerationmaxshort=?])

    Parabolic SAR - Extended (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        startvalue: 0.0
        offsetonreverse: 0.0
        accelerationinitlong: 0.02
        accelerationlong: 0.02
        accelerationmaxlong: 0.2
        accelerationinitshort: 0.02
        accelerationshort: 0.02
        accelerationmaxshort: 0.2
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SAREXT_Lookback(startvalue, offsetonreverse, accelerationinitlong, accelerationlong, accelerationmaxlong, accelerationinitshort, accelerationshort, accelerationmaxshort)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SAREXT( 0 , endidx , <double *>(high.data) , <double *>(low.data) , startvalue , offsetonreverse , accelerationinitlong , accelerationlong , accelerationmaxlong , accelerationinitshort , accelerationshort , accelerationmaxshort , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_SAREXT_Lookback(startvalue, offsetonreverse, accelerationinitlong, accelerationlong, accelerationmaxlong, accelerationinitshort, accelerationshort, accelerationmaxshort)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SAREXT( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , startvalue , offsetonreverse , accelerationinitlong , accelerationlong , accelerationmaxlong , accelerationinitshort , accelerationshort , accelerationmaxshort , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SAREXT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SHARPE( np.ndarray real not None , int timeperiod=-2**31 , double riskfreerate=-4e37 , double annualization=252.0 ):
    """ SHARPE(real[, timeperiod=?, riskfreerate=?, annualization=?])

    Rolling Sharpe Ratio (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        riskfreerate: 0.0
        annualization: 252.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SHARPE_Lookback(timeperiod, riskfreerate, annualization)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SHARPE( 0 , endidx , <double *>(real.data) , timeperiod , riskfreerate , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SHARPE_Lookback(timeperiod, riskfreerate, annualization)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SHARPE( 0 , endidx , <double *>(real.data)+begidx , timeperiod , riskfreerate , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SHARPE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SI( np.ndarray open not None , np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , double limitmove=-4e37 ):
    """ SI(open, high, low, close[, limitmove=?])

    Wilder Swing Index (Momentum Indicators)

    Inputs:
        prices: ['open', 'high', 'low', 'close']
    Parameters:
        limitmove: 3.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    open = check_array(open)
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length4(open, high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(open.data))[0] == (<double*>(open.data))[0] and (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SI_Lookback(limitmove)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SI( 0 , endidx , <double *>(open.data) , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , limitmove , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(open.data), <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_SI_Lookback(limitmove)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SI( 0 , endidx , <double *>(open.data)+begidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , limitmove , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SIN( np.ndarray real not None ):
    """ SIN(real)

    Vector Trigonometric Sin (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SIN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SIN( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SIN_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SIN( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SIN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SINH( np.ndarray real not None ):
    """ SINH(real)

    Vector Trigonometric Sinh (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SINH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SINH( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SINH_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SINH( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SINH", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SKEW( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SKEW(real[, timeperiod=?])

    Rolling Skewness (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SKEW_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SKEW( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SKEW_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SKEW( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SKEW", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SMA(real[, timeperiod=?])

    Simple Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SMI( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , int fastperiod=-2**31 , int slowperiod=-2**31 , int signalperiod=-2**31 ):
    """ SMI(high, low, close[, timeperiod=?, fastperiod=?, slowperiod=?, signalperiod=?])

    Stochastic Momentum Index (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 13
        fastperiod: 2
        slowperiod: 25
        signalperiod: 9
    Outputs:
        smi
        smisignal
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outsmi
        np.ndarray outsmisignal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outsmi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsmisignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SMI_Lookback(timeperiod, fastperiod, slowperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsmi.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsmisignal.data)[i] = NaN
                retCode = lib.TA_SMI( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outsmi.data)+(lookback if lookback > 0 else 0) , <double *>(outsmisignal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_SMI_Lookback(timeperiod, fastperiod, slowperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outsmi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsmisignal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsmi.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outsmisignal.data)[i] = NaN
                retCode = lib.TA_SMI( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , fastperiod , slowperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outsmi.data)+(lookback if lookback > 0 else 0) , <double *>(outsmisignal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SMI", retCode)
    return outsmi , outsmisignal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SORTINO( np.ndarray real not None , int timeperiod=-2**31 , double mar=-4e37 , double annualization=252.0 ):
    """ SORTINO(real[, timeperiod=?, mar=?, annualization=?])

    Rolling Sortino Ratio (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        mar: 0.0
        annualization: 252.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SORTINO_Lookback(timeperiod, mar, annualization)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SORTINO( 0 , endidx , <double *>(real.data) , timeperiod , mar , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SORTINO_Lookback(timeperiod, mar, annualization)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SORTINO( 0 , endidx , <double *>(real.data)+begidx , timeperiod , mar , annualization , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SORTINO", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SQRT( np.ndarray real not None ):
    """ SQRT(real)

    Vector Square Root (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SQRT_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SQRT( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SQRT_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SQRT( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SQRT", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SQZMOM( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int bbperiod=-2**31 , double nbdev=-4e37 , int kcperiod=-2**31 , double factorwide=-4e37 , double factornormal=-4e37 , double factornarrow=-4e37 ):
    """ SQZMOM(high, low, close[, bbperiod=?, nbdev=?, kcperiod=?, factorwide=?, factornormal=?, factornarrow=?])

    Squeeze Momentum and Level (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        bbperiod: 20
        nbdev: 2.0
        kcperiod: 20
        factorwide: 2.0
        factornormal: 1.5
        factornarrow: 1.0
    Outputs:
        momentum
        squeeze
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outmomentum
        np.ndarray outsqueeze
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outmomentum = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsqueeze = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SQZMOM_Lookback(bbperiod, nbdev, kcperiod, factorwide, factornormal, factornarrow)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmomentum.data)[i] = NaN
                    memset(<int*>outsqueeze.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_SQZMOM( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , bbperiod , nbdev , kcperiod , factorwide , factornormal , factornarrow , &outbegidx , &outnbelement , <double *>(outmomentum.data)+(lookback if lookback > 0 else 0) , <int *>(outsqueeze.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_SQZMOM_Lookback(bbperiod, nbdev, kcperiod, factorwide, factornormal, factornarrow)
            endidx = <int>length - begidx - 1
            outmomentum = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outsqueeze = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outmomentum.data)[i] = NaN
                    memset(<int*>outsqueeze.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_SQZMOM( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , bbperiod , nbdev , kcperiod , factorwide , factornormal , factornarrow , &outbegidx , &outnbelement , <double *>(outmomentum.data)+(lookback if lookback > 0 else 0) , <int *>(outsqueeze.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SQZMOM", retCode)
    return outmomentum , outsqueeze 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SSF( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SSF(real[, timeperiod=?])

    Ehlers SuperSmoother Filter (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SSF_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SSF( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SSF_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SSF( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SSF", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def STC( np.ndarray real not None , int fastperiod=-2**31 , int slowperiod=-2**31 , int cycleperiod=-2**31 ):
    """ STC(real[, fastperiod=?, slowperiod=?, cycleperiod=?])

    Schaff Trend Cycle (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        fastperiod: 23
        slowperiod: 50
        cycleperiod: 10
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_STC_Lookback(fastperiod, slowperiod, cycleperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_STC( 0 , endidx , <double *>(real.data) , fastperiod , slowperiod , cycleperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_STC_Lookback(fastperiod, slowperiod, cycleperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_STC( 0 , endidx , <double *>(real.data)+begidx , fastperiod , slowperiod , cycleperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_STC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def STDDEV( np.ndarray real not None , int timeperiod=-2**31 , double nbdev=-4e37 ):
    """ STDDEV(real[, timeperiod=?, nbdev=?])

    Standard Deviation (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 5
        nbdev: 1.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_STDDEV_Lookback(timeperiod, nbdev)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_STDDEV( 0 , endidx , <double *>(real.data) , timeperiod , nbdev , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_STDDEV_Lookback(timeperiod, nbdev)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_STDDEV( 0 , endidx , <double *>(real.data)+begidx , timeperiod , nbdev , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_STDDEV", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def STOCH( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int fastk_period=-2**31 , int slowk_period=-2**31 , int slowk_matype=0 , int slowd_period=-2**31 , int slowd_matype=0 ):
    """ STOCH(high, low, close[, fastk_period=?, slowk_period=?, slowk_matype=?, slowd_period=?, slowd_matype=?])

    Stochastic (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        fastk_period: 5
        slowk_period: 3
        slowk_matype: 0 (Simple Moving Average)
        slowd_period: 3
        slowd_matype: 0 (Simple Moving Average)
    Outputs:
        slowk
        slowd
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outslowk
        np.ndarray outslowd
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outslowk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outslowd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_STOCH_Lookback(fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outslowk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outslowd.data)[i] = NaN
                retCode = lib.TA_STOCH( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , fastk_period , slowk_period , slowk_matype , slowd_period , slowd_matype , &outbegidx , &outnbelement , <double *>(outslowk.data)+(lookback if lookback > 0 else 0) , <double *>(outslowd.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_STOCH_Lookback(fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype)
            endidx = <int>length - begidx - 1
            outslowk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outslowd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outslowk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outslowd.data)[i] = NaN
                retCode = lib.TA_STOCH( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , fastk_period , slowk_period , slowk_matype , slowd_period , slowd_matype , &outbegidx , &outnbelement , <double *>(outslowk.data)+(lookback if lookback > 0 else 0) , <double *>(outslowd.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_STOCH", retCode)
    return outslowk , outslowd 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def STOCHF( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int fastk_period=-2**31 , int fastd_period=-2**31 , int fastd_matype=0 ):
    """ STOCHF(high, low, close[, fastk_period=?, fastd_period=?, fastd_matype=?])

    Stochastic Fast (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        fastk_period: 5
        fastd_period: 3
        fastd_matype: 0 (Simple Moving Average)
    Outputs:
        fastk
        fastd
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outfastk
        np.ndarray outfastd
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outfastk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfastd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_STOCHF_Lookback(fastk_period, fastd_period, fastd_matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfastk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfastd.data)[i] = NaN
                retCode = lib.TA_STOCHF( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , fastk_period , fastd_period , fastd_matype , &outbegidx , &outnbelement , <double *>(outfastk.data)+(lookback if lookback > 0 else 0) , <double *>(outfastd.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_STOCHF_Lookback(fastk_period, fastd_period, fastd_matype)
            endidx = <int>length - begidx - 1
            outfastk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfastd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfastk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfastd.data)[i] = NaN
                retCode = lib.TA_STOCHF( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , fastk_period , fastd_period , fastd_matype , &outbegidx , &outnbelement , <double *>(outfastk.data)+(lookback if lookback > 0 else 0) , <double *>(outfastd.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_STOCHF", retCode)
    return outfastk , outfastd 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def STOCHRSI( np.ndarray real not None , int timeperiod=-2**31 , int fastk_period=-2**31 , int fastd_period=-2**31 , int fastd_matype=0 ):
    """ STOCHRSI(real[, timeperiod=?, fastk_period=?, fastd_period=?, fastd_matype=?])

    Stochastic Relative Strength Index (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
        fastk_period: 5
        fastd_period: 3
        fastd_matype: 0 (Simple Moving Average)
    Outputs:
        fastk
        fastd
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outfastk
        np.ndarray outfastd
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outfastk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfastd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_STOCHRSI_Lookback(timeperiod, fastk_period, fastd_period, fastd_matype)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfastk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfastd.data)[i] = NaN
                retCode = lib.TA_STOCHRSI( 0 , endidx , <double *>(real.data) , timeperiod , fastk_period , fastd_period , fastd_matype , &outbegidx , &outnbelement , <double *>(outfastk.data)+(lookback if lookback > 0 else 0) , <double *>(outfastd.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_STOCHRSI_Lookback(timeperiod, fastk_period, fastd_period, fastd_matype)
            endidx = <int>length - begidx - 1
            outfastk = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outfastd = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outfastk.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outfastd.data)[i] = NaN
                retCode = lib.TA_STOCHRSI( 0 , endidx , <double *>(real.data)+begidx , timeperiod , fastk_period , fastd_period , fastd_matype , &outbegidx , &outnbelement , <double *>(outfastk.data)+(lookback if lookback > 0 else 0) , <double *>(outfastd.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_STOCHRSI", retCode)
    return outfastk , outfastd 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SUB( np.ndarray real0 not None , np.ndarray real1 not None ):
    """ SUB(real0, real1)

    Vector Arithmetic Subtraction (Math Operators)

    Inputs:
        real0: (any ndarray)
        real1: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real0 = check_array(real0)
    real1 = check_array(real1)
    length = check_length2(real0, real1)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real0.data))[0] == (<double*>(real0.data))[0] and (<double*>(real1.data))[0] == (<double*>(real1.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SUB_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SUB( 0 , endidx , <double *>(real0.data) , <double *>(real1.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real0.data), <double*>(real1.data))
                lookback = begidx + lib.TA_SUB_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SUB( 0 , endidx , <double *>(real0.data)+begidx , <double *>(real1.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SUB", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SUM( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SUM(real[, timeperiod=?])

    Summation (Math Operators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SUM_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SUM( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SUM_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SUM( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SUM", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SUPERTREND( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 , double multiplier=3.0 ):
    """ SUPERTREND(high, low, close[, timeperiod=?, multiplier=?])

    SuperTrend (Overlap Studies)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 10
        multiplier: 3.0
    Outputs:
        supertrend
        trend
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outsupertrend
        np.ndarray outtrend
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outsupertrend = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrend = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SUPERTREND_Lookback(timeperiod, multiplier)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsupertrend.data)[i] = NaN
                    memset(<int*>outtrend.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_SUPERTREND( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , multiplier , &outbegidx , &outnbelement , <double *>(outsupertrend.data)+(lookback if lookback > 0 else 0) , <int *>(outtrend.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_SUPERTREND_Lookback(timeperiod, multiplier)
            endidx = <int>length - begidx - 1
            outsupertrend = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrend = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outsupertrend.data)[i] = NaN
                    memset(<int*>outtrend.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_SUPERTREND( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , multiplier , &outbegidx , &outnbelement , <double *>(outsupertrend.data)+(lookback if lookback > 0 else 0) , <int *>(outtrend.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SUPERTREND", retCode)
    return outsupertrend , outtrend 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SWAK_2PHP( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SWAK_2PHP(real[, timeperiod=?])

    Swiss Army Knife - Two-Pole High-Pass Filter (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SWAK_2PHP_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_2PHP( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SWAK_2PHP_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_2PHP( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SWAK_2PHP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SWAK_BP( np.ndarray real not None , int timeperiod=-2**31 , double delta=0.1 ):
    """ SWAK_BP(real[, timeperiod=?, delta=?])

    Swiss Army Knife - Band-Pass Filter (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
        delta: 0.1
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SWAK_BP_Lookback(timeperiod, delta)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_BP( 0 , endidx , <double *>(real.data) , timeperiod , delta , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SWAK_BP_Lookback(timeperiod, delta)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_BP( 0 , endidx , <double *>(real.data)+begidx , timeperiod , delta , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SWAK_BP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SWAK_BUTTER( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SWAK_BUTTER(real[, timeperiod=?])

    Swiss Army Knife - Butterworth Filter (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SWAK_BUTTER_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_BUTTER( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SWAK_BUTTER_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_BUTTER( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SWAK_BUTTER", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SWAK_GAUSS( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SWAK_GAUSS(real[, timeperiod=?])

    Swiss Army Knife - Gaussian Filter (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SWAK_GAUSS_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_GAUSS( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SWAK_GAUSS_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_GAUSS( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SWAK_GAUSS", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def SWAK_HP( np.ndarray real not None , int timeperiod=-2**31 ):
    """ SWAK_HP(real[, timeperiod=?])

    Swiss Army Knife - High-Pass Filter (Cycle Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 20
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_SWAK_HP_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_HP( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_SWAK_HP_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_SWAK_HP( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_SWAK_HP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def T3( np.ndarray real not None , int timeperiod=-2**31 , double vfactor=-4e37 ):
    """ T3(real[, timeperiod=?, vfactor=?])

    Triple Exponential Moving Average (T3) (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 5
        vfactor: 0.7
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_T3_Lookback(timeperiod, vfactor)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_T3( 0 , endidx , <double *>(real.data) , timeperiod , vfactor , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_T3_Lookback(timeperiod, vfactor)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_T3( 0 , endidx , <double *>(real.data)+begidx , timeperiod , vfactor , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_T3", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TAN( np.ndarray real not None ):
    """ TAN(real)

    Vector Trigonometric Tan (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TAN_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TAN( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TAN_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TAN( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TAN", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TANH( np.ndarray real not None ):
    """ TANH(real)

    Vector Trigonometric Tanh (Math Transform)

    Inputs:
        real: (any ndarray)
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TANH_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TANH( 0 , endidx , <double *>(real.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TANH_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TANH( 0 , endidx , <double *>(real.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TANH", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TEMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ TEMA(real[, timeperiod=?])

    Triple Exponential Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TEMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TEMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TEMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TEMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TEMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TRANGE( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ TRANGE(high, low, close)

    True Range (Volatility Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TRANGE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRANGE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_TRANGE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRANGE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TRANGE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TRIMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ TRIMA(real[, timeperiod=?])

    Triangular Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TRIMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRIMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TRIMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRIMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TRIMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TRIX( np.ndarray real not None , int timeperiod=-2**31 ):
    """ TRIX(real[, timeperiod=?])

    1-day Rate-Of-Change (ROC) of a Triple Smooth EMA (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TRIX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRIX( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TRIX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TRIX( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TRIX", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TSF( np.ndarray real not None , int timeperiod=-2**31 ):
    """ TSF(real[, timeperiod=?])

    Time Series Forecast (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TSF_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TSF( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TSF_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TSF( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TSF", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TSI( np.ndarray real not None , int firstperiod=-2**31 , int secondperiod=-2**31 ):
    """ TSI(real[, firstperiod=?, secondperiod=?])

    True Strength Index (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        firstperiod: 25
        secondperiod: 13
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TSI_Lookback(firstperiod, secondperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TSI( 0 , endidx , <double *>(real.data) , firstperiod , secondperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_TSI_Lookback(firstperiod, secondperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TSI( 0 , endidx , <double *>(real.data)+begidx , firstperiod , secondperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TSI", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def TYPPRICE( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ TYPPRICE(high, low, close)

    Typical Price (Price Transform)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_TYPPRICE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TYPPRICE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_TYPPRICE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_TYPPRICE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_TYPPRICE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ULCER( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ULCER(real[, timeperiod=?])

    Ulcer Index (Volatility Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ULCER_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULCER( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ULCER_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULCER( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ULCER", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ULCER_ROLL( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ULCER_ROLL(real[, timeperiod=?])

    Ulcer Index, rolling high (Volatility Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ULCER_ROLL_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULCER_ROLL( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ULCER_ROLL_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULCER_ROLL( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ULCER_ROLL", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ULTOSC( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod1=-2**31 , int timeperiod2=-2**31 , int timeperiod3=-2**31 ):
    """ ULTOSC(high, low, close[, timeperiod1=?, timeperiod2=?, timeperiod3=?])

    Ultimate Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod1: 7
        timeperiod2: 14
        timeperiod3: 28
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ULTOSC_Lookback(timeperiod1, timeperiod2, timeperiod3)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULTOSC( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod1 , timeperiod2 , timeperiod3 , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_ULTOSC_Lookback(timeperiod1, timeperiod2, timeperiod3)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ULTOSC( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod1 , timeperiod2 , timeperiod3 , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ULTOSC", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VAR( np.ndarray real not None , int timeperiod=-2**31 , double nbdev=-4e37 ):
    """ VAR(real[, timeperiod=?, nbdev=?])

    Variance (Statistic Functions)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 5
        nbdev: 1.0
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VAR_Lookback(timeperiod, nbdev)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VAR( 0 , endidx , <double *>(real.data) , timeperiod , nbdev , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_VAR_Lookback(timeperiod, nbdev)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VAR( 0 , endidx , <double *>(real.data)+begidx , timeperiod , nbdev , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VAR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VHF( np.ndarray real not None , int timeperiod=-2**31 ):
    """ VHF(real[, timeperiod=?])

    Vertical Horizontal Filter (Momentum Indicators)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 28
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VHF_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VHF( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_VHF_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VHF( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VHF", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VIDYA( np.ndarray real not None , int timeperiod=-2**31 , int cmoperiod=-2**31 ):
    """ VIDYA(real[, timeperiod=?, cmoperiod=?])

    Variable Index Dynamic Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 12
        cmoperiod: 9
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VIDYA_Lookback(timeperiod, cmoperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VIDYA( 0 , endidx , <double *>(real.data) , timeperiod , cmoperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_VIDYA_Lookback(timeperiod, cmoperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VIDYA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , cmoperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VIDYA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VORTEX( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ VORTEX(high, low, close[, timeperiod=?])

    Vortex Indicator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        plusvi
        minusvi
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outplusvi
        np.ndarray outminusvi
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outplusvi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outminusvi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VORTEX_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outplusvi.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outminusvi.data)[i] = NaN
                retCode = lib.TA_VORTEX( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outplusvi.data)+(lookback if lookback > 0 else 0) , <double *>(outminusvi.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_VORTEX_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outplusvi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outminusvi = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outplusvi.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outminusvi.data)[i] = NaN
                retCode = lib.TA_VORTEX( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outplusvi.data)+(lookback if lookback > 0 else 0) , <double *>(outminusvi.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VORTEX", retCode)
    return outplusvi , outminusvi 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VWAP( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , np.ndarray volume not None ):
    """ VWAP(high, low, close, volume)

    Volume Weighted Average Price (Volume Indicators)

    Inputs:
        prices: ['high', 'low', 'close', 'volume']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    volume = check_array(volume)
    length = check_length4(high, low, close, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VWAP_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VWAP( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , <double *>(volume.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx4(length, <double*>(high.data), <double*>(low.data), <double*>(close.data), <double*>(volume.data))
                lookback = begidx + lib.TA_VWAP_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VWAP( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , <double *>(volume.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VWAP", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def VWMA( np.ndarray real not None , np.ndarray volume not None , int timeperiod=-2**31 ):
    """ VWMA(real, volume[, timeperiod=?])

    Volume Weighted Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
        prices: ['volume']
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    volume = check_array(volume)
    length = check_length2(real, volume)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0] and (<double*>(volume.data))[0] == (<double*>(volume.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_VWMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VWMA( 0 , endidx , <double *>(real.data) , <double *>(volume.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(real.data), <double*>(volume.data))
                lookback = begidx + lib.TA_VWMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_VWMA( 0 , endidx , <double *>(real.data)+begidx , <double *>(volume.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_VWMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def WAD( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ WAD(high, low, close)

    Williams' Accumulation/Distribution (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_WAD_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WAD( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_WAD_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WAD( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_WAD", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def WAVETREND( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int channelperiod=-2**31 , int averageperiod=-2**31 , int signalperiod=-2**31 ):
    """ WAVETREND(high, low, close[, channelperiod=?, averageperiod=?, signalperiod=?])

    WaveTrend Oscillator (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        channelperiod: 10
        averageperiod: 21
        signalperiod: 4
    Outputs:
        wt1
        wt2
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outwt1
        np.ndarray outwt2
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0), make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outwt1 = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outwt2 = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_WAVETREND_Lookback(channelperiod, averageperiod, signalperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outwt1.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outwt2.data)[i] = NaN
                retCode = lib.TA_WAVETREND( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , channelperiod , averageperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outwt1.data)+(lookback if lookback > 0 else 0) , <double *>(outwt2.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_WAVETREND_Lookback(channelperiod, averageperiod, signalperiod)
            endidx = <int>length - begidx - 1
            outwt1 = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outwt2 = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outwt1.data)[i] = NaN
                    for i from 0 <= i < n_fill:
                        (<double*>outwt2.data)[i] = NaN
                retCode = lib.TA_WAVETREND( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , channelperiod , averageperiod , signalperiod , &outbegidx , &outnbelement , <double *>(outwt1.data)+(lookback if lookback > 0 else 0) , <double *>(outwt2.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_WAVETREND", retCode)
    return outwt1 , outwt2 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def WCLPRICE( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None ):
    """ WCLPRICE(high, low, close)

    Weighted Close Price (Price Transform)

    Inputs:
        prices: ['high', 'low', 'close']
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_WCLPRICE_Lookback()
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WCLPRICE( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_WCLPRICE_Lookback()
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WCLPRICE( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_WCLPRICE", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def WILLR( np.ndarray high not None , np.ndarray low not None , np.ndarray close not None , int timeperiod=-2**31 ):
    """ WILLR(high, low, close[, timeperiod=?])

    Williams' %R (Momentum Indicators)

    Inputs:
        prices: ['high', 'low', 'close']
    Parameters:
        timeperiod: 14
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    high = check_array(high)
    low = check_array(low)
    close = check_array(close)
    length = check_length3(high, low, close)
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0] and (<double*>(close.data))[0] == (<double*>(close.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_WILLR_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WILLR( 0 , endidx , <double *>(high.data) , <double *>(low.data) , <double *>(close.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx3(length, <double*>(high.data), <double*>(low.data), <double*>(close.data))
                lookback = begidx + lib.TA_WILLR_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WILLR( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , <double *>(close.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_WILLR", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def WMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ WMA(real[, timeperiod=?])

    Weighted Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_WMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_WMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_WMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_WMA", retCode)
    return outreal 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ZIGZAG( np.ndarray high not None , np.ndarray low not None , double sensitivity=5.0 , int mintrendlength=-2**31 ):
    """ ZIGZAG(high, low[, sensitivity=?, mintrendlength=?])

    Zig Zag (Overlap Studies)

    Inputs:
        prices: ['high', 'low']
    Parameters:
        sensitivity: 5.0
        mintrendlength: 1
    Outputs:
        zigzag
        trend
        pivotidx
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outzigzag
        np.ndarray outtrend
        np.ndarray outpivotidx
    high = check_array(high)
    low = check_array(low)
    length = check_length2(high, low)
    if length == 0:
        return make_double_array(0, 0), make_int_array(0, 0), make_int_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(high.data))[0] == (<double*>(high.data))[0] and (<double*>(low.data))[0] == (<double*>(low.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outzigzag = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrend = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outpivotidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ZIGZAG_Lookback(sensitivity, mintrendlength)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outzigzag.data)[i] = NaN
                    memset(<int*>outtrend.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outpivotidx.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_ZIGZAG( 0 , endidx , <double *>(high.data) , <double *>(low.data) , sensitivity , mintrendlength , &outbegidx , &outnbelement , <double *>(outzigzag.data)+(lookback if lookback > 0 else 0) , <int *>(outtrend.data)+(lookback if lookback > 0 else 0) , <int *>(outpivotidx.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx2(length, <double*>(high.data), <double*>(low.data))
                lookback = begidx + lib.TA_ZIGZAG_Lookback(sensitivity, mintrendlength)
            endidx = <int>length - begidx - 1
            outzigzag = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            outtrend = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            outpivotidx = PyArray_EMPTY(1, &length, np.NPY_INT32, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outzigzag.data)[i] = NaN
                    memset(<int*>outtrend.data, 0, <size_t>n_fill * sizeof(int))
                    memset(<int*>outpivotidx.data, 0, <size_t>n_fill * sizeof(int))
                retCode = lib.TA_ZIGZAG( 0 , endidx , <double *>(high.data)+begidx , <double *>(low.data)+begidx , sensitivity , mintrendlength , &outbegidx , &outnbelement , <double *>(outzigzag.data)+(lookback if lookback > 0 else 0) , <int *>(outtrend.data)+(lookback if lookback > 0 else 0) , <int *>(outpivotidx.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ZIGZAG", retCode)
    if begidx:
        outpivotidx_data = <int*>outpivotidx.data
        with nogil:
            for i from lookback <= i < length:
                outpivotidx_data[i] += begidx
    return outzigzag , outtrend , outpivotidx 

@wraparound(False)  # turn off relative indexing from end of lists
@boundscheck(False) # turn off bounds-checking for entire function
def ZLEMA( np.ndarray real not None , int timeperiod=-2**31 ):
    """ ZLEMA(real[, timeperiod=?])

    Zero-Lag Exponential Moving Average (Overlap Studies)

    Inputs:
        real: (any ndarray)
    Parameters:
        timeperiod: 30
    Outputs:
        real
    """
    cdef:
        np.npy_intp length, n_fill
        int begidx, endidx, lookback
        TA_RetCode retCode
        int outbegidx
        int outnbelement
        np.ndarray outreal
    real = check_array(real)
    length = real.shape[0]
    if length == 0:
        return make_double_array(0, 0)
    _ta_acquire_read()
    try:
        if (<double*>(real.data))[0] == (<double*>(real.data))[0]:
            begidx = 0
            endidx = <int>length - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                lookback = lib.TA_ZLEMA_Lookback(timeperiod)
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ZLEMA( 0 , endidx , <double *>(real.data) , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
        else:
            with nogil:
                begidx = check_begidx1(length, <double*>(real.data))
                lookback = begidx + lib.TA_ZLEMA_Lookback(timeperiod)
            endidx = <int>length - begidx - 1
            outreal = PyArray_EMPTY(1, &length, np.NPY_DOUBLE, np.NPY_ARRAY_DEFAULT)
            with nogil:
                if lookback > 0:
                    n_fill = lookback if lookback < length else length
                    for i from 0 <= i < n_fill:
                        (<double*>outreal.data)[i] = NaN
                retCode = lib.TA_ZLEMA( 0 , endidx , <double *>(real.data)+begidx , timeperiod , &outbegidx , &outnbelement , <double *>(outreal.data)+(lookback if lookback > 0 else 0) )
    finally:
        _ta_end_read()
    if retCode != 0:
        _ta_check_success("TA_ZLEMA", retCode)
    return outreal 

__TA_FUNCTION_NAMES__ = ["AC","ACCBANDS","ACOS","AD","ADD","ADOSC","ADR","ADX","ADXR","ALLIGATOR","ALMA","AO","APO","AROON","AROONOSC","ASI","ASIN","ATAN","ATR","AVGDEV","AVGPRICE","BBANDS","BBW","BETA","BOP","CCI","CDL2CROWS","CDL3BLACKCROWS","CDL3INSIDE","CDL3LINESTRIKE","CDL3OUTSIDE","CDL3STARSINSOUTH","CDL3WHITESOLDIERS","CDLABANDONEDBABY","CDLADVANCEBLOCK","CDLBELTHOLD","CDLBREAKAWAY","CDLCLOSINGMARUBOZU","CDLCONCEALBABYSWALL","CDLCOUNTERATTACK","CDLDARKCLOUDCOVER","CDLDOJI","CDLDOJISTAR","CDLDRAGONFLYDOJI","CDLENGULFING","CDLEVENINGDOJISTAR","CDLEVENINGSTAR","CDLGAPSIDESIDEWHITE","CDLGRAVESTONEDOJI","CDLHAMMER","CDLHANGINGMAN","CDLHARAMI","CDLHARAMICROSS","CDLHIGHWAVE","CDLHIKKAKE","CDLHIKKAKEMOD","CDLHOMINGPIGEON","CDLIDENTICAL3CROWS","CDLINNECK","CDLINVERTEDHAMMER","CDLKICKING","CDLKICKINGBYLENGTH","CDLLADDERBOTTOM","CDLLONGLEGGEDDOJI","CDLLONGLINE","CDLMARUBOZU","CDLMATCHINGLOW","CDLMATHOLD","CDLMORNINGDOJISTAR","CDLMORNINGSTAR","CDLONNECK","CDLPIERCING","CDLRICKSHAWMAN","CDLRISEFALL3METHODS","CDLSEPARATINGLINES","CDLSHOOTINGSTAR","CDLSHORTLINE","CDLSPINNINGTOP","CDLSTALLEDPATTERN","CDLSTICKSANDWICH","CDLTAKURI","CDLTASUKIGAP","CDLTHRUSTING","CDLTRISTAR","CDLUNIQUE3RIVER","CDLUPSIDEGAP2CROWS","CDLXSIDEGAP3METHODS","CE","CEIL","CG","CHOP","CHOPTR","CKSP","CMF","CMO","CMOU","COPPOCK","CORREL","COS","COSH","CPR","CRSI","CTI","CUMSUM","CVI","DEMA","DIV","DONCHIAN","DOSC","DPO","DX","EFI","EMA","EMV","ER","ERI","EXP","FISHER","FLOOR","FOSC","FRACTAL","FRAMA","GATOR","HA","HMA","HT_DCPERIOD","HT_DCPHASE","HT_PHASOR","HT_SINE","HT_TRENDLINE","HT_TRENDMODE","IBS","ICHIMOKU","IMI","KAMA","KC","KDJ","KST","KSTEXT","KURTOSIS","KVO","LINEARREG","LINEARREG_ANGLE","LINEARREG_INTERCEPT","LINEARREG_SLOPE","LN","LOG10","MA","MACD","MACDEXT","MACDFIX","MACDV","MAENV","MAMA","MARKETFI","MASSI","MAVP","MAX","MAXINDEX","MCGD","MEDIAN","MEDPRICE","MFI","MIDPOINT","MIDPRICE","MIN","MININDEX","MINMAX","MINMAXINDEX","MINUS_DI","MINUS_DM","MOM","MULT","NATR","NVI","OBV","PERCENTB","PERCENTILE","PERCENTRANK","PLUS_DI","PLUS_DM","PPO","PSO","PSY","PVI","PVO","PVT","QSTICK","RMA","ROC","ROCP","ROCR","ROCR100","ROGERSSATCHELL","RSI","RVI","RVIR","RVOL","SAR","SAREXT","SHARPE","SI","SIN","SINH","SKEW","SMA","SMI","SORTINO","SQRT","SQZMOM","SSF","STC","STDDEV","STOCH","STOCHF","STOCHRSI","SUB","SUM","SUPERTREND","SWAK_2PHP","SWAK_BP","SWAK_BUTTER","SWAK_GAUSS","SWAK_HP","T3","TAN","TANH","TEMA","TRANGE","TRIMA","TRIX","TSF","TSI","TYPPRICE","ULCER","ULCER_ROLL","ULTOSC","VAR","VHF","VIDYA","VORTEX","VWAP","VWMA","WAD","WAVETREND","WCLPRICE","WILLR","WMA","ZIGZAG","ZLEMA"]
