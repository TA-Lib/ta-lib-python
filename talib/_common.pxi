import warnings
from libc.stdint cimport uintptr_t

cimport _ta_lib as lib
from _ta_lib cimport TA_RetCode, TA_FuncUnstId

__ta_version__ = lib.TA_GetVersionString()

# Pack lifecycle and reader/stream exclusion state into a single lock-free word:
#   bit 0:     TA-Lib C library initialized
#   bit 1:     exclusive settings/lifecycle write in progress
#   bits 2..:  active reader calls + live stream handles
# Independent readers execute concurrently without acquiring a mutex; a settings
# change fails immediately rather than waiting for a reader (which could itself
# be invoking the setter from an allocation callback) or a live stream.
cdef extern from *:
    """
    #include <stdint.h>
    #define _TA_STATE_INIT  ((uintptr_t)1)
    #define _TA_STATE_WRITE ((uintptr_t)2)
    #define _TA_STATE_COUNT ((uintptr_t)4)

    #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__) && !defined(__cplusplus)
    #include <stdatomic.h>
    typedef _Atomic uintptr_t _ta_state_word;
    static CYTHON_INLINE uintptr_t _ta_state_load_relaxed(_ta_state_word *p) {
        return atomic_load_explicit(p, memory_order_relaxed);
    }
    static CYTHON_INLINE int _ta_state_cas_acq(_ta_state_word *p, uintptr_t *expected, uintptr_t desired) {
        return atomic_compare_exchange_weak_explicit(p, expected, desired, memory_order_acquire, memory_order_relaxed);
    }
    static CYTHON_INLINE void _ta_state_add_acq(_ta_state_word *p, uintptr_t v) {
        atomic_fetch_add_explicit(p, v, memory_order_acquire);
    }
    static CYTHON_INLINE void _ta_state_sub_rel(_ta_state_word *p, uintptr_t v) {
        atomic_fetch_sub_explicit(p, v, memory_order_release);
    }
    static CYTHON_INLINE void _ta_state_or_rel(_ta_state_word *p, uintptr_t v) {
        atomic_fetch_or_explicit(p, v, memory_order_release);
    }
    static CYTHON_INLINE void _ta_state_and_rel(_ta_state_word *p, uintptr_t v) {
        atomic_fetch_and_explicit(p, v, memory_order_release);
    }
    #elif defined(__GNUC__) || defined(__clang__)
    typedef uintptr_t _ta_state_word;
    static CYTHON_INLINE uintptr_t _ta_state_load_relaxed(_ta_state_word *p) {
        return __atomic_load_n(p, __ATOMIC_RELAXED);
    }
    static CYTHON_INLINE int _ta_state_cas_acq(_ta_state_word *p, uintptr_t *expected, uintptr_t desired) {
        return __atomic_compare_exchange_n(p, expected, desired, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
    }
    static CYTHON_INLINE void _ta_state_add_acq(_ta_state_word *p, uintptr_t v) {
        __atomic_fetch_add(p, v, __ATOMIC_ACQUIRE);
    }
    static CYTHON_INLINE void _ta_state_sub_rel(_ta_state_word *p, uintptr_t v) {
        __atomic_fetch_sub(p, v, __ATOMIC_RELEASE);
    }
    static CYTHON_INLINE void _ta_state_or_rel(_ta_state_word *p, uintptr_t v) {
        __atomic_fetch_or(p, v, __ATOMIC_RELEASE);
    }
    static CYTHON_INLINE void _ta_state_and_rel(_ta_state_word *p, uintptr_t v) {
        __atomic_fetch_and(p, v, __ATOMIC_RELEASE);
    }
    #elif defined(_MSC_VER)
    #include <intrin.h>
    typedef uintptr_t _ta_state_word;
    static CYTHON_INLINE uintptr_t _ta_state_load_relaxed(_ta_state_word *p) {
    #if defined(_M_X64) || defined(_M_ARM64)
        return (uintptr_t)__iso_volatile_load64((const volatile __int64 *)p);
    #elif defined(_M_ARM)
        return (uintptr_t)__iso_volatile_load32((const volatile __int32 *)p);
    #else
        return *(volatile uintptr_t *)p;
    #endif
    }
    static CYTHON_INLINE int _ta_state_cas_acq(_ta_state_word *p, uintptr_t *expected, uintptr_t desired) {
    #if defined(_M_X64) || defined(_M_ARM64)
        __int64 prev = _InterlockedCompareExchange64((volatile __int64 *)p, (__int64)desired, (__int64)*expected);
        if ((uintptr_t)prev == *expected) return 1;
        *expected = (uintptr_t)prev;
        return 0;
    #else
        long prev = _InterlockedCompareExchange((volatile long *)p, (long)desired, (long)*expected);
        if ((uintptr_t)prev == *expected) return 1;
        *expected = (uintptr_t)prev;
        return 0;
    #endif
    }
    static CYTHON_INLINE void _ta_state_add_acq(_ta_state_word *p, uintptr_t v) {
    #if defined(_M_X64) || defined(_M_ARM64)
        _InterlockedExchangeAdd64((volatile __int64 *)p, (__int64)v);
    #else
        _InterlockedExchangeAdd((volatile long *)p, (long)v);
    #endif
    }
    static CYTHON_INLINE void _ta_state_sub_rel(_ta_state_word *p, uintptr_t v) {
    #if defined(_M_X64) || defined(_M_ARM64)
        _InterlockedExchangeAdd64((volatile __int64 *)p, -(__int64)v);
    #else
        _InterlockedExchangeAdd((volatile long *)p, -(long)v);
    #endif
    }
    static CYTHON_INLINE void _ta_state_or_rel(_ta_state_word *p, uintptr_t v) {
    #if defined(_M_X64) || defined(_M_ARM64)
        _InterlockedOr64((volatile __int64 *)p, (__int64)v);
    #else
        _InterlockedOr((volatile long *)p, (long)v);
    #endif
    }
    static CYTHON_INLINE void _ta_state_and_rel(_ta_state_word *p, uintptr_t v) {
    #if defined(_M_X64) || defined(_M_ARM64)
        _InterlockedAnd64((volatile __int64 *)p, (__int64)v);
    #else
        _InterlockedAnd((volatile long *)p, (long)v);
    #endif
    }
    #endif
    """
    ctypedef uintptr_t _ta_state_word
    enum:
        _TA_STATE_INIT
        _TA_STATE_WRITE
        _TA_STATE_COUNT
    uintptr_t _ta_state_load_relaxed(_ta_state_word *p) noexcept nogil
    int _ta_state_cas_acq(_ta_state_word *p, uintptr_t *expected, uintptr_t desired) noexcept nogil
    void _ta_state_add_acq(_ta_state_word *p, uintptr_t v) noexcept nogil
    void _ta_state_sub_rel(_ta_state_word *p, uintptr_t v) noexcept nogil
    void _ta_state_or_rel(_ta_state_word *p, uintptr_t v) noexcept nogil
    void _ta_state_and_rel(_ta_state_word *p, uintptr_t v) noexcept nogil

cdef _ta_state_word _ta_state = 0

cdef bint _ta_begin_read() noexcept nogil:
    cdef uintptr_t s = _ta_state_load_relaxed(&_ta_state)
    while (s & (_TA_STATE_INIT | _TA_STATE_WRITE)) == _TA_STATE_INIT:
        if _ta_state_cas_acq(&_ta_state, &s, s + _TA_STATE_COUNT):
            return True
    return False

cdef void _ta_end_read() noexcept nogil:
    _ta_state_sub_rel(&_ta_state, _TA_STATE_COUNT)

cdef bint _ta_begin_write() noexcept nogil:
    cdef uintptr_t s = _ta_state_load_relaxed(&_ta_state)
    while True:
        if (s & _TA_STATE_WRITE) or (s >> 2):
            return False
        if _ta_state_cas_acq(&_ta_state, &s, s | _TA_STATE_WRITE):
            return True

cdef void _ta_end_write() noexcept nogil:
    _ta_state_and_rel(&_ta_state, ~<uintptr_t>_TA_STATE_WRITE)

cdef void _ta_stream_registered() noexcept nogil:
    _ta_state_add_acq(&_ta_state, _TA_STATE_COUNT)

cdef void _ta_stream_closed() noexcept nogil:
    _ta_state_sub_rel(&_ta_state, _TA_STATE_COUNT)

cdef void _ta_acquire_read() except *:
    if not _ta_begin_read():
        raise RuntimeError("TA-Lib is not initialized or a settings change is in progress")

cdef class _TA_ReadLease:
    def __enter__(self):
        _ta_acquire_read()

    def __exit__(self, *args):
        _ta_end_read()

cdef class _TA_WriteLease:
    def __enter__(self):
        if not _ta_begin_write():
            raise RuntimeError("cannot change TA-Lib settings or lifecycle while calls or streams are active")

    def __exit__(self, *args):
        _ta_end_write()


class InsufficientHistory(Exception):
    """Not enough history to open a stream (TA_INSUFFICIENT_HISTORY).

    Recoverable: collect more bars and try again."""


cpdef _ta_check_success(str function_name, TA_RetCode ret_code):
    if ret_code == 0:
        return True
    elif ret_code == 1:
        description = 'Library Not Initialized (TA_LIB_NOT_INITIALIZE)'
    elif ret_code == 2:
        description = 'Bad Parameter (TA_BAD_PARAM)'
    elif ret_code == 3:
        description = 'Allocation Error (TA_ALLOC_ERR)'
    elif ret_code == 4:
        description = 'Group Not Found (TA_GROUP_NOT_FOUND)'
    elif ret_code == 5:
        description = 'Function Not Found (TA_FUNC_NOT_FOUND)'
    elif ret_code == 6:
        description = 'Invalid Handle (TA_INVALID_HANDLE)'
    elif ret_code == 7:
        description = 'Invalid Parameter Holder (TA_INVALID_PARAM_HOLDER)'
    elif ret_code == 8:
        description = 'Invalid Parameter Holder Type (TA_INVALID_PARAM_HOLDER_TYPE)'
    elif ret_code == 9:
        description = 'Invalid Parameter Function (TA_INVALID_PARAM_FUNCTION)'
    elif ret_code == 10:
        description = 'Input Not All Initialized (TA_INPUT_NOT_ALL_INITIALIZE)'
    elif ret_code == 11:
        description = 'Output Not All Initialized (TA_OUTPUT_NOT_ALL_INITIALIZE)'
    elif ret_code == 12:
        description = 'Out-of-Range Start Index (TA_OUT_OF_RANGE_START_INDEX)'
    elif ret_code == 13:
        description = 'Out-of-Range End Index (TA_OUT_OF_RANGE_END_INDEX)'
    elif ret_code == 14:
        description = 'Invalid List Type (TA_INVALID_LIST_TYPE)'
    elif ret_code == 15:
        description = 'Bad Object (TA_BAD_OBJECT)'
    elif ret_code == 16:
        description = 'Not Supported (TA_NOT_SUPPORTED)'
    elif ret_code == 17:
        description = 'Insufficient History (TA_INSUFFICIENT_HISTORY)'
    elif ret_code == 5000:
        description = 'Internal Error (TA_INTERNAL_ERROR)'
    elif ret_code == 65535:
        description = 'Unknown Error (TA_UNKNOWN_ERR)'
    else:
        description = 'Unknown Error'
    error = InsufficientHistory if ret_code == 17 else Exception
    raise error('%s function failed with error code %s: %s' % (
        function_name, ret_code, description))

def _ta_initialize():
    cdef TA_RetCode ret_code
    with _TA_WriteLease():
        if not (_ta_state_load_relaxed(&_ta_state) & _TA_STATE_INIT):
            with nogil:
                ret_code = lib.TA_Initialize()
            _ta_check_success('TA_Initialize', ret_code)
            _ta_state_or_rel(&_ta_state, _TA_STATE_INIT)

def _ta_shutdown(bint at_exit=False):
    cdef TA_RetCode ret_code
    cdef bint acquired
    acquired = _ta_begin_write()
    if not acquired:
        if at_exit:
            # Workers and module globals may still own handles at interpreter
            # exit. Leave the C library intact for their finalizers.
            return
        raise RuntimeError("cannot shut down TA-Lib while calls or streams are active")
    try:
        if _ta_state_load_relaxed(&_ta_state) & _TA_STATE_INIT:
            with nogil:
                ret_code = lib.TA_Shutdown()
            _ta_check_success('TA_Shutdown', ret_code)
            _ta_state_and_rel(&_ta_state, ~<uintptr_t>_TA_STATE_INIT)
    finally:
        _ta_end_write()

class MA_Type(object):
    SMA, EMA, WMA, DEMA, TEMA, TRIMA, KAMA, MAMA, T3, HMA, DISABLED, DEFAULT, \
        ZLEMA, RMA, VIDYA, ALMA, SSF = range(17)

    def __init__(self):
        self._lookup = {
            MA_Type.SMA: 'Simple Moving Average',
            MA_Type.EMA: 'Exponential Moving Average',
            MA_Type.WMA: 'Weighted Moving Average',
            MA_Type.DEMA: 'Double Exponential Moving Average',
            MA_Type.TEMA: 'Triple Exponential Moving Average',
            MA_Type.TRIMA: 'Triangular Moving Average',
            MA_Type.KAMA: 'Kaufman Adaptive Moving Average',
            MA_Type.MAMA: 'MESA Adaptive Moving Average',
            MA_Type.T3: 'Triple Generalized Double Exponential Moving Average',
            MA_Type.HMA: 'Hull Moving Average',
            MA_Type.DISABLED: 'No Moving Average (identity)',
            MA_Type.DEFAULT: "The Function's Own Default Moving Average",
            MA_Type.ZLEMA: 'Zero-Lag Exponential Moving Average',
            MA_Type.RMA: "Wilder's Smoothed Moving Average",
            MA_Type.VIDYA: 'Variable Index Dynamic Average',
            MA_Type.ALMA: 'Arnaud Legoux Moving Average',
            MA_Type.SSF: 'Ehlers SuperSmoother Filter',
            }

    def __getitem__(self, type_):
        return self._lookup[type_]

MA_Type = MA_Type()

# Take every id straight from the C header instead of hardcoding a list.
# Cython resolves each `lib.TA_FUNC_UNST_*` at build time from the ta_defs.h
# it compiles against, so the numbers always match the TA-Lib C it links.
_ta_func_unst_ids = {
    # Not sourced from the header: TA_FUNC_UNST_NONE does not exist in newer
    # ta-lib releases, and -1 is a Python-side sentinel anyway.
    'NONE': -1,
    'ADX': lib.TA_FUNC_UNST_ADX,
    'ATR': lib.TA_FUNC_UNST_ATR,
    'CMO': lib.TA_FUNC_UNST_CMO,
    'DX': lib.TA_FUNC_UNST_DX,
    'EMA': lib.TA_FUNC_UNST_EMA,
    'HT_DCPERIOD': lib.TA_FUNC_UNST_HT_DCPERIOD,
    'HT_DCPHASE': lib.TA_FUNC_UNST_HT_DCPHASE,
    'HT_PHASOR': lib.TA_FUNC_UNST_HT_PHASOR,
    'HT_SINE': lib.TA_FUNC_UNST_HT_SINE,
    'HT_TRENDLINE': lib.TA_FUNC_UNST_HT_TRENDLINE,
    'HT_TRENDMODE': lib.TA_FUNC_UNST_HT_TRENDMODE,
    'KAMA': lib.TA_FUNC_UNST_KAMA,
    'MAMA': lib.TA_FUNC_UNST_MAMA,
    'MINUS_DI': lib.TA_FUNC_UNST_MINUS_DI,
    'MINUS_DM': lib.TA_FUNC_UNST_MINUS_DM,
    'NATR': lib.TA_FUNC_UNST_NATR,
    'PLUS_DI': lib.TA_FUNC_UNST_PLUS_DI,
    'PLUS_DM': lib.TA_FUNC_UNST_PLUS_DM,
    'RSI': lib.TA_FUNC_UNST_RSI,
    'T3': lib.TA_FUNC_UNST_T3,
    'RMA': lib.TA_FUNC_UNST_RMA,
    'HA': lib.TA_FUNC_UNST_HA,
    'RVI': lib.TA_FUNC_UNST_RVI,
    'FRAMA': lib.TA_FUNC_UNST_FRAMA,
    'MCGD': lib.TA_FUNC_UNST_MCGD,
    'VIDYA': lib.TA_FUNC_UNST_VIDYA,
    'STC': lib.TA_FUNC_UNST_STC,
    'SWAK_GAUSS': lib.TA_FUNC_UNST_SWAK_GAUSS,
    'SWAK_BUTTER': lib.TA_FUNC_UNST_SWAK_BUTTER,
    'SWAK_HP': lib.TA_FUNC_UNST_SWAK_HP,
    'SWAK_2PHP': lib.TA_FUNC_UNST_SWAK_2PHP,
    'SWAK_BP': lib.TA_FUNC_UNST_SWAK_BP,
    'FISHER': lib.TA_FUNC_UNST_FISHER,
    'SSF': lib.TA_FUNC_UNST_SSF,
    'ALL': lib.TA_FUNC_UNST_ALL,
}

# Still accepted so existing code keeps running, but they are no longer knobs
# in TA-Lib C: their enumerators are now TA_FUNC_UNST_UNUSED_*.  They are not
# aliased to their inner indicator on purpose -- turning a long-standing no-op
# into a call that changes ADX or RSI for every other function would be a
# worse surprise than doing nothing.
_ta_func_unst_retired = {
    'ADXR': "ADXR has no unstable period of its own; it follows the inner ADX. Set 'ADX' instead.",
    'MFI': "MFI's unstable period was retired in TA-Lib C.",
    'STOCHRSI': "STOCHRSI has no unstable period of its own; it follows the inner RSI. Set 'RSI' instead.",
}

UNSTABLE_AUTO_PREC_4 = lib.TA_UNSTABLE_AUTO_PREC_4
UNSTABLE_AUTO_PREC_8 = lib.TA_UNSTABLE_AUTO_PREC_8

def _ta_func_unst_id(name):
    if name in _ta_func_unst_retired:
        warnings.warn(
            "unstable period '%s' is deprecated and has no effect: %s" % (
                name, _ta_func_unst_retired[name]),
            DeprecationWarning, stacklevel=3)
        return None
    return _ta_func_unst_ids[name]

def _ta_set_unstable_period(name, period):
    cdef TA_RetCode ret_code
    cdef TA_FuncUnstId id
    cdef unsigned int c_period
    unst_id = _ta_func_unst_id(name)
    if unst_id is None:
        return
    id = unst_id
    c_period = period
    with _TA_WriteLease():
        with nogil:
            ret_code = lib.TA_SetUnstablePeriod(id, c_period)
    _ta_check_success('TA_SetUnstablePeriod', ret_code)

def _ta_get_unstable_period(name):
    cdef unsigned int period
    cdef TA_FuncUnstId id
    unst_id = _ta_func_unst_id(name)
    if unst_id is None:
        return 0
    id = unst_id
    with _TA_ReadLease():
        with nogil:
            period = lib.TA_GetUnstablePeriod(id)
    return period

def _ta_set_compatibility(value):
    cdef TA_RetCode ret_code
    cdef int c_value = value
    with _TA_WriteLease():
        with nogil:
            ret_code = lib.TA_SetCompatibility(c_value)
    _ta_check_success('TA_SetCompatibility', ret_code)

def _ta_get_runtime_info(key):
    cdef TA_RetCode ret_code
    cdef int value = 0
    cdef bytes c_key = key.encode('ascii')
    cdef const char *k = c_key
    with _TA_ReadLease():
        with nogil:
            ret_code = lib.TA_GetRuntimeInfo(k, &value)
    _ta_check_success('TA_GetRuntimeInfo', ret_code)
    return value

def _ta_get_compatibility():
    cdef int value
    with _TA_ReadLease():
        with nogil:
            value = lib.TA_GetCompatibility()
    return value

class CandleSettingType(object):
    BodyLong, BodyVeryLong, BodyShort, BodyDoji, ShadowLong, ShadowVeryLong, \
    ShadowShort, ShadowVeryShort, Near, Far, Equal, AllCandleSettings = \
    range(12)

CandleSettingType = CandleSettingType()

class RangeType(object):
    RealBody, HighLow, Shadows = range(3)

RangeType = RangeType()

def _ta_set_candle_settings(int settingtype, int rangetype, int avgperiod, double factor):
    cdef TA_RetCode ret_code
    with _TA_WriteLease():
        with nogil:
            ret_code = lib.TA_SetCandleSettings(settingtype, rangetype, avgperiod, factor)
    _ta_check_success('TA_SetCandleSettings', ret_code)

def _ta_restore_candle_default_settings(int settingtype):
    cdef TA_RetCode ret_code
    with _TA_WriteLease():
        with nogil:
            ret_code = lib.TA_RestoreCandleDefaultSettings(settingtype)
    _ta_check_success('TA_RestoreCandleDefaultSettings', ret_code)
