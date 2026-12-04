import numpy as np
from enum import Enum
from typing import Tuple
from numpy.typing import NDArray

class MA_Type(Enum):
    SMA = 0
    EMA = 1
    WMA = 2
    DEMA = 3
    TEMA = 4
    TRIMA = 5
    KAMA = 6
    MAMA = 7
    T3 = 8
    HMA = 9
    DISABLED = 10
    DEFAULT = 11
    ZLEMA = 12
    RMA = 13
    VIDYA = 14
    ALMA = 15
    SSF = 16

UNSTABLE_AUTO_PREC_4: int
UNSTABLE_AUTO_PREC_8: int

#Overlap Studies Functions

def BBANDS(
        real: NDArray[np.float64],  
        timeperiod: int= 20, 
        nbdevup: float= 2, 
        nbdevdn: float= 2, 
        matype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def DEMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def DONCHIAN(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 20
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def EMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def HMA(
        real: NDArray[np.float64], 
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def HT_TRENDLINE(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def KAMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def KC(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 20,
        atrperiod: int= 10,
        nbdev: float= 2.0
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MA(
        real: NDArray[np.float64], 
        timeperiod: int= 30,
        matype: MA_Type = MA_Type.SMA
        )-> NDArray[np.float64]: ...

def MAMA(
        real: NDArray[np.float64], 
        fastlimit: float= 0, 
        slowlimit: float= 0
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def MAVP(
        real: NDArray[np.float64], 
        periods: float, 
        minperiod: int= 2, 
        maxperiod: int= 30, 
        matype: MA_Type = MA_Type.SMA
        )-> NDArray[np.float64]: ...

def MIDPOINT(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def MIDPRICE(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def RMA(
        real: NDArray[np.float64],
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def SAR(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        acceleration: float= 0, 
        maximum: float= 0
        )-> NDArray[np.float64]: ...

def SAREXT(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        startvalue: float= 0, 
        offsetonreverse: float= 0, 
        accelerationinitlong: float= 0, 
        accelerationlong: float= 0, 
        accelerationmaxlong: float= 0, 
        accelerationinitshort: float= 0, 
        accelerationshort: float= 0, 
        accelerationmaxshort: float= 0
        )-> NDArray[np.float64]: ...

def SMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def SUPERTREND(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 10,
        multiplier: float= 3.0
        )-> Tuple[NDArray[np.float64], NDArray[np.int32]]: ...

def T3(
        real: NDArray[np.float64], 
        timeperiod: int= 5, 
        vfactor: float= 0
        )-> NDArray[np.float64]: ...

def TEMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def TRIMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def VWMA(
        real: NDArray[np.float64], 
        volume: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def WMA(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def ZLEMA(
        real: NDArray[np.float64],
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def ALMA(
        real: NDArray[np.float64],
        timeperiod: int= 9,
        sigma: float= 6.0,
        offset: float= 0.85
        )-> NDArray[np.float64]: ...

def CKSP(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 10,
        multiplier: float= 1.0,
        stopperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def FRAMA(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 16
        )-> NDArray[np.float64]: ...

def ICHIMOKU(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        tenkanperiod: int= 9,
        kijunperiod: int= 26,
        senkoubperiod: int= 52
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MCGD(
        real: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def SWAK_BUTTER(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def SWAK_GAUSS(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def VIDYA(
        real: NDArray[np.float64],
        timeperiod: int= 12,
        cmoperiod: int= 9
        )-> NDArray[np.float64]: ...

def ZIGZAG(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        sensitivity: float= 5.0,
        mintrendlength: int= 1
        )-> Tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]: ...

def ALLIGATOR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        jawperiod: int= 13,
        jawshift: int= 8,
        teethperiod: int= 8,
        teethshift: int= 5,
        lipsperiod: int= 5,
        lipsshift: int= 3
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def CE(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 22,
        multiplier: float= 3.0
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def CPR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64]
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MAENV(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        percentup: float= 10.0,
        percentdn: float= 10.0,
        matype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def SSF(
        real: NDArray[np.float64],
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

#Momentum Indicator Functions

def AC(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        fastperiod: int= 5,
        slowperiod: int= 34,
        signalperiod: int= 5
        )-> NDArray[np.float64]: ...

def ADX(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def ADXR(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def AO(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        fastperiod: int= 5,
        slowperiod: int= 34
        )-> NDArray[np.float64]: ...

def APO(
        real: NDArray[np.float64], 
        fastperiod: int= 12, 
        slowperiod: int= 26, 
        matype: MA_Type = MA_Type.EMA
        )-> NDArray[np.float64]: ...

def AROON(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        timeperiod: int= 14
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def AROONOSC(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def BOP(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def CCI(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def CMO(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def CMOU(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def COPPOCK(
        real: NDArray[np.float64],
        wmaperiod: int= 10,
        roc1period: int= 11,
        roc2period: int= 14
        )-> NDArray[np.float64]: ...

def DPO(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def DX(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def ER(
        real: NDArray[np.float64],
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def ERI(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 13
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def FOSC(
        real: NDArray[np.float64],
        timeperiod: int= 5
        )-> NDArray[np.float64]: ...

def FRACTAL(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        leftbars: int= 2,
        rightbars: int= 2
        )-> Tuple[NDArray[np.int32], NDArray[np.int32]]: ...

def KDJ(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        fastk_period: int= 9,
        slowk_period: int= 3,
        slowk_matype: MA_Type = MA_Type.RMA,
        slowd_period: int= 3,
        slowd_matype: MA_Type = MA_Type.RMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MACD(
        real: NDArray[np.float64], 
        fastperiod: int= 12, 
        slowperiod: int= 26, 
        signalperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MACDEXT(
        real: NDArray[np.float64], 
        fastperiod: int= 12, 
        fastmatype: MA_Type = MA_Type.SMA, 
        slowperiod: int= 26, 
        slowmatype: MA_Type = MA_Type.SMA, 
        signalperiod: int= 9, 
        signalmatype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MACDFIX(
        real: NDArray[np.float64], 
        signalperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MFI(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        volume: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def MINUS_DI(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def MINUS_DM(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def MOM(
        real: NDArray[np.float64], 
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def PLUS_DI(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def PLUS_DM(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def PPO(
        real: NDArray[np.float64], 
        fastperiod: int= 12, 
        slowperiod: int= 26, 
        matype: MA_Type = MA_Type.EMA
        )-> NDArray[np.float64]: ...

def QSTICK(
        open: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def ROC(
        real: NDArray[np.float64], 
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def ROCP(
        real: NDArray[np.float64], 
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def ROCR(
        real: NDArray[np.float64], 
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def ROCR100(
        real: NDArray[np.float64], 
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def RSI(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def SMI(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 13,
        fastperiod: int= 2,
        slowperiod: int= 25,
        signalperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def STOCH(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        fastk_period: int= 5, 
        slowk_period: int= 3, 
        slowk_matype: MA_Type = MA_Type.SMA, 
        slowd_period: int= 3, 
        slowd_matype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def STOCHF(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        fastk_period: int= 5, 
        fastd_period: int= 3, 
        fastd_matype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def STOCHRSI(
        real: NDArray[np.float64], 
        timeperiod: int= 14, 
        fastk_period: int= 5, 
        fastd_period: int= 3, 
        fastd_matype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def TRIX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def TSI(
        real: NDArray[np.float64],
        firstperiod: int= 25,
        secondperiod: int= 13
        )-> NDArray[np.float64]: ...

def ULTOSC(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod1: int= 7, 
        timeperiod2: int= 14, 
        timeperiod3: int= 28
        )-> NDArray[np.float64]: ...

def VHF(
        real: NDArray[np.float64],
        timeperiod: int= 28
        )-> NDArray[np.float64]: ...

def VORTEX(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 14
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def WAD(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def WILLR(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def ASI(
        open: NDArray[np.float64],
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        limitmove: float= 3.0
        )-> NDArray[np.float64]: ...

def CG(
        real: NDArray[np.float64],
        timeperiod: int= 10
        )-> NDArray[np.float64]: ...

def CHOP(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def CHOPTR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def CRSI(
        real: NDArray[np.float64],
        timeperiod: int= 3,
        streakperiod: int= 2,
        rankperiod: int= 100
        )-> NDArray[np.float64]: ...

def CTI(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def DOSC(
        real: NDArray[np.float64],
        timeperiod: int= 14,
        firstperiod: int= 5,
        secondperiod: int= 3,
        signalperiod: int= 9
        )-> NDArray[np.float64]: ...

def FISHER(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 10
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def IBS(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def KST(
        real: NDArray[np.float64],
        roc1period: int= 10,
        roc2period: int= 15,
        roc3period: int= 20,
        roc4period: int= 30,
        sma1period: int= 10,
        sma2period: int= 10,
        sma3period: int= 10,
        sma4period: int= 15,
        signalperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def KSTEXT(
        real: NDArray[np.float64],
        roc1period: int= 10,
        roc2period: int= 15,
        roc3period: int= 20,
        roc4period: int= 30,
        ma1period: int= 10,
        ma2period: int= 10,
        ma3period: int= 10,
        ma4period: int= 15,
        signalperiod: int= 9,
        rocmatype: MA_Type = MA_Type.SMA,
        signalmatype: MA_Type = MA_Type.SMA
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def PSO(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        fastk_period: int= 8,
        emaperiod: int= 5
        )-> NDArray[np.float64]: ...

def SI(
        open: NDArray[np.float64],
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        limitmove: float= 3.0
        )-> NDArray[np.float64]: ...

def SQZMOM(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        bbperiod: int= 20,
        nbdev: float= 2.0,
        kcperiod: int= 20,
        factorwide: float= 2.0,
        factornormal: float= 1.5,
        factornarrow: float= 1.0
        )-> Tuple[NDArray[np.float64], NDArray[np.int32]]: ...

def STC(
        real: NDArray[np.float64],
        fastperiod: int= 23,
        slowperiod: int= 50,
        cycleperiod: int= 10
        )-> NDArray[np.float64]: ...

def WAVETREND(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        channelperiod: int= 10,
        averageperiod: int= 21,
        signalperiod: int= 4
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def GATOR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        jawperiod: int= 13,
        jawshift: int= 8,
        teethperiod: int= 8,
        teethshift: int= 5,
        lipsperiod: int= 5,
        lipsshift: int= 3
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def MACDV(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        fastperiod: int= 12,
        slowperiod: int= 26,
        signalperiod: int= 9
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def PSY(
        real: NDArray[np.float64],
        timeperiod: int= 12
        )-> NDArray[np.float64]: ...

#Volume Indicator Functions

def AD(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def ADOSC(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        volume: NDArray[np.float64], 
        fastperiod: int= 3, 
        slowperiod: int= 10
        )-> NDArray[np.float64]: ...

def CMF(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        volume: NDArray[np.float64], 
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def EFI(
        close: NDArray[np.float64],
        volume: NDArray[np.float64],
        timeperiod: int= 13
        )-> NDArray[np.float64]: ...

def MARKETFI(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def NVI(
        close: NDArray[np.float64], 
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def OBV(
        close: NDArray[np.float64], 
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def PVI(
        close: NDArray[np.float64], 
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def PVO(
        volume: NDArray[np.float64], 
        fastperiod: int= 12, 
        slowperiod: int= 26, 
        matype: int= 1
        )-> NDArray[np.float64]: ...

def PVT(
        close: NDArray[np.float64],
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def RVOL(
        volume: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def VWAP(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        volume: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def EMV(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        volume: NDArray[np.float64],
        timeperiod: int= 14,
        volumedivisor: float= 10000.0
        )-> NDArray[np.float64]: ...

def KVO(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        volume: NDArray[np.float64],
        fastperiod: int= 34,
        slowperiod: int= 55,
        signalperiod: int= 13
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

#Volatility Indicator Functions

def ADR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def ATR(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def CVI(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 10,
        rocperiod: int= 10
        )-> NDArray[np.float64]: ...

def MASSI(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        fastperiod: int= 9,
        slowperiod: int= 25
        )-> NDArray[np.float64]: ...

def NATR(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def RVI(
        real: NDArray[np.float64],
        timeperiod: int= 14,
        stddevperiod: int= 10
        )-> NDArray[np.float64]: ...

def TRANGE(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def BBW(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        nbdevup: float= 2.0,
        nbdevdn: float= 2.0,
        matype: MA_Type = MA_Type.SMA
        )-> NDArray[np.float64]: ...

def PERCENTB(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        nbdevup: float= 2.0,
        nbdevdn: float= 2.0,
        matype: MA_Type = MA_Type.SMA
        )-> NDArray[np.float64]: ...

def ROGERSSATCHELL(
        open: NDArray[np.float64],
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 10,
        annualization: float= 252.0
        )-> NDArray[np.float64]: ...

def RVIR(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        timeperiod: int= 14,
        stddevperiod: int= 10
        )-> NDArray[np.float64]: ...

def ULCER(
        real: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def ULCER_ROLL(
        real: NDArray[np.float64],
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

# Price Transform Functions

def AVGPRICE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def HA(
        open: NDArray[np.float64],
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64]
        )-> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def MEDPRICE(
        high: NDArray[np.float64], 
        low: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def TYPPRICE(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def WCLPRICE(
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

# Cycle Indicator Functions

def HT_DCPERIOD(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def HT_DCPHASE(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def HT_PHASOR(real: NDArray[np.float64])-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def HT_SINE(real: NDArray[np.float64])-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def HT_TRENDMODE(real: NDArray[np.float64])-> Tuple[NDArray[np.float64], NDArray[np.int32]]: ...

def SWAK_2PHP(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def SWAK_BP(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        delta: float= 0.1
        )-> NDArray[np.float64]: ...

def SWAK_HP(
        real: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

#Pattern Recognition Functions

def CDL2CROWS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3BLACKCROWS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3INSIDE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3LINESTRIKE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3OUTSIDE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3STARSINSOUTH(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDL3WHITESOLDIERS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLABANDONEDBABY(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLADVANCEBLOCK(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLBELTHOLD(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLBREAKAWAY(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLCLOSINGMARUBOZU(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLCONCEALBABYSWALL(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLCOUNTERATTACK(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLDARKCLOUDCOVER(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLDOJI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLDOJISTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLDRAGONFLYDOJI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLENGULFING(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLEVENINGDOJISTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLEVENINGSTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLGAPSIDESIDEWHITE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLGRAVESTONEDOJI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHAMMER(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHANGINGMAN(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHARAMI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHARAMICROSS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHIGHWAVE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHIKKAKE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHIKKAKEMOD(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLHOMINGPIGEON(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLIDENTICAL3CROWS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLINNECK(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLINVERTEDHAMMER(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLKICKING(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLKICKINGBYLENGTH(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLLADDERBOTTOM(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLLONGLEGGEDDOJI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLLONGLINE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLMARUBOZU(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLMATCHINGLOW(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLMATHOLD(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLMORNINGDOJISTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLMORNINGSTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64],
        penetration: float= 0
        )-> NDArray[np.int32]: ...

def CDLONNECK(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLPIERCING(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLRICKSHAWMAN(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLRISEFALL3METHODS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSEPARATINGLINES(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSHOOTINGSTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSHORTLINE(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSPINNINGTOP(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSTALLEDPATTERN(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLSTICKSANDWICH(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLTAKURI(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLTASUKIGAP(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLTHRUSTING(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLTRISTAR(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLUNIQUE3RIVER(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLUPSIDEGAP2CROWS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

def CDLXSIDEGAP3METHODS(
        open: NDArray[np.float64], 
        high: NDArray[np.float64], 
        low: NDArray[np.float64], 
        close: NDArray[np.float64]
        )-> NDArray[np.int32]: ...

# Statistic Functions

def BETA(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64], 
        timeperiod: int= 5
        )-> NDArray[np.float64]: ...

def CORREL(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def LINEARREG(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def LINEARREG_ANGLE(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def LINEARREG_INTERCEPT(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def LINEARREG_SLOPE(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def PERCENTILE(
        real: NDArray[np.float64],
        timeperiod: int= 100,
        percentile: float= 50.0
        )-> NDArray[np.float64]: ...

def PERCENTRANK(
        real: NDArray[np.float64],
        timeperiod: int= 100
        )-> NDArray[np.float64]: ...

def STDDEV(
        real: NDArray[np.float64], 
        timeperiod: int= 5, 
        nbdev: float= 1
        )-> NDArray[np.float64]: ...

def TSF(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def VAR(
        real: NDArray[np.float64], 
        timeperiod: int= 5, 
        nbdev: float= 1
        )-> NDArray[np.float64]: ...

def KURTOSIS(
        real: NDArray[np.float64],
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def MEDIAN(
        real: NDArray[np.float64],
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def SHARPE(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        riskfreerate: float= 0.0,
        annualization: float= 252.0
        )-> NDArray[np.float64]: ...

def SKEW(
        real: NDArray[np.float64],
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def SORTINO(
        real: NDArray[np.float64],
        timeperiod: int= 20,
        mar: float= 0.0,
        annualization: float= 252.0
        )-> NDArray[np.float64]: ...

# Math Transform Functions

def ACOS(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def ASIN(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def ATAN(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def CEIL(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def COS(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def COSH(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def EXP(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def FLOOR(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def LN(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def LOG10(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def SIN(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def SINH(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def SQRT(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def TAN(real: NDArray[np.float64])-> NDArray[np.float64]: ...

def TANH(real: NDArray[np.float64])-> NDArray[np.float64]: ...

#Math Operator Functions

def ADD(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def CUMSUM(
        real: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def DIV(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def MAX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def MAXINDEX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.int32]: ...

def MIN(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def MININDEX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.int32]: ...

def MINMAX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> Tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def MINMAXINDEX(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> Tuple[NDArray[np.int32], NDArray[np.int32]]: ...

def MULT(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def SUB(
        real0: NDArray[np.float64], 
        real1: NDArray[np.float64]
        )-> NDArray[np.float64]: ...

def SUM(
        real: NDArray[np.float64], 
        timeperiod: int= 30
        )-> NDArray[np.float64]: ...

def ACCBANDS(
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        timeperiod: int= 20
        )-> NDArray[np.float64]: ...

def AVGDEV(
        real: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...

def IMI(
        open: NDArray[np.float64], 
        close: NDArray[np.float64], 
        timeperiod: int= 14
        )-> NDArray[np.float64]: ...
