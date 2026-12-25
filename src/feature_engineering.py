"""Feature engineering matching btcusd_1h_features.csv and CryptoTrendAI_V2.ipynb."""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Return_1H",
    "Return_4H",
    "Return_24H",
    "Price_SMA7",
    "Price_SMA24",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "Volatility_24H",
    "ATR_Percent",
    "Volume_Change",
    "Volume_Ratio",
]

MIN_CANDLES_REQUIRED = 30


class FeatureEngineeringError(Exception):
    """Raised when OHLCV data is insufficient or features cannot be computed."""


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and the 13 model features from 1H OHLCV data.

    Formulas are verified against btcusd_1h_features.csv:
    - Return_1H / 4H / 24H: Close.pct_change(1 / 4 / 24)
    - Price_SMA7 / SMA24: (Close - SMA) / SMA
    - RSI_14: Wilder's smoothing (ewm(alpha=1/14, adjust=False))
    - MACD: EMA(12, adjust=False) - EMA(26, adjust=False)
    - MACD_Signal: MACD.ewm(span=9, adjust=False).mean()
    - MACD_Hist: MACD - MACD_Signal
    - Volatility_24H: Return_1H.rolling(24).std()
    - ATR_14: True_Range.rolling(14).mean(), ATR_Percent = ATR_14 / Close
    - Volume_Change: Volume.pct_change(1)
    - Volume_Ratio: Volume / Volume.rolling(24).mean()

    Args:
        df: Cleaned OHLCV DataFrame sorted ascending by Timestamp.

    Returns:
        DataFrame with original OHLCV, intermediate indicator columns, and 13 features.

    Raises:
        FeatureEngineeringError: If fewer than MIN_CANDLES_REQUIRED candles are provided.
    """
    if df is None or len(df) < MIN_CANDLES_REQUIRED:
        count = 0 if df is None else len(df)
        raise FeatureEngineeringError(
            f"Data belum mencukupi untuk feature engineering "
            f"(tersedia {count} candle, minimal {MIN_CANDLES_REQUIRED} candle)."
        )

    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float)

    # Price returns
    out["Return_1H"] = close.pct_change(1)
    out["Return_4H"] = close.pct_change(4)
    out["Return_24H"] = close.pct_change(24)

    # Simple moving averages and relative distance
    out["SMA_7"] = close.rolling(window=7).mean()
    out["SMA_24"] = close.rolling(window=24).mean()
    out["Price_SMA7"] = (close - out["SMA_7"]) / out["SMA_7"]
    out["Price_SMA24"] = (close - out["SMA_24"]) / out["SMA_24"]

    # RSI 14 (Wilder's exponential smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge case where avg_loss == 0 and avg_gain > 0 -> RSI = 100
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    out["RSI_14"] = rsi

    # MACD (12, 26, 9)
    out["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = out["EMA_12"] - out["EMA_26"]
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Volatility and ATR%
    out["Volatility_24H"] = out["Return_1H"].rolling(window=24).std()
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["True_Range"] = tr
    out["ATR_14"] = tr.rolling(window=14).mean()
    out["ATR_Percent"] = out["ATR_14"] / close

    # Volume features
    out["Volume_Change"] = volume.pct_change(1)
    out["Volume_SMA24"] = volume.rolling(window=24).mean()
    out["Volume_Ratio"] = volume / out["Volume_SMA24"]

    # Match notebook preprocessing: replace inf/-inf with NaN
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def extract_model_features(
    featured_df: pd.DataFrame,
    expected_features: list[str] | None = None,
) -> pd.DataFrame:
    """Validate and extract the exact feature matrix in model-expected column order.

    Args:
        featured_df: DataFrame produced by compute_features().
        expected_features: Ordered list of feature names (defaults to FEATURE_COLUMNS).

    Returns:
        DataFrame with exact columns in exact order.

    Raises:
        FeatureEngineeringError: If columns are missing or count mismatches.
    """
    cols = expected_features or FEATURE_COLUMNS
    if len(cols) != 13:
        raise FeatureEngineeringError(
            f"Jumlah fitur harus 13, tetapi ditemukan {len(cols)}."
        )

    missing = [col for col in cols if col not in featured_df.columns]
    if missing:
        raise FeatureEngineeringError(f"Fitur model tidak ditemukan: {missing}")

    X = featured_df[cols].copy()
    for col in cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)
