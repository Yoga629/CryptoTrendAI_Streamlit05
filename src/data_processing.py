"""OHLCV data cleaning, closed-candle filtering, and market summary helpers."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd


class DataValidationError(Exception):
    """Raised when OHLCV data is empty, malformed, or insufficient."""


def process_ohlcv_data(
    raw_df: pd.DataFrame,
    reference_utc: datetime | None = None,
    step_seconds: int = 3600,
) -> pd.DataFrame:
    """Clean raw Bitstamp OHLCV data and remove any still-open candle.

    Args:
        raw_df: Raw DataFrame from Bitstamp API with lowercase OHLCV columns.
        reference_utc: Current UTC time used to determine closed candles.
        step_seconds: Candle duration in seconds (default 3600 for 1H).

    Returns:
        Sorted DataFrame with columns: Timestamp, Open, High, Low, Close, Volume.

    Raises:
        DataValidationError: If data is empty or no closed candles remain.
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError("Data OHLCV kosong.")

    df = raw_df.copy()
    rename_map = {
        "timestamp": "Timestamp",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    df = df.rename(columns=rename_map)

    required = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Kolom wajib tidak ditemukan: {missing}")

    ts_numeric = pd.to_numeric(df["Timestamp"], errors="coerce")
    df["Timestamp"] = pd.to_datetime(ts_numeric, unit="s", utc=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required)
    df = df.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"], keep="last")

    # Exclude the currently forming candle: a 1H candle starting at HH:00
    # is only closed once UTC time reaches (HH + 1):00.
    now_utc = reference_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    current_candle_start = pd.Timestamp(now_utc).floor(f"{step_seconds}s")
    df = df[df["Timestamp"] < current_candle_start]

    df = df[required].reset_index(drop=True)
    if df.empty:
        raise DataValidationError(
            "Tidak ada candle tertutup yang tersedia setelah validasi."
        )

    return df


def compute_market_overview(df: pd.DataFrame) -> dict[str, float]:
    """Compute 24-hour market overview metrics from closed 1H candles.

    Args:
        df: Processed OHLCV DataFrame sorted ascending by Timestamp.

    Returns:
        Dictionary with current_price, change_24h_abs, change_24h_pct,
        high_24h, low_24h, and volume_24h.
    """
    if df is None or df.empty:
        raise DataValidationError("Data OHLCV kosong untuk ringkasan pasar.")

    window = df.tail(24)
    current_price = float(window["Close"].iloc[-1])

    if len(df) >= 25:
        prev_24h_close = float(df["Close"].iloc[-25])
    else:
        prev_24h_close = float(window["Open"].iloc[0])

    change_24h_abs = current_price - prev_24h_close
    change_24h_pct = (
        (change_24h_abs / prev_24h_close) * 100.0 if prev_24h_close != 0 else 0.0
    )

    return {
        "current_price": current_price,
        "change_24h_abs": change_24h_abs,
        "change_24h_pct": change_24h_pct,
        "high_24h": float(window["High"].max()),
        "low_24h": float(window["Low"].min()),
        "volume_24h": float(window["Volume"].sum()),
    }
