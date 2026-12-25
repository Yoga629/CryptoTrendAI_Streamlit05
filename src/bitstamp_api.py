"""Bitstamp Public API client for BTC/USD 1H OHLCV data."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

BITSTAMP_OHLC_URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
DEFAULT_STEP_SECONDS = 3600
DEFAULT_LIMIT = 500
DEFAULT_TIMEOUT_SECONDS = 15


class BitstampAPIError(Exception):
    """Raised when the Bitstamp API cannot be reached or returns invalid data."""


def fetch_btcusd_ohlc(
    step: int = DEFAULT_STEP_SECONDS,
    limit: int = DEFAULT_LIMIT,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[pd.DataFrame, datetime]:
    """Fetch historical OHLCV candles for BTC/USD from Bitstamp Public API.

    Args:
        step: Candle timeframe in seconds (3600 = 1H).
        limit: Number of candles to request (max 1000 on Bitstamp).
        timeout: HTTP request timeout in seconds.

    Returns:
        Tuple of (raw OHLCV DataFrame, UTC timestamp when the request succeeded).

    Raises:
        BitstampAPIError: If the request fails, times out, or returns invalid/empty data.
    """
    params = {"step": step, "limit": limit}
    try:
        response = requests.get(BITSTAMP_OHLC_URL, params=params, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise BitstampAPIError(
            f"Permintaan ke Bitstamp API timeout setelah {timeout} detik."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise BitstampAPIError(
            f"Gagal menghubungi Bitstamp API: {exc}"
        ) from exc

    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise BitstampAPIError("Response dari Bitstamp API bukan JSON yang valid.") from exc

    ohlc_rows = payload.get("data", {}).get("ohlc")
    if not isinstance(ohlc_rows, list) or len(ohlc_rows) == 0:
        raise BitstampAPIError("Data OHLCV dari Bitstamp API kosong atau format tidak valid.")

    df = pd.DataFrame(ohlc_rows)
    required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise BitstampAPIError(
            f"Kolom OHLCV tidak lengkap dari API: {sorted(missing)}"
        )

    fetched_at = datetime.now(timezone.utc)
    return df, fetched_at
