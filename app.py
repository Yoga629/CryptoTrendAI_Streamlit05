"""CryptoTrend AI — Minimalist BTC/USD 4H Decision Terminal."""

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.bitstamp_api import BitstampAPIError, fetch_btcusd_ohlc
from src.data_processing import (
    DataValidationError,
    compute_market_overview,
    process_ohlcv_data,
)
from src.feature_engineering import FeatureEngineeringError, compute_features
from src.prediction import (
    ModelArtifacts,
    ModelLoadError,
    PredictionError,
    PredictionResult,
    load_model_artifacts,
    predict_latest_candle,
)
from src.visualization import (
    create_candlestick_chart,
    create_macd_chart,
    create_rsi_chart,
    create_sma_chart,
)

st.set_page_config(
    page_title="CryptoTrend AI · BTC/USD",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

TERMINAL_CSS = """
<style>
    /* Hide Streamlit chrome, deploy menu & anchor icons */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stHeaderActionElements"] {display: none !important;}
    [data-testid="stToolbar"] {display: none !important;}
    header[data-testid="stHeader"] {
        background: transparent;
        border-bottom: none;
        height: 2.2rem;
    }

    .stApp {
        background-color: #0B0E11;
        color: #EAECEF;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.2rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        max-width: 1560px;
    }

    /* Minimalist Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0F1318;
        border-right: 1px solid #1C2128;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem;
    }

    /* Sidebar Navigation Buttons */
    div[data-testid="stSidebar"] button[kind="secondary"] {
        background-color: transparent;
        border: 1px solid transparent;
        color: #768390;
        justify-content: flex-start;
        font-size: 0.85rem;
        font-weight: 500;
        padding: 0.45rem 0.7rem;
        border-radius: 4px;
        transition: color 0.15s ease, background-color 0.15s ease;
    }
    div[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #161B22;
        color: #EAECEF;
    }
    div[data-testid="stSidebar"] button[kind="primary"] {
        background-color: #161B22;
        border: 1px solid #222831;
        border-left: 2px solid #00B8D9;
        color: #F0F6FC;
        justify-content: flex-start;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0.45rem 0.7rem;
        border-radius: 4px;
    }

    /* Override Streamlit segmented_control default red active state */
    div[data-baseweb="button-group"] button {
        background-color: #12161C !important;
        border-color: #1E2329 !important;
        color: #768390 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        padding: 4px 12px !important;
        box-shadow: none !important;
    }
    div[data-baseweb="button-group"] button[aria-checked="true"],
    div[data-baseweb="button-group"] button[data-selected="true"] {
        background-color: #1E242D !important;
        border-color: #303845 !important;
        color: #F0F6FC !important;
    }

    /* Unified Market Ticker Strip */
    .ticker-strip {
        display: grid;
        grid-template-columns: 1.5fr repeat(4, 1fr);
        background-color: #12161C;
        border: 1px solid #1C2128;
        border-radius: 4px;
        margin-bottom: 12px;
        overflow: hidden;
    }
    .ticker-cell {
        padding: 11px 16px;
        border-right: 1px solid #1C2128;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .ticker-cell:last-child {
        border-right: none;
    }
    .ticker-label {
        font-size: 0.68rem;
        font-weight: 600;
        color: #768390;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 3px;
    }
    .ticker-value {
        font-size: 1.05rem;
        font-weight: 600;
        color: #EAECEF;
        font-variant-numeric: tabular-nums;
        line-height: 1.25;
    }
    .ticker-price {
        font-size: 1.32rem;
        font-weight: 700;
        color: #F0F6FC;
        font-variant-numeric: tabular-nums;
    }
    .delta-pos {
        color: #0ECB81;
        font-size: 0.80rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        margin-left: 8px;
    }
    .delta-neg {
        color: #F6465D;
        font-size: 0.80rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        margin-left: 8px;
    }

    @media (max-width: 900px) {
        .ticker-strip {
            grid-template-columns: repeat(2, 1fr);
        }
        .ticker-cell {
            border-bottom: 1px solid #1C2128;
        }
    }

    /* Minimalist Panel */
    .term-panel {
        background-color: #12161C;
        border: 1px solid #1C2128;
        border-radius: 4px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .term-panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 10px;
        margin-bottom: 14px;
        border-bottom: 1px solid #1C2128;
    }
    .term-panel-title {
        font-size: 0.72rem;
        font-weight: 700;
        color: #768390;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }

    /* Decision Signal Ticket */
    .sig-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 18px;
    }
    .sig-pill {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 4px;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        font-variant-numeric: tabular-nums;
    }
    .sig-LONG {
        background-color: rgba(14, 203, 129, 0.12);
        color: #0ECB81;
        border: 1px solid rgba(14, 203, 129, 0.35);
    }
    .sig-SHORT {
        background-color: rgba(246, 70, 93, 0.12);
        color: #F6465D;
        border: 1px solid rgba(246, 70, 93, 0.35);
    }
    .sig-HOLD {
        background-color: rgba(240, 185, 11, 0.12);
        color: #F0B90B;
        border: 1px solid rgba(240, 185, 11, 0.35);
    }
    .conf-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #EAECEF;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
    }
    .prob-row {
        margin-bottom: 11px;
    }
    .prob-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        margin-bottom: 5px;
        font-variant-numeric: tabular-nums;
    }
    .prob-track {
        background-color: #1B2028;
        height: 3px;
        border-radius: 2px;
        overflow: hidden;
    }
    .meta-grid {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #768390;
        padding-top: 12px;
        margin-top: 14px;
        border-top: 1px solid #1C2128;
        font-variant-numeric: tabular-nums;
    }
    .disclaimer-box {
        margin-top: 10px;
        font-size: 0.71rem;
        color: #636E7B;
        line-height: 1.45;
    }

    /* Key-value rows */
    .kv-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px solid #1C2128;
        font-size: 0.83rem;
    }
    .kv-row:last-child {
        border-bottom: none;
    }
    .kv-key { color: #768390; }
    .kv-val {
        color: #EAECEF;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }

    /* Status indicators */
    .tag-ok {
        font-size: 0.72rem;
        font-weight: 600;
        color: #0ECB81;
        background: rgba(14, 203, 129, 0.10);
        border: 1px solid rgba(14, 203, 129, 0.25);
        padding: 2px 8px;
        border-radius: 4px;
    }
    .tag-err {
        font-size: 0.72rem;
        font-weight: 600;
        color: #F6465D;
        background: rgba(246, 70, 93, 0.10);
        border: 1px solid rgba(246, 70, 93, 0.25);
        padding: 2px 8px;
        border-radius: 4px;
    }

    /* Chart frame */
    div[data-testid="stPlotlyChart"] {
        border: 1px solid #1C2128;
        border-radius: 4px;
        overflow: hidden;
        background-color: #12161C;
    }
</style>
"""
st.markdown(TERMINAL_CSS, unsafe_allow_html=True)

NAV_PAGES = [
    "Dashboard",
    "Market Analysis",
    "Prediction Analysis",
    "Model Information",
    "Data Source",
]


@st.cache_resource
def get_model_artifacts() -> tuple[ModelArtifacts | None, str | None]:
    """Load and cache model artifacts once per app session."""
    try:
        return load_model_artifacts("models"), None
    except ModelLoadError as exc:
        return None, str(exc)


@st.cache_data(ttl=300, show_spinner=False)
def get_market_data(
    limit: int = 500,
) -> tuple[pd.DataFrame | None, datetime | None, str | None]:
    """Fetch, validate, and engineer features from live Bitstamp OHLCV data."""
    try:
        raw_df, fetched_at = fetch_btcusd_ohlc(step=3600, limit=limit)
        clean_df = process_ohlcv_data(raw_df, reference_utc=fetched_at, step_seconds=3600)
        featured_df = compute_features(clean_df)
        return featured_df, fetched_at, None
    except (BitstampAPIError, DataValidationError, FeatureEngineeringError) as exc:
        return None, None, str(exc)


def render_ticker_strip(df: pd.DataFrame) -> None:
    """Render unified 5-column market ticker strip."""
    ov = compute_market_overview(df)
    is_pos = ov["change_24h_abs"] >= 0
    delta_cls = "delta-pos" if is_pos else "delta-neg"
    sign = "+" if is_pos else ""
    last_ts = pd.Timestamp(df["Timestamp"].iloc[-1]).strftime("%d %b %H:%M UTC")

    st.markdown(
        f"""
        <div class="ticker-strip">
            <div class="ticker-cell">
                <div class="ticker-label">BTC / USD · Bitstamp 1H</div>
                <div style="display:flex; align-items:baseline; flex-wrap:wrap;">
                    <span class="ticker-price">${ov['current_price']:,.2f}</span>
                    <span class="{delta_cls}">{sign}${ov['change_24h_abs']:,.2f} ({sign}{ov['change_24h_pct']:.2f}%)</span>
                </div>
            </div>
            <div class="ticker-cell">
                <div class="ticker-label">24H High</div>
                <div class="ticker-value">${ov['high_24h']:,.2f}</div>
            </div>
            <div class="ticker-cell">
                <div class="ticker-label">24H Low</div>
                <div class="ticker-value">${ov['low_24h']:,.2f}</div>
            </div>
            <div class="ticker-cell">
                <div class="ticker-label">24H Volume</div>
                <div class="ticker-value">{ov['volume_24h']:,.2f} BTC</div>
            </div>
            <div class="ticker-cell">
                <div class="ticker-label">Last Closed Candle</div>
                <div class="ticker-value" style="font-size:0.95rem;">{last_ts}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_ticket(prediction: PredictionResult) -> None:
    """Render minimalist AI Decision Signal panel."""
    signal = prediction.signal
    ts_str = prediction.candle_timestamp.strftime("%Y-%m-%d %H:%M UTC")

    prob_rows_html = ""
    for label, color in [("LONG", "#0ECB81"), ("HOLD", "#F0B90B"), ("SHORT", "#F6465D")]:
        prob = prediction.probabilities.get(label, 0.0)
        width = min(max(prob, 0.0), 100.0)
        prob_rows_html += (
            f'<div class="prob-row">'
            f'<div class="prob-meta">'
            f'<span style="color:{color}; font-weight:600;">{label}</span>'
            f'<span style="color:#EAECEF; font-weight:600;">{prob:.1f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div style="width:{width:.2f}%; background:{color}; height:100%;"></div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="term-panel">
            <div class="term-panel-header">
                <span class="term-panel-title">Decision Signal · BTC/USD</span>
                <span style="font-size:0.72rem; color:#768390;">Horizon <strong style="color:#EAECEF;">4H</strong></span>
            </div>
            <div class="sig-row">
                <span class="sig-pill sig-{signal}">{signal}</span>
                <div style="text-align:right;">
                    <div class="ticker-label" style="margin-bottom:2px;">Confidence</div>
                    <div class="conf-val">{prediction.confidence:.1f}%</div>
                </div>
            </div>
            {prob_rows_html}
            <div class="meta-grid">
                <span>Candle <strong style="color:#EAECEF;">{ts_str}</strong></span>
                <span>XGBoost Standalone</span>
            </div>
            <div class="disclaimer-box">
                Prediksi merupakan klasifikasi probabilistik berbasis data historis, bukan jaminan pergerakan harga maupun saran finansial.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_panel(
    artifacts: ModelArtifacts | None,
    model_error: str | None,
) -> None:
    """Render Model Information key-value panel (used in Model Information page)."""
    status_html = (
        '<span class="tag-ok">● Loaded</span>'
        if artifacts is not None
        else '<span class="tag-err">● Error</span>'
    )
    meta = artifacts.metadata if artifacts else {}
    rows = [
        ("Model", meta.get("model", "XGBoost Classifier")),
        ("Type", meta.get("type", "Standalone")),
        ("Timeframe", meta.get("timeframe", "1H")),
        ("Horizon", meta.get("prediction_horizon", "4H")),
        ("Features", str(meta.get("features_count", 13))),
        ("Preprocessing", "SimpleImputer Median + LabelEncoder"),
    ]
    rows_html = "".join(
        f'<div class="kv-row"><span class="kv-key">{k}</span><span class="kv-val">{v}</span></div>'
        for k, v in rows
    )

    st.markdown(
        f"""
        <div class="term-panel">
            <div class="term-panel-header">
                <span class="term-panel-title">Model Specification</span>
                {status_html}
            </div>
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if model_error:
        st.error(f"Model error: {model_error}")

    with st.expander("Evaluasi Test Set (Notebook CryptoTrendAI_V2.ipynb)"):
        st.markdown(
            """
            Hasil evaluasi pada test set historis (`17,374` sampel, bukan metrik live):
            - **Accuracy**: `43.23%`
            - **Balanced Accuracy**: `46.05%`
            - **Macro F1**: `42.86%`
            """
        )


def render_primary_chart(df: pd.DataFrame) -> pd.DataFrame:
    """Render range selector and the primary BTC/USD 1H candlestick chart."""
    range_map = {
        "24H": 24,
        "72H": 72,
        "7D": 168,
        "ALL": len(df),
    }
    selected_range = st.segmented_control(
        "Time Range",
        options=list(range_map.keys()),
        default="7D",
        label_visibility="collapsed",
    )
    active_key = selected_range or "7D"
    view_df = df.tail(range_map[active_key]).copy()

    st.plotly_chart(
        create_candlestick_chart(view_df),
        width="stretch",
        config={"displayModeBar": False},
    )
    return view_df


def render_technical_indicators(view_df: pd.DataFrame) -> None:
    """Render technical indicator charts (used in Market Analysis page)."""
    st.plotly_chart(
        create_sma_chart(view_df),
        width="stretch",
        config={"displayModeBar": False},
    )
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            create_rsi_chart(view_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            create_macd_chart(view_df),
            width="stretch",
            config={"displayModeBar": False},
        )


def main() -> None:
    """Main Streamlit terminal entrypoint."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"

    artifacts, model_error = get_model_artifacts()
    featured_df, fetched_at, api_error = get_market_data(limit=500)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 2px 0 12px 0; border-bottom: 1px solid #1C2128; margin-bottom: 10px;">
                <div style="font-size:1.05rem; font-weight:700; color:#F0F6FC; letter-spacing:0.02em;">
                    <span style="color:#00B8D9;">CRYPTO</span>TREND
                </div>
                <div style="font-size:0.70rem; color:#768390; margin-top:2px;">
                    BTC/USD · 1H → 4H
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for item in NAV_PAGES:
            btn_type = "primary" if st.session_state.active_page == item else "secondary"
            if st.button(item, key=f"nav_{item}", type=btn_type, width="stretch"):
                st.session_state.active_page = item
                st.rerun()

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:0.68rem; font-weight:700; color:#768390; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px;'>Feed</div>",
            unsafe_allow_html=True,
        )
        if api_error is None:
            st.markdown('<span class="tag-ok">● Bitstamp Live</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="tag-err">● API Error</span>', unsafe_allow_html=True)

        if fetched_at is not None:
            st.caption(
                f"{fetched_at.astimezone(timezone.utc).strftime('%d %b %H:%M:%S UTC')}"
            )

        if st.button("Refresh Feed", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    page = st.session_state.active_page

    if api_error:
        st.error(f"Gagal mengambil data pasar dari Bitstamp API: {api_error}")
    if model_error:
        st.error(f"Gagal memuat model Machine Learning: {model_error}")

    prediction: PredictionResult | None = None
    if featured_df is not None and artifacts is not None:
        try:
            prediction = predict_latest_candle(featured_df, artifacts)
        except PredictionError as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")

    # --- Page Routing ---
    if page == "Dashboard":
        if featured_df is not None:
            render_ticker_strip(featured_df)

        col_chart, col_ticket = st.columns([2.2, 1.0], gap="medium")
        with col_chart:
            if featured_df is not None:
                render_primary_chart(featured_df)
        with col_ticket:
            if prediction is not None:
                render_prediction_ticket(prediction)

    elif page == "Market Analysis":
        if featured_df is not None:
            render_ticker_strip(featured_df)
            view_df = render_primary_chart(featured_df)
            render_technical_indicators(view_df)

    elif page == "Prediction Analysis":
        if prediction is not None:
            c_left, c_right = st.columns([1.0, 1.4], gap="medium")
            with c_left:
                render_prediction_ticket(prediction)
            with c_right:
                st.markdown(
                    '<div class="term-panel"><div class="term-panel-header"><span class="term-panel-title">13 Input Features (Last Closed Candle)</span></div></div>',
                    unsafe_allow_html=True,
                )
                feat_table = pd.DataFrame(
                    [
                        {"Feature": k, "Value": f"{v:.6f}"}
                        for k, v in prediction.features_used.items()
                    ]
                )
                st.dataframe(feat_table, width="stretch", hide_index=True)

    elif page == "Model Information":
        render_model_panel(artifacts, model_error)

    elif page == "Data Source":
        st.markdown(
            """
            <div class="term-panel">
                <div class="term-panel-header">
                    <span class="term-panel-title">Data Source · Bitstamp Public API</span>
                </div>
                <div class="kv-row"><span class="kv-key">Endpoint</span><span class="kv-val">https://www.bitstamp.net/api/v2/ohlc/btcusd/</span></div>
                <div class="kv-row"><span class="kv-key">Pair</span><span class="kv-val">BTC/USD</span></div>
                <div class="kv-row"><span class="kv-key">Timeframe</span><span class="kv-val">3600s (1H)</span></div>
                <div class="kv-row"><span class="kv-key">Candle Filter</span><span class="kv-val">Closed candles only</span></div>
                <div class="kv-row"><span class="kv-key">Cache TTL</span><span class="kv-val">300s (5 minutes)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
