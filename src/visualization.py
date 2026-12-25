"""Plotly visualizations styled after institutional crypto trading terminals."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG_COLOR = "#0B0E11"
PANEL_COLOR = "#12161C"
GRID_COLOR = "rgba(132, 142, 156, 0.10)"
BORDER_COLOR = "#222831"
TEXT_COLOR = "#EAECEF"
MUTED_COLOR = "#848E9C"
ACCENT_CYAN = "#00B8D9"
GREEN = "#0ECB81"
RED = "#F6465D"
AMBER = "#F0B90B"


def _base_layout(title: str, height: int = 420, showlegend: bool = True) -> dict:
    """Return shared Plotly terminal-grade dark layout configuration."""
    return {
        "title": {
            "text": title,
            "font": {"size": 12, "color": MUTED_COLOR, "family": "Inter, system-ui, sans-serif"},
            "x": 0.012,
            "xanchor": "left",
        },
        "height": height,
        "margin": {"l": 8, "r": 54, "t": 36, "b": 14},
        "paper_bgcolor": PANEL_COLOR,
        "plot_bgcolor": PANEL_COLOR,
        "font": {"color": TEXT_COLOR, "size": 11, "family": "Inter, system-ui, sans-serif"},
        "hovermode": "x unified",
        "showlegend": showlegend,
        "hoverlabel": {
            "bgcolor": "#1B2028",
            "bordercolor": "#2B3139",
            "font": {"color": TEXT_COLOR, "size": 11},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 0.99,
            "font": {"size": 11, "color": MUTED_COLOR},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "xaxis_rangeslider_visible": False,
    }


def _style_axes(fig: go.Figure, is_subplot: bool = False, rows: int = 1) -> None:
    """Apply consistent grid, right-aligned price axis, and crosshair styling."""
    x_kwargs = {
        "gridcolor": GRID_COLOR,
        "zeroline": False,
        "showline": True,
        "linecolor": BORDER_COLOR,
        "showspikes": True,
        "spikemode": "across",
        "spikesnap": "cursor",
        "spikecolor": "rgba(132, 142, 156, 0.35)",
        "spikethickness": 1,
    }
    y_kwargs = {
        "gridcolor": GRID_COLOR,
        "zeroline": False,
        "showline": True,
        "linecolor": BORDER_COLOR,
        "side": "right",
        "tickfont": {"color": MUTED_COLOR, "size": 10},
    }
    if not is_subplot:
        fig.update_xaxes(**x_kwargs)
        fig.update_yaxes(**y_kwargs)
        return

    for r in range(1, rows + 1):
        fig.update_xaxes(**x_kwargs, row=r, col=1)
        fig.update_yaxes(**y_kwargs, row=r, col=1)


def create_candlestick_chart(df: pd.DataFrame) -> go.Figure:
    """Create BTC/USD 1H candlestick chart with volume bars (TradingView style)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.76, 0.24],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["Timestamp"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="BTC/USD",
            increasing_line_color=GREEN,
            decreasing_line_color=RED,
            increasing_fillcolor=GREEN,
            decreasing_fillcolor=RED,
            whiskerwidth=0.4,
        ),
        row=1,
        col=1,
    )

    vol_colors = [
        "rgba(14, 203, 129, 0.45)" if c >= o else "rgba(246, 70, 93, 0.45)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df["Timestamp"],
            y=df["Volume"],
            name="Vol",
            marker_color=vol_colors,
            marker_line_width=0,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(**_base_layout("BTC/USD · 1H · BITSTAMP", height=510, showlegend=False))
    _style_axes(fig, is_subplot=True, rows=2)
    return fig


def create_sma_chart(df: pd.DataFrame) -> go.Figure:
    """Create Close Price vs SMA 7 and SMA 24 chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["Close"],
            mode="lines",
            name="Close",
            line={"color": TEXT_COLOR, "width": 1.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["SMA_7"],
            mode="lines",
            name="SMA 7",
            line={"color": ACCENT_CYAN, "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["SMA_24"],
            mode="lines",
            name="SMA 24",
            line={"color": AMBER, "width": 1.6},
        )
    )
    fig.update_layout(**_base_layout("MOVING AVERAGES (SMA 7 / SMA 24)", height=300))
    _style_axes(fig, is_subplot=False)
    return fig


def create_rsi_chart(df: pd.DataFrame) -> go.Figure:
    """Create RSI 14 chart with overbought (70) and oversold (30) levels."""
    fig = go.Figure()
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(132, 142, 156, 0.04)", line_width=0)
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["RSI_14"],
            mode="lines",
            name="RSI (14)",
            line={"color": ACCENT_CYAN, "width": 1.6},
        )
    )
    fig.add_hline(y=70, line_dash="dash", line_color=RED, opacity=0.55, line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color=GREEN, opacity=0.55, line_width=1)

    fig.update_layout(**_base_layout("RSI (14)", height=270))
    fig.update_yaxes(range=[0, 100])
    _style_axes(fig, is_subplot=False)
    return fig


def create_macd_chart(df: pd.DataFrame) -> go.Figure:
    """Create MACD, MACD Signal, and MACD Histogram chart."""
    fig = go.Figure()
    hist_colors = [
        "rgba(14, 203, 129, 0.55)" if v >= 0 else "rgba(246, 70, 93, 0.55)"
        for v in df["MACD_Hist"].fillna(0)
    ]
    fig.add_trace(
        go.Bar(
            x=df["Timestamp"],
            y=df["MACD_Hist"],
            name="Hist",
            marker_color=hist_colors,
            marker_line_width=0,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["MACD"],
            mode="lines",
            name="MACD",
            line={"color": ACCENT_CYAN, "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["MACD_Signal"],
            mode="lines",
            name="Signal",
            line={"color": AMBER, "width": 1.5},
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color=MUTED_COLOR, opacity=0.4, line_width=1)
    fig.update_layout(**_base_layout("MACD (12, 26, 9)", height=270))
    _style_axes(fig, is_subplot=False)
    return fig
