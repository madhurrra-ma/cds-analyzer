"""Plotly charts. One fixed colour and marker per algorithm, everywhere."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#1F4E9C", "#0E9AA7", "#E07B39", "#7A4FB5", "#5C8A2E", "#C23B6B", "#8A6D3B", "#4A5568"]
SYMBOLS = ["circle", "square", "triangle-up", "diamond", "triangle-down", "x", "star", "cross"]
KNOWN = ["LL_LAZY", "LL_OPTIK", "LL_PUGH", "LL_HARRIS_OPT", "LL_OPTIK_GL", "LL_COUPLING"]
INK, MUTED, GRID = "#16263F", "#5B6B80", "#E3E9F0"


def style_for(algorithms) -> dict:
    order = [a for a in KNOWN if a in algorithms] + sorted(a for a in algorithms if a not in KNOWN)
    return {a: (PALETTE[i % len(PALETTE)], SYMBOLS[i % len(SYMBOLS)]) for i, a in enumerate(order)}


def _layout(fig: go.Figure, ytitle: str, xtitle: str, height: int = 420, log_y: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=60, r=20, t=30, b=50), font=dict(color=INK, size=13),
        plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, linecolor="#9AA8B8", tickfont=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, linecolor="#9AA8B8", tickfont=dict(color=MUTED),
                     type="log" if log_y else "linear", rangemode="tozero" if not log_y else "normal",
                     dtick=1 if log_y else None)
    return fig


def lines(agg: pd.DataFrame, x: str, y: str, ytitle: str, xtitle: str, error: str | None = None,
          ideal: bool = False, log_y: bool = False, vline: float | None = None) -> go.Figure:
    fig = go.Figure()
    st = style_for(agg["algorithm"].unique())
    if ideal:
        t = sorted(agg[x].unique())
        fig.add_trace(go.Scatter(x=t, y=t, name="Ideal (linear)", mode="lines",
                                 line=dict(color="#9AA8B8", dash="dash", width=2), hoverinfo="skip"))
    for a, (col, sym) in st.items():
        g = agg[agg["algorithm"] == a].sort_values(x)
        if g.empty or g[y].isna().all():
            continue
        fig.add_trace(go.Scatter(
            x=g[x], y=g[y], name=a, mode="lines+markers",
            line=dict(color=col, width=2.5), marker=dict(symbol=sym, size=9, line=dict(color="white", width=1)),
            error_y=dict(type="data", array=g[error], thickness=1.2, width=3) if error and error in g else None,
            hovertemplate="%{y:.3g}<extra>" + a + "</extra>",
        ))
    fig.update_xaxes(tickmode="array", tickvals=sorted(agg[x].unique()))
    if vline and agg[x].max() > vline:
        fig.add_vline(x=vline, line=dict(color=MUTED, dash="dot", width=1.5))
    return _layout(fig, ytitle, xtitle, log_y=log_y)


def versus_reference(m: pd.DataFrame, user_label: str = "Your run", ref_label: str = "Cluster reference") -> go.Figure:
    """Speedup of the upload against the reference, one small panel per algorithm."""
    algos = [a for a in KNOWN if a in m["algorithm"].unique()] + sorted(set(m["algorithm"]) - set(KNOWN))
    cols = min(3, len(algos))
    rows = -(-len(algos) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=algos, shared_yaxes=True,
                        horizontal_spacing=0.05, vertical_spacing=0.16)
    for i, a in enumerate(algos):
        g = m[m["algorithm"] == a].sort_values("threads")
        r, c = i // cols + 1, i % cols + 1
        fig.add_trace(go.Scatter(x=g["threads"], y=g["speedup_user"], name=user_label, mode="lines+markers",
                                 line=dict(color="#1F4E9C", width=2.5), marker=dict(size=8),
                                 legendgroup="u", showlegend=i == 0,
                                 hovertemplate="%{y:.2f}×<extra>" + user_label + "</extra>"), row=r, col=c)
        fig.add_trace(go.Scatter(x=g["threads"], y=g["speedup_ref"], name=ref_label, mode="lines+markers",
                                 line=dict(color="#E07B39", width=2.5, dash="dash"), marker=dict(size=8, symbol="square"),
                                 legendgroup="r", showlegend=i == 0,
                                 hovertemplate="%{y:.2f}×<extra>" + ref_label + "</extra>"), row=r, col=c)
    fig = _layout(fig, "", "", height=300 * rows + 90)
    fig.update_layout(margin=dict(t=90), legend=dict(orientation="h", y=1.0, yanchor="top", x=1, xanchor="right", yref="container"))
    fig.update_xaxes(title="Threads", tickmode="array", tickvals=sorted(m["threads"].unique()))
    fig.update_yaxes(title="Speedup", col=1)
    return fig


def prediction_curve(pred: pd.DataFrame, measured: pd.DataFrame | None = None, mark: float | None = None) -> go.Figure:
    """Predicted throughput against threads with its 90 % band; measured points on top where they exist."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(pred["threads"]) + list(pred["threads"])[::-1],
                             y=list(pred["high_mops"]) + list(pred["low_mops"])[::-1], fill="toself",
                             fillcolor="rgba(31,78,156,0.14)", line=dict(width=0), name="90 % band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=pred["threads"], y=pred["predicted_mops"], name="ML prediction", mode="lines",
                             line=dict(color="#1F4E9C", width=2.5), hovertemplate="%{y:.3g} Mops/s<extra>Predicted</extra>"))
    if measured is not None and len(measured):
        fig.add_trace(go.Scatter(x=measured["threads"], y=measured["mops"], name="Measured (training data)", mode="markers",
                                 marker=dict(color="#E07B39", size=10, symbol="square", line=dict(color="white", width=1)),
                                 hovertemplate="%{y:.3g} Mops/s<extra>Measured</extra>"))
    if mark is not None:
        fig.add_vline(x=mark, line=dict(color=MUTED, dash="dot", width=1.5))
    return _layout(fig, "Throughput (Mops/s)", "Threads", height=380)


def factor_bars(factors: dict, labels: dict) -> go.Figure:
    """Shapley contributions as multiplicative factors on throughput (log axis, 1 = no effect)."""
    import math
    items = sorted(factors.items(), key=lambda kv: abs(math.log(kv[1])))
    fig = go.Figure(go.Bar(
        y=[labels.get(k, k) for k, _ in items], x=[math.log10(v) for _, v in items], orientation="h",
        marker_color=["#0E9AA7" if v >= 1 else "#C23B6B" for _, v in items],
        text=[f"×{v:.2f}" for _, v in items], textposition="outside", cliponaxis=False,
        hovertemplate="%{text}<extra></extra>"))
    span = max(0.3, max(abs(math.log10(v)) for _, v in items) * 1.35)
    ticks = [t for t in (-3, -2, -1, -0.301, 0, 0.301, 1, 2, 3) if abs(t) <= span]
    fig.update_layout(height=260, margin=dict(l=10, r=40, t=10, b=40), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=13), showlegend=False)
    fig.update_xaxes(range=[-span, span], tickvals=ticks, ticktext=[f"×{10 ** t:.3g}" for t in ticks], gridcolor=GRID,
                     zeroline=True, zerolinecolor="#9AA8B8", title="Effect on predicted throughput")
    return fig
