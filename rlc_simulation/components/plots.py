"""
plots.py
========
Plotly figure builders (interactive) and a Matplotlib exporter (static,
high-resolution PNG). Every figure is drawn from real simulation arrays.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.circuit_model import CircuitParams, characteristics, system_matrix
from core.analytical_solution import analytical_rlc
from core.error_analysis import (METHOD_EULER, METHOD_HEUN, METHOD_RK4, METHOD_BRK5,
                                 ORDER, abs_error, energy)
from core.runge_kutta import stability_function

# Conventional, print-friendly palette (same colours everywhere in the app)
COLORS = {
    "Analytical": "#111111",
    METHOD_EULER: "#d62728",
    METHOD_HEUN: "#1f77b4",
    METHOD_RK4: "#2ca02c",
    METHOD_BRK5: "#9467bd",
}
DASH = {"Analytical": "solid", METHOD_EULER: "dash", METHOD_HEUN: "dot",
        METHOD_RK4: "dashdot", METHOD_BRK5: "longdash"}
WIDTH = {"Analytical": 2.4, METHOD_EULER: 2.0, METHOD_HEUN: 2.4, METHOD_RK4: 2.0, METHOD_BRK5: 2.0}

MAX_PLOT_POINTS = 6000      # thin very long series for smooth browser rendering

QUANTITY = {
    "vc": ("Capacitor voltage v<sub>C</sub>(t)", "V"),
    "i": ("Current i(t)", "A"),
    "q": ("Charge q(t)", "C"),
}


def plot_config(filename: str) -> dict:
    """Plotly toolbar config: high-resolution PNG download, no logo."""
    return {
        "displaylogo": False,
        "toImageButtonOptions": {"format": "png", "filename": filename,
                                 "scale": 3, "width": 1400, "height": 650},
    }


def _stride(n: int) -> int:
    return max(1, int(np.ceil(n / MAX_PLOT_POINTS)))


def _base_layout(fig: go.Figure, title: str, xlab: str, ylab: str, height: int = 460):
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15)),
        template="plotly_white",
        height=height,
        margin=dict(l=60, r=20, t=50, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
        font=dict(family="Segoe UI, Roboto, Arial", color="#1f2933", size=13),
    )
    fig.update_xaxes(title=xlab, showline=True, linecolor="#9aa5b1", mirror=True,
                     gridcolor="#e4e7eb", ticks="outside", showspikes=True,
                     spikecolor="#9aa5b1", spikethickness=1)
    fig.update_yaxes(title=ylab, showline=True, linecolor="#9aa5b1", mirror=True,
                     gridcolor="#e4e7eb", ticks="outside", zerolinecolor="#cbd2d9")
    return fig


def response_figure(results: dict, key: str = "vc", show_source: bool = True) -> go.Figure:
    """All selected methods vs the analytical solution for vC, i or q."""
    t = results["t"]
    s = _stride(len(t))
    label, unit = QUANTITY[key]
    fig = go.Figure()
    for name in ["Analytical"] + results["methods"]:
        y = results[name][key]
        fig.add_trace(go.Scatter(
            x=t[::s], y=y[::s], name=name, mode="lines",
            line=dict(color=COLORS[name], dash=DASH[name], width=WIDTH[name]),
            hovertemplate=f"%{{y:.6g}} {unit}<extra>{name}</extra>"))
    p: CircuitParams = results["params"]
    if key == "vc" and show_source:
        fig.add_hline(y=p.Vs, line=dict(color="#7b8794", dash="dot", width=1),
                      annotation_text=f"Vs = {p.Vs:g} V", annotation_position="bottom right")
    ylab = {"vc": "Voltage (V)", "i": "Current (A)", "q": "Charge (C)"}[key]
    return _base_layout(fig, f"{label}: numerical methods vs analytical solution", "Time t (s)", ylab)


def error_figure(results: dict, key: str = "vc", log_y: bool = True) -> go.Figure:
    """Absolute error |numeric - analytical| at every time step."""
    t = results["t"]
    s = _stride(len(t))
    ex = results["Analytical"][key]
    unit = QUANTITY[key][1]
    fig = go.Figure()
    for m in results["methods"]:
        e = abs_error(results[m][key], ex)
        if log_y:
            e = np.where(e > 0, e, np.nan)      # log axis cannot show exact zeros
        fig.add_trace(go.Scatter(x=t[::s], y=e[::s], name=m, mode="lines",
                                 line=dict(color=COLORS[m], width=1.8),
                                 hovertemplate=f"%{{y:.3e}} {unit}<extra>{m}</extra>"))
    fig = _base_layout(fig, f"Absolute error in {QUANTITY[key][0]}", "Time t (s)",
                       f"|error| ({unit})", height=430)
    if log_y:
        fig.update_yaxes(type="log", exponentformat="power")
    return fig


def damping_family_figure(p: CircuitParams, R_values: dict, key: str = "vc") -> go.Figure:
    """Analytical responses for several resistances with the same L, C, Vs."""
    t = np.linspace(0, p.T, 2001)
    palette = ["#111111", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    fig = go.Figure()
    for k, (label, R) in enumerate(R_values.items()):
        sol = analytical_rlc(p.replace(R=R), t)
        mine = label.startswith("Selected")
        fig.add_trace(go.Scatter(x=t, y=sol[key], name=label, mode="lines",
                                 line=dict(color=palette[k % len(palette)],
                                           width=3 if mine else 1.8,
                                           dash="solid" if mine else "dash")))
    if key == "vc":
        fig.add_hline(y=p.Vs, line=dict(color="#7b8794", dash="dot", width=1))
    lab, unit = QUANTITY[key]
    return _base_layout(fig, f"Effect of resistance on {lab}", "Time t (s)", f"({unit})")


def poles_figure(p: CircuitParams) -> go.Figure:
    """Characteristic roots s1, s2 in the complex s-plane."""
    ch = characteristics(p)
    r = ch["roots"]
    w0 = ch["omega0"]
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w0 * np.cos(th), y=w0 * np.sin(th), mode="lines",
                             name="|s| = ω₀", line=dict(color="#9aa5b1", dash="dot")))
    fig.add_trace(go.Scatter(x=[z.real for z in r], y=[z.imag for z in r], mode="markers",
                             name="Roots s₁, s₂",
                             marker=dict(symbol="x", size=14, color="#d62728",
                                         line=dict(width=3, color="#d62728")),
                             hovertemplate="Re = %{x:.4g} 1/s<br>Im = %{y:.4g} rad/s<extra></extra>"))
    lim = 1.15 * max(w0, max(abs(z.real) for z in r))
    fig = _base_layout(fig, "Characteristic roots in the s-plane", "Re(s) (1/s)", "Im(s) (rad/s)", height=400)
    fig.update_xaxes(range=[-lim, 0.15 * lim])
    fig.update_yaxes(range=[-lim, lim], scaleanchor="x", scaleratio=1)
    fig.update_layout(hovermode="closest")
    return fig


def timestep_figure(df: pd.DataFrame, metric: str = "Max |error| vC (V)") -> go.Figure:
    """Log-log error vs step size. Slope of each line = order of the method."""
    fig = go.Figure()
    for m in df["Method"].unique():
        sub = df[df["Method"] == m].sort_values("h (s)")
        y = sub[metric].where(sub[metric] > 0)
        fig.add_trace(go.Scatter(x=sub["h (s)"], y=y, name=f"{m} (order {ORDER[m]})",
                                 mode="lines+markers",
                                 line=dict(color=COLORS.get(m, "#000"), width=2),
                                 marker=dict(size=8),
                                 hovertemplate="h = %{x:g} s<br>error = %{y:.3e}<extra>" + m + "</extra>"))
    fig.add_hrect(y0=1e-17, y1=1e-11, fillcolor="#9aa5b1", opacity=0.12, line_width=0,
                  annotation_text="round-off level", annotation_position="bottom left")
    fig = _base_layout(fig, f"Convergence study: {metric} vs time step (log-log)",
                       "Time step h (s)", metric, 460)
    fig.update_xaxes(type="log", exponentformat="power")
    fig.update_yaxes(type="log", exponentformat="power")
    fig.update_layout(hovermode="closest")
    return fig


def work_precision_figure(df: pd.DataFrame, metric: str = "Max |error| vC (V)") -> go.Figure:
    """Accuracy vs computational work (number of slope evaluations)."""
    fig = go.Figure()
    for m in df["Method"].unique():
        sub = df[df["Method"] == m].sort_values("Slope evaluations")
        y = sub[metric].where(sub[metric] > 0)
        fig.add_trace(go.Scatter(x=sub["Slope evaluations"], y=y, name=m, mode="lines+markers",
                                 line=dict(color=COLORS.get(m, "#000"), width=2), marker=dict(size=8),
                                 customdata=sub["h (s)"],
                                 hovertemplate="%{x:,} evaluations<br>h = %{customdata:g} s<br>"
                                               "error = %{y:.3e}<extra>" + m + "</extra>"))
    fig = _base_layout(fig, "Work vs precision: error for the same amount of computation",
                       "Total slope evaluations (work)", metric, 440)
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log", exponentformat="power")
    fig.update_layout(hovermode="closest")
    return fig


def stability_regions_figure(p: CircuitParams, h: float, methods: list[str]) -> go.Figure:
    """Absolute stability regions |R(z)| <= 1 with this circuit's h*lambda marked."""
    lam = np.linalg.eigvals(system_matrix(p))
    z_pts = h * lam
    span = max(4.2, 1.25 * float(np.max(np.abs(z_pts))))
    x = np.linspace(-span, 1.0, 400)
    y = np.linspace(-span * 0.85, span * 0.85, 400)
    Z = x[None, :] + 1j * y[:, None]
    fig = go.Figure()
    for m in methods:
        G = np.abs(stability_function(m, Z))
        fig.add_trace(go.Contour(x=x, y=y, z=G, contours=dict(start=1, end=1, size=1, coloring="none"),
                                 line=dict(color=COLORS[m], width=2.4), name=m, showlegend=True,
                                 showscale=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=z_pts.real, y=z_pts.imag, mode="markers", name="z = h·λ (this circuit)",
                             marker=dict(symbol="x", size=13, color="#111", line=dict(width=2.5)),
                             hovertemplate="Re = %{x:.4g}<br>Im = %{y:.4g}<extra>h·λ</extra>"))
    fig = _base_layout(fig, "Stability regions |R(z)| ≤ 1 (inside each curve)",
                       "Re(z)", "Im(z)", 560)
    fig.update_xaxes(range=[-span, 1.0], zeroline=True)
    fig.update_yaxes(range=[-span * 0.85, span * 0.85], scaleanchor="x", scaleratio=1, zeroline=True)
    fig.update_layout(hovermode="closest")
    return fig


def energy_figure(results: dict, source: str = "Analytical") -> go.Figure:
    """Energy stored in C and L, dissipated in R, and supplied by the source."""
    p = results["params"]
    t = results["t"]
    s = _stride(len(t))
    sol = results[source]
    e = energy(p, t, sol["q"], sol["i"])
    fig = go.Figure()
    for key, name, col in [("W_R", "Dissipated in R (heat)", "#d62728"),
                           ("W_L", "Stored in L (magnetic)", "#ff7f0e"),
                           ("W_C", "Stored in C (electric)", "#1f77b4")]:
        fig.add_trace(go.Scatter(x=t[::s], y=e[key][::s], name=name, stackgroup="one", mode="lines",
                                 line=dict(width=0.6, color=col),
                                 hovertemplate="%{y:.5g} J<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=t[::s], y=e["W_source"][::s], name="Supplied by source = Vs·q",
                             mode="lines", line=dict(color="#111", dash="dash", width=2),
                             hovertemplate="%{y:.5g} J<extra>source</extra>"))
    return _base_layout(fig, f"Energy balance ({source}): source energy = W_C + W_L + W_R",
                        "Time t (s)", "Energy (J)", 440)


def whatif_figure(t, base: dict, mod: dict, key: str, base_label: str, mod_label: str) -> go.Figure:
    lab, unit = QUANTITY[key]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=base[key], name=base_label, mode="lines",
                             line=dict(color="#1f77b4", width=2.4)))
    fig.add_trace(go.Scatter(x=t, y=mod[key], name=mod_label, mode="lines",
                             line=dict(color="#d62728", width=2.4, dash="dash")))
    return _base_layout(fig, f"What-if comparison: {lab}", "Time t (s)", f"({unit})", 430)


def side_by_side_figure(results: dict, key: str = "vc") -> go.Figure:
    """One panel per numerical method, each against the analytical curve."""
    methods = results["methods"]
    fig = make_subplots(rows=1, cols=len(methods), shared_yaxes=True,
                        subplot_titles=methods, horizontal_spacing=0.03)
    t = results["t"]
    s = _stride(len(t))
    for c, m in enumerate(methods, start=1):
        fig.add_trace(go.Scatter(x=t[::s], y=results["Analytical"][key][::s], name="Analytical",
                                 line=dict(color=COLORS["Analytical"], width=2.2),
                                 showlegend=(c == 1)), row=1, col=c)
        fig.add_trace(go.Scatter(x=t[::s], y=results[m][key][::s], name=m,
                                 line=dict(color=COLORS[m], dash=DASH[m], width=2.2)), row=1, col=c)
    lab, unit = QUANTITY[key]
    _base_layout(fig, f"Method comparison: {lab}", "", f"({unit})", 420)
    fig.update_xaxes(title="t (s)")
    return fig


# --------------------------------------------------------------------------
# Static export (Matplotlib) -- works offline without kaleido
# --------------------------------------------------------------------------
def static_png(results: dict, dpi: int = 300) -> bytes:
    """High-resolution 3-panel PNG: vC(t), i(t) and absolute error in vC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p: CircuitParams = results["params"]
    t = results["t"]
    mls = {"Analytical": "-", METHOD_EULER: "--", METHOD_HEUN: ":", METHOD_RK4: "-.",
           METHOD_BRK5: (0, (8, 3))}
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)
    for name in ["Analytical"] + results["methods"]:
        ax[0].plot(t, results[name]["vc"], linestyle=mls[name], color=COLORS[name], lw=1.8, label=name)
        ax[1].plot(t, results[name]["i"], linestyle=mls[name], color=COLORS[name], lw=1.8, label=name)
    for m in results["methods"]:
        e = abs_error(results[m]["vc"], results["Analytical"]["vc"])
        ax[2].semilogy(t[1:], np.where(e[1:] > 0, e[1:], np.nan), color=COLORS[m], lw=1.4, label=m)
    ax[0].axhline(p.Vs, color="grey", lw=0.8, ls=":")
    ax[0].set_ylabel("Capacitor voltage $v_C$ (V)")
    ax[1].set_ylabel("Current $i$ (A)")
    ax[2].set_ylabel("|error| in $v_C$ (V)")
    ax[2].set_xlabel("Time t (s)")
    ch = characteristics(p)
    ax[0].set_title(f"Series RLC step response: Vs={p.Vs:g} V, R={p.R:g} Ω, L={p.L:g} H, "
                    f"C={p.C:g} F, h={p.h:g} s  ({ch['classification']}, ζ={ch['zeta']:.3f})",
                    fontsize=10)
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Live explorer figures
# --------------------------------------------------------------------------
def zeta_gauge(zeta: float) -> go.Figure:
    """Horizontal scale of the damping ratio with the three regions marked."""
    zmax = max(3.4, zeta * 1.15)
    fig = go.Figure()
    for x0, x1, col, name in [(0, 1, "#dbe9f6", "Underdamped"), (1, zmax, "#f1e4f7", "Overdamped")]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, fillcolor=col, line_width=0)
        fig.add_annotation(x=(x0 + min(x1, 2.2)) / 2 if x0 == 1 else 0.5, y=0.5, text=name,
                           showarrow=False, font=dict(size=12, color="#52606d"))
    fig.add_shape(type="line", x0=1, x1=1, y0=-0.1, y1=1.1, line=dict(color="#c47f00", width=2))
    fig.add_annotation(x=1, y=1.25, text="critical (ζ = 1)", showarrow=False,
                       font=dict(size=11, color="#c47f00"))
    fig.add_trace(go.Scatter(x=[zeta], y=[0.5], mode="markers+text", text=[f"ζ = {zeta:.3f}"],
                             textposition="bottom center", marker=dict(symbol="triangle-down", size=18,
                                                                        color="#111"),
                             hoverinfo="skip", showlegend=False))
    fig.update_layout(height=120, margin=dict(l=10, r=10, t=22, b=10), template="plotly_white",
                      xaxis=dict(range=[0, zmax], showgrid=False, title=None),
                      yaxis=dict(visible=False, range=[-0.6, 1.4]))
    return fig


def explorer_figure(res: dict, prev: dict | None, prev_label: str = "") -> go.Figure:
    """vC(t) and i(t) stacked: exact, Euler, Modified Euler, and the previous exact curve."""
    t = res["t"]
    s = _stride(len(t))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Capacitor voltage v<sub>C</sub>(t)", "Current i(t)"))
    for row, key, unit in [(1, "vc", "V"), (2, "i", "A")]:
        if prev is not None:
            fig.add_trace(go.Scatter(x=prev["t"][::s], y=prev[key][::s], name=prev_label,
                                     line=dict(color="#b8c2cc", width=3), showlegend=(row == 1),
                                     hovertemplate=f"%{{y:.5g}} {unit}<extra>previous</extra>"), row=row, col=1)
        for name in ["Analytical"] + [m for m in res["methods"]]:
            fig.add_trace(go.Scatter(x=t[::s], y=res[name][key][::s], name=name,
                                     line=dict(color=COLORS[name], dash=DASH[name], width=WIDTH[name]),
                                     showlegend=(row == 1),
                                     hovertemplate=f"%{{y:.5g}} {unit}<extra>{name}</extra>"), row=row, col=1)
    p = res["params"]
    fig.add_hline(y=p.Vs, line=dict(color="#7b8794", dash="dot", width=1), row=1, col=1)
    _base_layout(fig, "", "", "", 560)
    fig.update_layout(margin=dict(l=60, r=20, t=30, b=40))
    fig.update_yaxes(title_text="Voltage (V)", row=1, col=1)
    fig.update_yaxes(title_text="Current (A)", row=2, col=1)
    fig.update_xaxes(title_text="Time t (s)", row=2, col=1)
    return fig


def experiments_compare_figure(param_sets: dict) -> go.Figure:
    """Exact v_C for several parameter sets on one plot (guided experiments 1-3)."""
    fig = go.Figure()
    palette = ["#1f77b4", "#c47f00", "#9467bd", "#2ca02c"]
    T = max(p.T for p in param_sets.values())
    t = np.linspace(0, T, 2001)
    for k, (label, p) in enumerate(param_sets.items()):
        sol = analytical_rlc(p, t)
        fig.add_trace(go.Scatter(x=t, y=sol["vc"], name=label, mode="lines",
                                 line=dict(color=palette[k % 4], width=2.4)))
    fig.add_hline(y=list(param_sets.values())[0].Vs, line=dict(color="#7b8794", dash="dot", width=1))
    return _base_layout(fig, "The three damping experiments compared (exact solution)",
                        "Time t (s)", "v_C (V)", 420)
