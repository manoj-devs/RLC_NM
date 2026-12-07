"""
app.py -- Interactive Simulation of Transient Response in Series RLC Circuits
=============================================================================
Streamlit user interface. All numerical work lives in core/; this file only
collects inputs, calls the solvers and displays the results.

Run with:   python -m streamlit run app.py
"""

from __future__ import annotations

import os

# Limit NumPy's OpenBLAS to one thread BEFORE numpy is imported. On some Windows
# laptops OpenBLAS otherwise reserves memory for every CPU core and fails with
# "OpenBLAS error: Memory allocation still failed". This app's solvers are simple
# loops, so one BLAS thread costs nothing in speed.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.circuit_model import (CircuitParams, DEFAULTS, characteristics, validate_params,
                                stability_report, time_grid, CRITICAL_TOL)
from core.analytical_solution import analytical_rlc
from core.error_analysis import (ALL_METHODS, CORE_METHODS, EXTRA_METHODS, METHOD_EULER, METHOD_HEUN,
                                 ORDER, EVALS_PER_STEP, run_simulation, error_table,
                                 results_dataframe, timestep_experiment, response_metrics,
                                 error_metrics, energy, step_details, SOLVERS, ROUNDOFF_FLOOR)
from core.runge_kutta import stability_polynomial
from components.circuit_diagram import circuit_svg, circuit_img_html, si
from components.circuit_3d import build_payload, circuit_lab_html
from components import plots
from components.dashboard import (inject_css, page_title, tag, fmt, observation,
                                  generate_insights, summary_text)
from components.explain import (scope_lines, damping_reason, explain_change, conclusions,
                                EXPERIMENTS, experiment_observations)

st.set_page_config(page_title="RLC Transient Simulator", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

# ---------------------------------------------------------------------------
# Optional: your details, shown on the Overview page and in the summary file.
# Leave a value empty ("") to hide it.
# ---------------------------------------------------------------------------
PROJECT_INFO = {
    "Course": "Numerical Methods",
    "Student": "",
    "Register number": "",
    "Guide": "",
}

# ---------------------------------------------------------------------------
# Parameter specifications (used for the configuration widgets)
# ---------------------------------------------------------------------------
PARAM_SPECS = {
    "Vs": dict(label="Supply voltage Vs", unit="V", smin=-50.0, smax=100.0, step=0.5,
               fmt="%.3f", help="Amplitude of the DC step applied at t = 0."),
    "R": dict(label="Resistance R", unit="Ω", smin=0.1, smax=200.0, step=0.1,
              fmt="%.3f", help="Series resistance. Controls damping: α = R/(2L)."),
    "L": dict(label="Inductance L", unit="H", smin=0.01, smax=10.0, step=0.01,
              fmt="%.4f", help="Series inductance. ω₀ = 1/√(LC)."),
    "C": dict(label="Capacitance C", unit="F", smin=0.0001, smax=0.1, step=0.0001,
              fmt="%.6f", help="Series capacitance. Steady-state charge = C·Vs."),
    "T": dict(label="Simulation duration T", unit="s", smin=0.1, smax=20.0, step=0.1,
              fmt="%.3f", help="Length of the simulated time window starting at t = 0."),
    "h": dict(label="Time step h", unit="s", smin=None, smax=None, step=0.0001,
              fmt="%.6f", help="Step size of the numerical methods. Smaller h is more accurate but needs more steps."),
}
H_OPTIONS = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]

PRESETS = {
    "Underdamped (R = 4 Ω)": dict(Vs=10.0, R=4.0, L=1.0, C=0.01, T=2.0, h=0.001),
    "Critically damped (R = 20 Ω)": dict(Vs=10.0, R=20.0, L=1.0, C=0.01, T=2.0, h=0.001),
    "Overdamped (R = 60 Ω)": dict(Vs=10.0, R=60.0, L=1.0, C=0.01, T=3.0, h=0.001),
    "High Q (R = 1 Ω)": dict(Vs=10.0, R=1.0, L=1.0, C=0.01, T=6.0, h=0.0005),
    "Euler unstable (h = 0.06 s)": dict(Vs=10.0, R=4.0, L=1.0, C=0.01, T=4.0, h=0.06),
}

PAGES = [
    "Overview",
    "Live Explorer",
    "Guided Experiments",
    "Circuit Setup",
    "Circuit Lab (3D)",
    "Run Simulation",
    "Responses",
    "Damping Analysis",
    "Error Analysis",
    "Time-Step Study",
    "Stability",
    "Step-by-Step Calculation",
    "What-if & Comparison",
    "Data & Export",
    "Validation",
]

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
ss = st.session_state
if "params" not in ss:
    ss.params = dict(DEFAULTS)
if "core_choice" not in ss:
    ss.core_choice = "Both"           # main comparison: Euler vs Modified Euler
if "advanced" not in ss:
    ss.advanced = False               # RK4 / Butcher RK5 are optional
CORE_CHOICES = {"Both": CORE_METHODS, "Euler only": [METHOD_EULER],
                "Modified Euler only": [METHOD_HEUN]}


def selected_methods() -> list[str]:
    return list(CORE_CHOICES[ss.core_choice]) + (list(EXTRA_METHODS) if ss.advanced else [])


ss.methods = selected_methods()
if "auto_run" not in ss:
    ss.auto_run = True


def current_params() -> CircuitParams:
    return CircuitParams(**{k: float(v) for k, v in ss.params.items()})


def _run_key():
    return (tuple(sorted(ss.params.items())), tuple(ss.methods))


def do_run() -> None:
    """Run the simulation with the current parameters and store the result."""
    p = current_params()
    errs = validate_params(p)
    if errs or not ss.methods:
        ss.run_error = errs or ["Select at least one numerical method."]
        return
    ss.run_error = None
    ss.results = run_simulation(p, [m for m in ALL_METHODS if m in ss.methods])
    ss.results_key = _run_key()


def set_params(values: dict) -> None:
    """Callback used by presets and reset: update canonical values + widgets."""
    ss.params.update(values)
    for k in values:
        for prefix in ("ni_", "sl_"):
            ss.pop(prefix + k, None)          # widgets re-read the canonical value
    ss.pop("ts_results", None)
    do_run()


def reset_defaults() -> None:
    ss.core_choice, ss.advanced = "Both", False
    ss.methods = selected_methods()
    for k in ("w_core", "w_adv"):
        ss.pop(k, None)
    set_params(dict(DEFAULTS))


if "results" not in ss:
    do_run()

P = current_params()
P_ERRORS = validate_params(P)
# Remember the previous parameter set so the app can explain what changed.
_key = tuple(sorted(ss.params.items()))
if ss.get("snap_key") != _key:
    if ss.get("snap_key") is not None and not validate_params(ss.snap_params):
        ss.prev_params = ss.snap_params
    ss.snap_params, ss.snap_key = P, _key
PREV = ss.get("prev_params")
CH = characteristics(P) if not P_ERRORS else None
stale = ss.get("results_key") != _run_key()
if stale and ss.auto_run and not P_ERRORS and ss.methods:
    do_run()
    stale = False
R = ss.get("results")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**RLC Transient Simulator**")
    st.caption("Euler vs Modified Euler (Heun), checked against the exact solution")
    page = st.radio("Section", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    if P_ERRORS:
        st.error("Invalid parameters — see Circuit Setup.")
    else:
        st.markdown(f"**{CH['classification']}** &nbsp; ζ = {CH['zeta']:.4f}")
        st.caption(f"Vs {si(P.Vs, 'V')} · R {si(P.R, 'Ω')} · L {si(P.L, 'H')} · "
                   f"C {si(P.C, 'F')} · T {P.T:g} s · h {P.h:g} s")
    if R is None:
        st.warning("No results yet.")
    elif stale:
        st.warning("Results are out of date.")
    else:
        st.success("Results are up to date.")
    st.button("Run simulation", on_click=do_run, type="primary", width="stretch",
              disabled=bool(P_ERRORS), key="run_sidebar")
    st.toggle("Re-run automatically when inputs change", key="auto_run")


def need_results() -> bool:
    """Show a message and return False if there is nothing to plot."""
    if ss.get("run_error"):
        st.error("The last run was rejected:\n\n" + "\n".join("• " + e for e in ss.run_error))
    if R is None:
        st.info("No results yet. Fix any parameter errors and press **Run simulation**.")
        return False
    if stale:
        st.warning("These results are from the previous run; the inputs have changed since. "
                   "Press **Run simulation** in the sidebar to update.")
    return True


def chart(fig, name: str) -> None:
    st.plotly_chart(fig, width="stretch", config=plots.plot_config(name))


def rp() -> CircuitParams:
    """Parameters of the stored results (may differ from the inputs if stale)."""
    return R["params"]


def num_cols(df: pd.DataFrame, fmt_str: str = "%.4e", skip=("Method",)) -> dict:
    return {c: st.column_config.NumberColumn(format=fmt_str) for c in df.columns if c not in skip}


# ===========================================================================
# OVERVIEW
# ===========================================================================
def page_overview():
    page_title("Transient Response of a Series RLC Circuit",
               "Euler's method versus the Modified Euler (Heun) method, both checked against the "
               "exact analytical solution. RK4 and Butcher's RK5 are available as an optional "
               "advanced comparison.")
    info = {k: v for k, v in PROJECT_INFO.items() if v}
    if info:
        st.caption("  ·  ".join(f"{k}: {v}" for k, v in info.items()))
    if P_ERRORS:
        st.error("Current parameters are invalid:\n\n" + "\n".join("• " + e for e in P_ERRORS))
        return
    c = st.columns(6)
    c[0].metric("Supply voltage Vs", f"{fmt(P.Vs)} V")
    c[1].metric("Resistance R", f"{fmt(P.R)} Ω", help=f"Critical resistance: {CH['R_critical']:.4g} Ω")
    c[2].metric("Inductance L", f"{fmt(P.L)} H")
    c[3].metric("Capacitance C", si(P.C, "F"))
    c[4].metric("Natural frequency ω₀", f"{CH['omega0']:.4g} rad/s", help="ω₀ = 1/√(LC)")
    c[5].metric("Damping ratio ζ", f"{CH['zeta']:.4g}", help="ζ = α/ω₀ = (R/2)√(C/L)")

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Circuit")
        st.markdown(circuit_img_html(circuit_svg(P.Vs, P.R, P.L, P.C, CH["classification"])),
                    unsafe_allow_html=True)
        st.caption("Open **Circuit Lab (3D)** for the animated 3D model driven by the simulation.")
    with right:
        st.subheader("Summary")
        status = ("Up to date" if (R is not None and not stale)
                  else "Out of date — press Run simulation" if R is not None else "Not run")
        st.dataframe(pd.DataFrame({
            "Item": ["Circuit", "Source", "Methods", "Reference", "Damping",
                     "Neper frequency α", "Damped frequency ω_d", "Quality factor Q",
                     "Time steps", "Results"],
            "Value": ["Series RLC, single loop", f"DC step, Vs = {P.Vs:g} V",
                      ", ".join(ss.methods) or "—", "Exact (closed-form) solution",
                      CH["classification"], f"{CH['alpha']:.5g} 1/s",
                      f"{CH['omega_d']:.5g} rad/s" if CH["omega_d"] > 0 else "— (no oscillation)",
                      f"{CH['Q']:.4g}", f"{int(round(P.T / P.h)):,}  (h = {P.h:g} s)", status],
        }), hide_index=True, width="stretch", height=388)

    if R is not None:
        st.subheader("Conclusions for this run")
        for line in conclusions(R):
            observation(line)
        st.subheader("Capacitor voltage")
        chart(plots.response_figure(R, "vc"), "overview_vc")
        with st.expander("Scope of the model (assumptions)", expanded=False):
            st.markdown("\n".join("- " + s for s in scope_lines()))
        st.subheader("Observations")
        st.caption("Generated by fixed rules from the computed numbers.")
        for text, kind in generate_insights(R):
            observation(text, kind)


# ===========================================================================
# CIRCUIT SETUP
# ===========================================================================
def _on_change(src: str, name: str):
    """Keep slider and number box in sync with the canonical value."""
    # The widget value can be missing if another callback in the same rerun
    # (a preset, reset or page change) already cleared it; then keep the
    # canonical value instead of crashing.
    value = ss.get(src + name)
    if value is None:
        return
    try:
        ss.params[name] = float(value)
    except (TypeError, ValueError):
        return
    ss.pop(("sl_" if src == "ni_" else "ni_") + name, None)


def _param_widget(name: str):
    spec = PARAM_SPECS[name]
    val = float(ss.params[name])
    st.markdown(f"{spec['label']} ({spec['unit']})")
    a, b = st.columns([2.2, 1])
    with a:
        if name == "h":
            nearest = min(H_OPTIONS, key=lambda x: abs(math.log(max(val, 1e-12)) - math.log(x)))
            if "sl_h" not in ss:
                ss["sl_h"] = nearest
            st.select_slider("h slider", options=H_OPTIONS, key="sl_h",
                             format_func=lambda x: f"{x:g}", label_visibility="collapsed",
                             on_change=_on_change, args=("sl_", name), help=spec["help"])
        else:
            if "sl_" + name not in ss:
                ss["sl_" + name] = float(min(max(val, spec["smin"]), spec["smax"]))
            st.slider(spec["label"], spec["smin"], spec["smax"], step=spec["step"],
                      key="sl_" + name, label_visibility="collapsed", format=spec["fmt"],
                      on_change=_on_change, args=("sl_", name), help=spec["help"])
    with b:
        if "ni_" + name not in ss:
            ss["ni_" + name] = val
        st.number_input(spec["label"], step=spec["step"], format=spec["fmt"], key="ni_" + name,
                        label_visibility="collapsed", on_change=_on_change, args=("ni_", name),
                        help=spec["help"] + " Any value can be typed; invalid values are rejected.")


# ===========================================================================
# LIVE EXPLORER
# ===========================================================================
def page_explorer():
    page_title("Live Explorer", "Move a slider and watch the classification, the waveforms and the "
               "explanation update. The grey curve is the previous setting, so you can see what changed.")
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        for n in ["R", "L", "C", "Vs"]:
            _param_widget(n)
        st.markdown("Quick settings")
        q = st.columns(3)
        rc = 2 * math.sqrt(P.L / P.C) if not P_ERRORS else 20.0
        q[0].button("ζ = 0.25", on_click=set_params, args=({"R": round(0.25 * rc, 4)},), width="stretch",
                    key="ex_q1", help="Set R to a quarter of the critical value")
        q[1].button("ζ = 1", on_click=set_params, args=({"R": round(rc, 4)},), width="stretch",
                    key="ex_q2", help="Set R to the critical resistance 2√(L/C)")
        q[2].button("ζ = 3", on_click=set_params, args=({"R": round(3 * rc, 4)},), width="stretch",
                    key="ex_q3", help="Set R to three times the critical value")
        st.caption(f"Time step h = {P.h:g} s and duration T = {P.T:g} s are set in Circuit Setup.")
    with right:
        if P_ERRORS:
            for e in P_ERRORS:
                st.error(e)
            return
        st.markdown(f"### {CH['classification']}")
        st.plotly_chart(plots.zeta_gauge(CH["zeta"]), width="stretch", config={"displayModeBar": False})
        c = st.columns(4)
        c[0].metric("ζ", f"{CH['zeta']:.4f}")
        c[1].metric("R_crit = 2√(L/C)", f"{CH['R_critical']:.4g} Ω")
        c[2].metric("ω₀ = 1/√(LC)", f"{CH['omega0']:.4g} rad/s")
        c[3].metric("Overshoot (theory)", f"{CH['overshoot_pct']:.2f} %")
        n_steps = int(round(P.T / P.h))
        res = run_simulation(P, CORE_METHODS if n_steps <= 200_000 else [])
        prev = None
        label = ""
        if PREV is not None and PREV != P:
            prev = analytical_rlc(PREV, time_grid(P.T, P.h))
            changed = [k for k in ("Vs", "R", "L", "C") if getattr(PREV, k) != getattr(P, k)]
            label = "Previous (" + ", ".join(f"{k} = {getattr(PREV, k):g}" for k in changed) + ")" \
                if changed else "Previous setting"
        chart(plots.explorer_figure(res, prev, label), "live_explorer")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Why the circuit behaves this way")
        observation(damping_reason(P))
    with b:
        st.subheader("What changed")
        msgs = explain_change(PREV, P) if PREV is not None else []
        if msgs:
            for m in msgs:
                observation(m)
        else:
            st.caption("Move a slider to see an explanation of the change.")
    if res["methods"]:
        st.subheader("Numerical result at this setting")
        for line in conclusions(res)[1:3]:
            observation(line)


# ===========================================================================
# GUIDED EXPERIMENTS
# ===========================================================================
def page_experiments():
    page_title("Guided Experiments", "Predict, run, observe, conclude. Each experiment sets the "
               "circuit for you, runs Euler and Modified Euler, and explains what happened.")
    if "exp_done" not in ss:
        ss.exp_done = {}
    titles = [e["title"] for e in EXPERIMENTS]
    sel = st.radio("Experiment", titles, key="exp_sel", label_visibility="collapsed")
    exp = EXPERIMENTS[titles.index(sel)]
    pe = CircuitParams(**exp["params"])
    che = characteristics(pe)

    st.markdown(f"**Aim.** {exp['objective']}")
    st.dataframe(pd.DataFrame([{"Vs (V)": pe.Vs, "R (Ω)": pe.R, "L (H)": pe.L, "C (F)": pe.C,
                                "T (s)": pe.T, "h (s)": pe.h, "R_crit (Ω)": round(che["R_critical"], 4)}]),
                 hide_index=True, width="stretch")

    st.markdown("**Step 1 — Predict.** " + exp["question"])
    pred = st.radio("Your prediction", exp["options"], index=None, key="pred_" + exp["id"],
                    label_visibility="collapsed")

    def _run_exp():
        ss.core_choice, ss.advanced = "Both", False
        for k in ("w_core", "w_adv"):
            ss.pop(k, None)
        ss.methods = selected_methods()
        set_params(dict(exp["params"]))
        ss.exp_done[exp["id"]] = True

    st.markdown("**Step 2 — Run.**")
    st.button(f"Run {exp['title'].split(':')[0]}", type="primary", on_click=_run_exp,
              key="run_" + exp["id"])
    done = ss.exp_done.get(exp["id"]) and R is not None and R["params"] == pe and not stale
    if not done:
        if ss.exp_done.get(exp["id"]):
            st.info("The circuit has been changed since this experiment ran. Press Run again.")
        st.caption("This sets the circuit to the values above (your main settings will change).")
    else:
        st.markdown("**Step 3 — Observe.**")
        chart(plots.response_figure(R, "vc"), "experiment_" + exp["id"])
        for o in experiment_observations(exp, R):
            observation(o)
        st.markdown("**Step 4 — Conclude.**")
        if pred is not None:
            ok = exp["options"].index(pred) == exp["answer"]
            (st.success if ok else st.warning)(
                ("Your prediction was correct. " if ok else
                 f"Your prediction was not what happened. The result was: "
                 f"\"{exp['options'][exp['answer']]}\". "))
        observation("<b>Explanation.</b> " + exp["theory"])
        for line in conclusions(R):
            observation(line)

    st.divider()
    st.subheader("Compare the three damping experiments")
    chart(plots.experiments_compare_figure({
        f"Exp 1: R = {EXPERIMENTS[0]['params']['R']:g} Ω (underdamped)": CircuitParams(**EXPERIMENTS[0]["params"]),
        f"Exp 2: R = {EXPERIMENTS[1]['params']['R']:g} Ω (critical)": CircuitParams(**EXPERIMENTS[1]["params"]),
        f"Exp 3: R = {EXPERIMENTS[2]['params']['R']:g} Ω (overdamped)": CircuitParams(**EXPERIMENTS[2]["params"]),
    }), "experiments_compare")
    st.caption("Same L, C and Vs; only R changes. All three end at Vs: R decides how they get there.")



def page_setup():
    page_title("Circuit Setup", "Use the slider for quick changes or type an exact value in the box. "
               "The box also accepts values outside the slider range.")
    st.markdown("**Presets**")
    pc = st.columns(len(PRESETS) + 1)
    for col, (name, vals) in zip(pc, PRESETS.items()):
        col.button(name, on_click=set_params, args=(vals,), width="stretch", key="pre_" + name)
    pc[-1].button("Reset to defaults", on_click=reset_defaults, width="stretch", key="reset_cfg")

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.subheader("Circuit")
        for n in ["Vs", "R", "L", "C"]:
            _param_widget(n)
    with g2:
        st.subheader("Solver")
        for n in ["T", "h"]:
            _param_widget(n)
        p = current_params()
        errs = validate_params(p)
        st.subheader("Live check")
        if errs:
            for e in errs:
                st.error(e)
        else:
            ch = characteristics(p)
            stab = stability_report(p)
            st.markdown(f"Classification: **{ch['classification']}**")
            m = st.columns(3)
            m[0].metric("ζ", f"{ch['zeta']:.4f}")
            m[1].metric("ω₀ (rad/s)", f"{ch['omega0']:.4g}")
            m[2].metric("Steps N", f"{int(round(p.T / p.h)):,}")
            m = st.columns(3)
            m[0].metric("R_crit (Ω)", f"{ch['R_critical']:.4g}")
            m[1].metric("α (1/s)", f"{ch['alpha']:.4g}")
            m[2].metric("Euler stable if h <", f"{stab['h_max_euler']:.4g} s")
            bad = [mm for mm in ALL_METHODS if not stab["stable"][mm]]
            if bad:
                st.warning(f"At h = {p.h:g} s these methods are unstable and will diverge: "
                           + ", ".join(bad) + ".")
            if abs(p.T / p.h - round(p.T / p.h)) > 1e-6:
                st.info(f"T is not a whole multiple of h; the run ends at {round(p.T / p.h) * p.h:g} s.")
            if p.Vs == 0:
                st.info("Vs = 0 V: with zero initial conditions the response is zero everywhere.")
    st.caption("Rule: R, L, C, T and h must be greater than zero and h < T. Vs may be negative.")

    if not P_ERRORS:
        st.subheader("Schematic and equations")
        a, b = st.columns([1.1, 1], gap="large")
        with a:
            st.markdown(circuit_img_html(circuit_svg(P.Vs, P.R, P.L, P.C, CH["classification"]), 760),
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({
                "Component": ["DC source", "Resistor", "Inductor", "Capacitor"],
                "Value": [si(P.Vs, "V"), si(P.R, "Ω"), si(P.L, "H"), si(P.C, "F")],
                "Voltage": ["Vs", "R·i", "L·di/dt", "q/C"],
                "At DC steady state": ["Vs", "0 (i = 0)", "0 (acts as a wire)", "Vs (acts as an open switch)"],
            }), hide_index=True, width="stretch")
        with b:
            st.markdown("Kirchhoff's Voltage Law")
            st.latex(r"V_s = R\,i + L\frac{di}{dt} + \frac{q}{C}")
            st.markdown("State equations solved numerically")
            st.latex(r"\frac{dq}{dt} = i, \qquad \frac{di}{dt} = \frac{V_s - R\,i - q/C}{L}, \qquad q(0)=i(0)=0")
            st.markdown("Characteristic equation")
            st.latex(r"s^2 + \frac{R}{L}s + \frac{1}{LC} = 0 \;\Rightarrow\; s_{1,2} = -\alpha \pm \sqrt{\alpha^2-\omega_0^2}")
            st.latex(rf"\alpha = \tfrac{{R}}{{2L}} = {CH['alpha']:.4g}\ \mathrm{{s^{{-1}}}},\quad "
                     rf"\omega_0 = \tfrac{{1}}{{\sqrt{{LC}}}} = {CH['omega0']:.4g}\ \mathrm{{rad/s}},\quad "
                     rf"\zeta = {CH['zeta']:.4g}")


# ===========================================================================
# CIRCUIT LAB (3D)
# ===========================================================================
def page_lab():
    page_title("Circuit Lab",
               "3D model and animated schematic driven by the simulated data. Press Play, drag the "
               "time slider, rotate the board with the mouse, or click the small graph to jump in time.")
    if not need_results():
        return
    p = rp()
    a, b, c = st.columns([1.3, 1, 1])
    sources = ["Analytical"] + R["methods"]
    src = a.selectbox("Solution to animate", sources, key="lab_src",
                      help="Try a method at a large h (e.g. the 'Euler unstable' preset) to see it go wrong.")
    start = b.radio("Start in", ["3D model", "Schematic"], horizontal=True, key="lab_view")
    c.markdown(f"<div class='small' style='padding-top:30px'>{tag(characteristics(p)['classification'])} "
               f"&nbsp; R = {si(p.R, 'Ω')}, L = {si(p.L, 'H')}, C = {si(p.C, 'F')}</div>",
               unsafe_allow_html=True)
    payload = build_payload(R[src], p, src, characteristics(p)["classification"])
    html = circuit_lab_html(payload, "3d" if start == "3D model" else "2d", 760)
    if hasattr(st, "iframe"):            # newer Streamlit
        st.iframe(html, height=772)
    else:                                # older Streamlit
        components.html(html, height=772, scrolling=False)
    with st.expander("What the animation shows"):
        st.markdown(
            "- **Moving dots**: conventional current. Their speed and direction follow the computed i(t).\n"
            "- **Resistor glow**: power turned into heat, R·i².\n"
            "- **Rings around the coil**: strength of the inductor's magnetic field, which is proportional to |i|.\n"
            "- **Capacitor glow and the + / − signs**: stored charge and voltage v_C.\n"
            "- **Glowing wires and arrows**: the brighter the wire, the larger the current; the arrows flip "
            "when the current reverses.\n"
            "- **Capacitor sleeve**: how charged the capacitor is (blue). It turns orange when the charge "
            "goes above its final value C·Vs, which is the overshoot.\n"
            "- **Columns (Bars menu)**: *energy* shows heat dissipated in R so far and the energy stored in L "
            "and C; *voltage* shows V_R, V_L and V_C, which add up to Vs (Kirchhoff's Voltage Law). "
            "V_L is computed from the data as L·di/dt, so the KVL sum in the panel is a real check.\n"
            "- **What is happening now**: a plain-language description of the current phase of the transient.\n"
            "- The resistor's colour bands are the real colour code for the chosen R.")


# ===========================================================================
# RUN SIMULATION
# ===========================================================================
def page_run():
    page_title("Run Simulation", "Choose the methods, run, and check the solver set-up.")
    if "w_core" not in ss:
        ss.w_core = ss.core_choice
    if "w_adv" not in ss:
        ss.w_adv = ss.advanced

    def _set_methods():
        ss.core_choice = ss.get("w_core", ss.core_choice)
        ss.advanced = ss.get("w_adv", ss.advanced)
        ss.methods = selected_methods()

    st.radio("Main comparison", list(CORE_CHOICES), key="w_core", horizontal=True,
             on_change=_set_methods,
             format_func=lambda k: {"Both": "Euler and Modified Euler", "Euler only": "Euler only",
                                    "Modified Euler only": "Modified Euler only"}[k])
    st.checkbox("Also run the advanced comparison (RK4 and Butcher RK5) — optional", key="w_adv",
                on_change=_set_methods,
                help="Not part of the project's main question. Shows where Euler and Modified Euler "
                     "sit compared with higher-order methods.")
    c = st.columns([1, 1, 3])
    c[0].button("Run simulation", on_click=do_run, type="primary", width="stretch",
                disabled=bool(P_ERRORS), key="run_main")
    c[1].button("Reset to defaults", on_click=reset_defaults, width="stretch", key="reset_main")

    if P_ERRORS:
        st.error("Cannot run — invalid parameters:\n\n" + "\n".join("• " + e for e in P_ERRORS))
        return
    if R is None:
        st.info("Not run yet.")
    elif stale:
        st.warning("Inputs or method selection changed since the last run. Press **Run simulation**.")
    else:
        n = len(R["t"]) - 1
        st.success(f"Run complete: {n:,} time steps for {len(R['methods'])} method(s) plus the exact "
                   "solution.  " + " · ".join(f"{m}: {1000 * R['timing'][m]:.1f} ms" for m in R["methods"]))

    stab = stability_report(P)
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Parameters")
        st.dataframe(pd.DataFrame({
            "Parameter": ["Vs", "R", "L", "C", "Duration T", "Time step h", "Steps N",
                          "q(0)", "i(0)"],
            "Value": [f"{P.Vs:g} V", f"{P.R:g} Ω", f"{P.L:g} H", f"{P.C:g} F", f"{P.T:g} s",
                      f"{P.h:g} s", f"{int(round(P.T / P.h)):,}", "0 C", "0 A"],
        }), hide_index=True, width="stretch")
    with b:
        st.subheader("Stability at this h")
        st.dataframe(pd.DataFrame({
            "Method": ALL_METHODS,
            "Order": [ORDER[m] for m in ALL_METHODS],
            "Slopes / step": [EVALS_PER_STEP[m] for m in ALL_METHODS],
            "max |R(hλ)|": [f"{stab['gains'][m]:.6f}" for m in ALL_METHODS],
            "Largest stable h (s)": [f"{stab['h_max'][m]:.4g}" for m in ALL_METHODS],
            "Status": ["Stable" if stab["stable"][m] else "UNSTABLE" for m in ALL_METHODS],
        }), hide_index=True, width="stretch")
        lam = stab["eigenvalues"]
        st.caption("Eigenvalues of the system matrix λ = " +
                   ", ".join(f"{z.real:.4g}{z.imag:+.4g}j" for z in lam) +
                   ". A method is stable when |R(hλ)| ≤ 1 for every λ.")

    st.subheader("Algorithms")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Euler** — order 1, one slope per step")
        st.latex(r"q_{n+1} = q_n + h\, i_n,\qquad i_{n+1} = i_n + h\,\frac{V_s - R i_n - q_n/C}{L}")
        st.markdown("**RK4** — order 4, four slopes per step")
        st.latex(r"y_{n+1} = y_n + \tfrac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)")
    with b:
        st.markdown("**Modified Euler (Heun / explicit trapezoidal)** — order 2, two slopes per step")
        st.latex(r"k_1 = f(t_n, y_n),\; y_p = y_n + h k_1,\; k_2 = f(t_n + h, y_p),\; "
                 r"y_{n+1} = y_n + \tfrac{h}{2}(k_1 + k_2)")
        st.markdown("**Butcher RK5** — order 5, six slopes per step")
        st.latex(r"y_{n+1} = y_n + \tfrac{h}{90}(7k_1 + 32k_3 + 12k_4 + 32k_5 + 7k_6)")
    st.caption("y = [q, i]. Each method updates charge and current together from the same state.")


# ===========================================================================
# RESPONSES (voltage, current, charge, energy)
# ===========================================================================
def _probe(key: str, unit: str):
    """Read every method's value at any instant."""
    t = R["t"]
    tq = st.slider("Read values at time t (s)", 0.0, float(t[-1]), float(0.25 * t[-1]),
                   step=float(R["params"].h), format="%.4f", key="probe_" + key)
    k = min(max(int(round(tq / R["params"].h)), 0), len(t) - 1)
    ex = R["Analytical"][key][k]
    rows = [{"Solution": "Analytical", "Value": f"{ex:.8g} {unit}", "Error": "—"}]
    for m in R["methods"]:
        v = R[m][key][k]
        rows.append({"Solution": m, "Value": f"{v:.8g} {unit}", "Error": f"{v - ex:+.3e} {unit}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Values at t = {t[k]:.4f} s (time step {k:,}).")


def page_responses():
    page_title("Responses", "Zoom by dragging, double-click to reset, click a legend entry to hide or "
               "show a curve. The camera icon saves a high-resolution PNG.")
    if not need_results():
        return
    tv, ti, tq, te = st.tabs(["Capacitor voltage", "Current", "Charge", "Energy"])
    with tv:
        chart(plots.response_figure(R, "vc"), "voltage_response")
        rm = response_metrics(R["t"], R["Analytical"]["vc"], rp().Vs)
        c = st.columns(4)
        c[0].metric("Peak v_C (exact)", f"{fmt(rm['peak_v'])} V")
        c[1].metric("Overshoot", f"{fmt(rm['overshoot_pct'], 3)} %")
        c[2].metric("Rise time 10–90 %", f"{fmt(rm['rise_time'])} s")
        c[3].metric("Settling time ±2 %", f"{fmt(rm['settling_time'])} s" if rm["settling_time"] is not None
                    else "not settled")
        _probe("vc", "V")
    with ti:
        chart(plots.response_figure(R, "i"), "current_response")
        ex = R["Analytical"]["i"]
        k = int(np.argmax(np.abs(ex)))
        c = st.columns(3)
        c[0].metric("Peak |i| (exact)", f"{abs(ex[k]):.5g} A")
        c[1].metric("Time of peak current", f"{R['t'][k]:.4g} s")
        c[2].metric("Current at end of run", f"{ex[-1]:.3e} A")
        _probe("i", "A")
    with tq:
        chart(plots.response_figure(R, "q"), "charge_response")
        st.caption(f"Final charge approaches C·Vs = {rp().C * rp().Vs:.5g} C.")
    with te:
        src = st.selectbox("Solution", ["Analytical"] + R["methods"], key="en_src")
        chart(plots.energy_figure(R, src), "energy_balance")
        p = rp()
        rows = []
        for name in ["Analytical"] + R["methods"]:
            e = energy(p, R["t"], R[name]["q"], R[name]["i"])
            rows.append({"Solution": name, "Source energy at end (J)": e["W_source"][-1],
                         "Stored in C (J)": e["W_C"][-1], "Stored in L (J)": e["W_L"][-1],
                         "Heat in R (J)": e["W_R"][-1],
                         "Max imbalance (J)": float(np.max(np.abs(e["imbalance"])))})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch", column_config=num_cols(df, "%.5g", ("Solution",)))
        st.caption("The source delivers Vs·q. At steady state exactly half of it is stored in the "
                   "capacitor (C·Vs²/2) and the other half has been turned into heat in R, whatever "
                   "the value of R. The imbalance column is a numerical check of energy conservation.")


# ===========================================================================
# DAMPING
# ===========================================================================
def page_damping():
    page_title("Damping Analysis", "Change R here to see how the response changes. "
               "This does not alter the main settings unless you apply it.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    rc = CH["R_critical"]
    rmax = float(max(3 * rc, P.R * 1.5))
    r_try = st.slider("Resistance R (Ω)", 0.01, rmax, float(min(P.R, rmax)), step=rmax / 1000,
                      key="damp_R")
    pt = P.replace(R=r_try)
    ch = characteristics(pt)
    c = st.columns(6)
    c[0].metric("Classification", ch["classification"])
    c[1].metric("ζ = α/ω₀", f"{ch['zeta']:.4f}")
    c[2].metric("α (1/s)", f"{ch['alpha']:.4g}")
    c[3].metric("ω₀ (rad/s)", f"{ch['omega0']:.4g}")
    c[4].metric("ω_d (rad/s)", f"{ch['omega_d']:.4g}" if ch["omega_d"] > 0 else "—")
    c[5].metric("R_crit (Ω)", f"{rc:.4g}")
    st.caption(f"Critical damping is detected when |ζ − 1| < {CRITICAL_TOL:g} "
               "(a tolerance, not exact floating-point equality).")

    fam = {f"Selected R = {r_try:.4g} Ω": r_try,
           f"R = {0.25 * rc:.4g} Ω (ζ = 0.25)": 0.25 * rc,
           f"R = {rc:.4g} Ω (ζ = 1)": rc,
           f"R = {3 * rc:.4g} Ω (ζ = 3)": 3 * rc}
    a, b = st.columns([1.7, 1])
    with a:
        chart(plots.damping_family_figure(P, fam, "vc"), "damping_family")
    with b:
        chart(plots.poles_figure(pt), "s_plane")

    sol = analytical_rlc(pt, np.linspace(0, P.T, 4001))
    rm = response_metrics(sol["t"], sol["vc"], P.Vs)
    st.dataframe(pd.DataFrame({
        "Quantity": ["Roots s₁, s₂", "Quality factor Q = 1/(2ζ)", "Envelope time constant 1/α",
                     "Peak time (theory, π/ω_d)", "Overshoot (theory)", "Overshoot (measured)",
                     "Settling time ±2 % (measured)"],
        "Value": [", ".join(f"{z.real:.4g}{z.imag:+.4g}j" for z in ch["roots"]), f"{ch['Q']:.4g}",
                  f"{ch['tau_env']:.4g} s", f"{ch['t_peak']:.4g} s" if ch["t_peak"] else "— (no peak)",
                  f"{ch['overshoot_pct']:.3f} %", f"{fmt(rm['overshoot_pct'], 4)} %",
                  f"{rm['settling_time']:.4g} s" if rm["settling_time"] is not None
                  else f"not settled within {P.T:g} s"],
    }), hide_index=True, width="stretch")
    with st.expander("How to read this"):
        st.markdown(
            "- **Underdamped (ζ < 1):** complex roots. The voltage overshoots Vs and oscillates at ω_d "
            "inside a decaying envelope e^(−αt).\n"
            "- **Critically damped (ζ = 1):** a repeated real root −α. Fastest approach without overshoot.\n"
            "- **Overdamped (ζ > 1):** two real negative roots. No overshoot; the slower root makes the "
            "response sluggish as R grows.\n"
            "- In every case v_C → Vs and i → 0 at DC steady state, because the capacitor blocks DC.")
    if st.button("Apply this R to the main settings", key="apply_R"):
        set_params({"R": float(r_try)})
        st.rerun()


# ===========================================================================
# ERROR ANALYSIS
# ===========================================================================
def page_errors():
    page_title("Error Analysis", "Absolute error |numerical − exact| at every time step, with "
               "summary metrics. The exact analytical solution is the reference.")
    if not need_results():
        return
    st.latex(r"e_n = |y_n - y(t_n)|,\quad \max_n e_n,\quad "
             r"\text{MAE} = \frac{1}{N+1}\sum e_n,\quad \text{RMSE} = \sqrt{\frac{1}{N+1}\sum e_n^2}")
    tbl = error_table(R)
    cfg = num_cols(tbl, "%.4e", ("Method", "Order", "Slope evals", "Run time (ms)"))
    cfg["Run time (ms)"] = st.column_config.NumberColumn(format="%.2f")
    cfg["Slope evals"] = st.column_config.NumberColumn(format="%d")
    st.dataframe(tbl, hide_index=True, width="stretch", column_config=cfg)
    if METHOD_EULER in R["methods"] and METHOD_HEUN in R["methods"]:
        e1 = R["errors"][METHOD_EULER]["vc"]["rmse"]
        e2 = R["errors"][METHOD_HEUN]["vc"]["rmse"]
        c = st.columns(3)
        c[0].metric("Euler RMSE (v_C)", f"{e1:.3e} V")
        c[1].metric("Modified Euler RMSE (v_C)", f"{e2:.3e} V")
        c[2].metric("Euler ÷ Modified Euler", f"{e1 / e2:,.1f} ×" if e2 > 0 else "—")
    a, b = st.columns([1, 1])
    key = a.radio("Quantity", ["vc", "i", "q"], horizontal=True, key="err_q",
                  format_func=lambda k: {"vc": "Capacitor voltage", "i": "Current", "q": "Charge"}[k])
    log_y = b.toggle("Logarithmic error axis", value=True, key="err_log")
    chart(plots.error_figure(R, key, log_y), "error_" + key)
    st.subheader("Conclusions")
    for line in conclusions(R):
        observation(line)
    st.caption("On the log axis Butcher RK5 can reach about 1e-13 to 1e-15. That is the "
               "floating-point round-off level of double precision, not a further gain in accuracy.")
    for m in R["methods"]:
        if not R["errors"][m]["finite"]:
            st.error(f"{m} produced non-finite values (overflow). The method is unstable at this h.")


# ===========================================================================
# TIME-STEP STUDY
# ===========================================================================
def page_timestep():
    page_title("Time-Step Study", "Same R, L, C, Vs and duration; only h changes. Shows how accuracy "
               "and computational work depend on the step size, and measures each method's order.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    options = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
    hs = st.multiselect("Time steps (s)", options, default=[0.02, 0.01, 0.005, 0.001, 0.0005],
                        format_func=lambda x: f"{x:g}", key="ts_hs")
    ms = st.multiselect("Methods", ALL_METHODS, default=list(CORE_METHODS) + (list(EXTRA_METHODS) if ss.advanced else []),
                        key="ts_ms", help="RK4 and Butcher RK5 are optional advanced comparisons.")
    hs = [h for h in hs if h < P.T]
    first_visit = "ts_results" not in ss and len(hs) >= 2 and bool(ms)
    if st.button("Run time-step study", type="primary", key="ts_run",
                 disabled=len(hs) < 2 or not ms) or first_visit:
        with st.spinner("Running each method for each step size…"):
            ss.ts_results = (timestep_experiment(P, hs, [m for m in ALL_METHODS if m in ms]), P)
    if len(hs) < 2:
        st.info("Select at least two time steps.")
    if "ts_results" not in ss:
        return
    df, p_used = ss.ts_results
    df = df[["h (s)", "Method", "Steps", "Slope evaluations", "Max |error| vC (V)", "Observed order",
             "RMSE vC (V)", "Max |error| i (A)", "RMSE i (A)", "Linearly stable", "Run time (ms)"]]
    if p_used != P.replace(h=p_used.h):
        st.warning("The circuit has changed since this study was run. Press the button again.")
    st.caption(f"Circuit used: Vs = {p_used.Vs:g} V, R = {p_used.R:g} Ω, L = {p_used.L:g} H, "
               f"C = {p_used.C:g} F, T = {p_used.T:g} s.")
    cfg = num_cols(df, "%.3e", ("Method", "Steps", "Slope evaluations", "Linearly stable"))
    cfg.update({"h (s)": st.column_config.NumberColumn(format="%g"),
                "Run time (ms)": st.column_config.NumberColumn(format="%.2f"),
                "Observed order": st.column_config.NumberColumn(
                    format="%.3f", help="log(E₁/E₂)/log(h₁/h₂) against the next larger h. "
                                        f"Left blank when an error is below {ROUNDOFF_FLOOR:g} (round-off).")})
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg)
    metric = st.radio("Error measure", ["Max |error| vC (V)", "RMSE vC (V)",
                                        "Max |error| i (A)", "RMSE i (A)"], horizontal=True, key="ts_metric")
    t1, t2 = st.tabs(["Error vs step size", "Error vs work"])
    with t1:
        chart(plots.timestep_figure(df, metric), "timestep_convergence")
        st.caption("On a log-log plot the slope of each line is the order of the method: "
                   "1 for Euler, 2 for Modified Euler, 4 for RK4 and 5 for Butcher RK5.")
    with t2:
        chart(plots.work_precision_figure(df, metric), "work_precision")
        st.caption("This is the fairest comparison: each point is one run, placed by how much computation "
                   "it needed. A curve that is lower for the same work is the more efficient method.")

    st.subheader("Findings from this run")
    if {METHOD_EULER, METHOD_HEUN} <= set(df["Method"]):
        sub = df[df["Method"].isin([METHOD_EULER, METHOD_HEUN])].pivot(index="h (s)", columns="Method",
                                                                       values="RMSE vC (V)")
        wins = int((sub[METHOD_HEUN] < sub[METHOD_EULER]).sum())
        o_e = df[df["Method"] == METHOD_EULER]["Observed order"].dropna().mean()
        o_h = df[df["Method"] == METHOD_HEUN]["Observed order"].dropna().mean()
        observation(f"Modified Euler produced lower RMSE than Euler at {wins} of {len(sub)} step sizes. "
                    f"Measured orders: Euler {o_e:.2f}, Modified Euler {o_h:.2f} (theory 1 and 2): "
                    "halving h about halves Euler's error and quarters Modified Euler's.")
    for m in df["Method"].unique():
        sub = df[df["Method"] == m].sort_values("h (s)", ascending=False)
        e = sub["Max |error| vC (V)"].to_numpy()
        orders = sub["Observed order"].dropna()
        unstable = sub[~sub["Linearly stable"]]["h (s)"].tolist()
        txt = (f"<b>{m}</b>: max error {e[0]:.3e} V at h = {sub['h (s)'].iloc[0]:g} s, "
               f"{e[-1]:.3e} V at h = {sub['h (s)'].iloc[-1]:g} s "
               f"({sub['Slope evaluations'].iloc[0]:,} → {sub['Slope evaluations'].iloc[-1]:,} slope evaluations). ")
        if len(orders):
            txt += f"Observed order ≈ {orders.mean():.2f} (theory {ORDER[m]}). "
        if not np.all(np.diff(e) < 0):
            txt += "The error did not fall at every refinement (round-off or instability). "
        if unstable:
            txt += f"Unstable at h = {', '.join(f'{h:g}' for h in unstable)} s."
        observation(txt, "warn" if unstable else "")


# ===========================================================================
# STABILITY
# ===========================================================================
def page_stability():
    page_title("Stability", "Why a method can blow up even though the circuit itself is stable.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    a, b = st.columns([1.25, 1.75], gap="large")
    with a:
        h_opts = sorted(set(H_OPTIONS + [P.h]))
        h_try = st.select_slider("Time step h (s) for this plot", options=h_opts,
                                 value=P.h, key="stab_h",
                                 format_func=lambda x: f"{x:g}")
        ms = st.multiselect("Methods", ALL_METHODS, default=list(CORE_METHODS) + (list(EXTRA_METHODS) if ss.advanced else []),
                            key="stab_ms")
        stab = stability_report(P, h_try)
        st.dataframe(pd.DataFrame({
            "Method": ALL_METHODS,
            "max |R(hλ)|": [f"{stab['gains'][m]:.5f}" for m in ALL_METHODS],
            "Stable?": ["yes" if stab["stable"][m] else "NO" for m in ALL_METHODS],
            "Largest stable h (s)": [f"{stab['h_max'][m]:.4g}" for m in ALL_METHODS],
        }), hide_index=True, width="stretch")
        st.markdown("Each step multiplies the error by the amplification factor R(z), z = hλ:")
        sup = {2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶"}
        for m in ALL_METHODS:
            terms = []
            for k, v in enumerate(stability_polynomial(m)):
                if k == 0:
                    terms.append("1")
                elif k == 1:
                    terms.append("z")
                elif abs(v - 1 / math.factorial(k)) < 1e-12:
                    terms.append(f"z{sup[k]}/{k}!")
                else:
                    terms.append(f"z{sup[k]}/{1 / v:.0f}")
            st.markdown(f"- **{m}:** R(z) = " + " + ".join(terms))
        st.caption("For the underdamped case Euler is stable only when h < R·C "
                   f"(= {P.R * P.C:.4g} s here).")
    with b:
        chart(plots.stability_regions_figure(P, h_try, ms or ALL_METHODS), "stability_regions")
        st.caption("A method is stable for this circuit when every × (z = hλ) lies inside its curve. "
                   "Increasing h moves the × points outward along a straight line from the origin.")


# ===========================================================================
# STEP-BY-STEP CALCULATION
# ===========================================================================
def page_steps():
    page_title("Step-by-Step Calculation",
               "The first steps worked out with numbers, exactly as you would do them by hand. "
               "Useful for checking the method on paper.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    a, b = st.columns([1, 1])
    method = a.radio("Method", CORE_METHODS, horizontal=True, key="sbs_m")
    n = b.slider("Number of steps", 1, 6, 3, key="sbs_n")
    Vs, Rr, L, C, h = P.Vs, P.R, P.L, P.C, P.h
    st.markdown(f"Given: Vs = {Vs:g} V, R = {Rr:g} Ω, L = {L:g} H, C = {C:g} F, h = {h:g} s, "
                "q₀ = 0, i₀ = 0. Slope function: dq/dt = i, di/dt = (Vs − R·i − q/C)/L.")
    d = step_details(P, method, n)
    if method == METHOD_EULER:
        st.markdown("**Step 1 (n = 0 → 1)**")
        st.latex(rf"\frac{{di}}{{dt}}\Big|_0 = \frac{{{Vs:g} - {Rr:g}(0) - 0/{C:g}}}{{{L:g}}} = {d['di/dt'][0]:.6g}")
        st.latex(rf"q_1 = q_0 + h\,i_0 = 0 + {h:g}(0) = {d['q_n+1 (C)'][0]:.6g}\ \mathrm{{C}}")
        st.latex(rf"i_1 = i_0 + h\frac{{di}}{{dt}}\Big|_0 = 0 + {h:g}({d['di/dt'][0]:.6g}) = {d['i_n+1 (A)'][0]:.6g}\ \mathrm{{A}}")
    else:
        r0 = d.iloc[0]
        st.markdown("**Step 1 (n = 0 → 1)**")
        st.latex(rf"k_1 = \left(i_0,\ \frac{{V_s - R i_0 - q_0/C}}{{L}}\right) = ({r0['k1 (dq/dt)']:.6g},\ {r0['k1 (di/dt)']:.6g})")
        st.latex(rf"\text{{Predictor: }} q_p = 0 + {h:g}({r0['k1 (dq/dt)']:.6g}) = {r0['q_pred']:.6g},\quad "
                 rf"i_p = 0 + {h:g}({r0['k1 (di/dt)']:.6g}) = {r0['i_pred']:.6g}")
        st.latex(rf"k_2 = \left(i_p,\ \frac{{V_s - R i_p - q_p/C}}{{L}}\right) = ({r0['k2 (dq/dt)']:.6g},\ {r0['k2 (di/dt)']:.6g})")
        st.latex(rf"q_1 = 0 + \tfrac{{{h:g}}}{{2}}({r0['k1 (dq/dt)']:.6g} + {r0['k2 (dq/dt)']:.6g}) = {r0['q_n+1 (C)']:.6g}\ \mathrm{{C}}")
        st.latex(rf"i_1 = 0 + \tfrac{{{h:g}}}{{2}}({r0['k1 (di/dt)']:.6g} + {r0['k2 (di/dt)']:.6g}) = {r0['i_n+1 (A)']:.6g}\ \mathrm{{A}}")
    st.markdown(f"**All {n} steps**")
    st.dataframe(d, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.8g") for c in d.columns if c != "n"})
    t = time_grid(P.T, h)[: n + 1]
    ex = analytical_rlc(P, t)
    sol = SOLVERS[method](P.replace(T=n * h), t)
    st.dataframe(pd.DataFrame({
        "t (s)": t, f"q ({method})": sol["q"], "q (exact)": ex["q"],
        f"i ({method})": sol["i"], "i (exact)": ex["i"],
        "|error in i|": np.abs(sol["i"] - ex["i"])}), hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.8g") for c in ["t (s)", f"q ({method})",
                       "q (exact)", f"i ({method})", "i (exact)"]} |
        {"|error in i|": st.column_config.NumberColumn(format="%.3e")})
    st.caption("The table is computed independently from the solver; the automated tests confirm that "
               "both give identical numbers.")


# ===========================================================================
# WHAT-IF & COMPARISON
# ===========================================================================
def page_whatif():
    page_title("What-if & Comparison", "Change one parameter and compare with the current circuit, "
               "or view each method next to the exact solution.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    tab1, tab2 = st.tabs(["What-if experiment", "Methods side by side"])
    with tab1:
        a, b, c = st.columns([1, 1, 1])
        name = a.selectbox("Parameter to change", ["R", "L", "C", "Vs"], key="wi_name",
                           format_func=lambda k: PARAM_SPECS[k]["label"])
        base_val = float(getattr(P, name))
        new_val = b.number_input(f"New {name} ({PARAM_SPECS[name]['unit']})",
                                 value=base_val * (2.0 if name != "Vs" else 1.5),
                                 format=PARAM_SPECS[name]["fmt"], key=f"wi_val_{name}")
        method = c.selectbox("Solution shown", ["Analytical"] + ALL_METHODS, key="wi_m")
        quantity = st.radio("Quantity", ["vc", "i"], horizontal=True, key="wi_q",
                            format_func=lambda k: "Capacitor voltage" if k == "vc" else "Current")
        pm = P.replace(**{name: float(new_val)})
        errs = validate_params(pm)
        if errs:
            for e in errs:
                st.error(e)
            return
        t = time_grid(P.T, P.h)
        solve = analytical_rlc if method == "Analytical" else SOLVERS[method]
        base, mod = solve(P, t), solve(pm, t)      # identical grid for both runs
        u = PARAM_SPECS[name]["unit"]
        chart(plots.whatif_figure(t, base, mod, quantity, f"Original {name} = {base_val:g} {u}",
                                  f"Modified {name} = {new_val:g} {u}"), "whatif")
        c0, c1 = characteristics(P), characteristics(pm)
        r0 = response_metrics(t, base["vc"], P.Vs)
        r1 = response_metrics(t, mod["vc"], pm.Vs)
        st.dataframe(pd.DataFrame({
            "Quantity": ["Damping", "ζ", "ω₀ (rad/s)", "ω_d (rad/s)", "Peak v_C (V)",
                         "Overshoot (%)", "Settling time ±2 % (s)", "v_C at end (V)"],
            "Original": [c0["classification"], f"{c0['zeta']:.4g}", f"{c0['omega0']:.4g}",
                         f"{c0['omega_d']:.4g}", fmt(r0["peak_v"]), fmt(r0["overshoot_pct"]),
                         fmt(r0["settling_time"]), f"{base['vc'][-1]:.5g}"],
            "Modified": [c1["classification"], f"{c1['zeta']:.4g}", f"{c1['omega0']:.4g}",
                         f"{c1['omega_d']:.4g}", fmt(r1["peak_v"]), fmt(r1["overshoot_pct"]),
                         fmt(r1["settling_time"]), f"{mod['vc'][-1]:.5g}"],
        }), hide_index=True, width="stretch")
        if c0["classification"] != c1["classification"]:
            observation(f"Changing {name} from {base_val:g} to {new_val:g} {u} moves the circuit from "
                        f"<b>{c0['classification']}</b> to <b>{c1['classification']}</b>.")
    with tab2:
        if not need_results():
            return
        q = st.radio("Quantity", ["vc", "i"], horizontal=True, key="sbs_q",
                     format_func=lambda k: "Capacitor voltage" if k == "vc" else "Current")
        chart(plots.side_by_side_figure(R, q), "side_by_side")
        cols = st.columns(len(R["methods"]))
        for c, m in zip(cols, R["methods"]):
            e = R["errors"][m][q]
            with c:
                st.markdown(f"**{m}**")
                st.metric("Max |error|", f"{e['max_abs']:.3e}")
                st.metric("RMSE", f"{e['rmse']:.3e}")
                st.metric("Run time", f"{1000 * R['timing'][m]:.1f} ms")


# ===========================================================================
# DATA & EXPORT
# ===========================================================================
def page_data():
    page_title("Data & Export", "Every value below comes from the last run.")
    if not need_results():
        return
    df = results_dataframe(R)
    p = rp()
    st.caption(f"{len(df):,} rows × {len(df.columns)} columns. Vs = {p.Vs:g} V, R = {p.R:g} Ω, "
               f"L = {p.L:g} H, C = {p.C:g} F, h = {p.h:g} s.")
    st.dataframe(df.head(1000), hide_index=True, width="stretch", height=360)
    if len(df) > 1000:
        st.caption("The preview shows the first 1,000 rows; the CSV file contains all of them.")
    tag_ = f"R{p.R:g}_L{p.L:g}_C{p.C:g}_h{p.h:g}".replace(".", "p")
    c = st.columns(4)
    c[0].download_button("Full data (CSV)", df.to_csv(index=False).encode(),
                         f"rlc_simulation_{tag_}.csv", "text/csv", width="stretch", key="dl_csv")
    c[1].download_button("Error metrics (CSV)", error_table(R).to_csv(index=False).encode(),
                         f"rlc_error_metrics_{tag_}.csv", "text/csv", width="stretch", key="dl_err")
    c[2].download_button("Summary (TXT)", summary_text(R).encode("utf-8"),
                         f"rlc_summary_{tag_}.txt", "text/plain", width="stretch", key="dl_sum")
    if c[3].button("Make 300-dpi figure (PNG)", width="stretch", key="mk_png"):
        with st.spinner("Rendering…"):
            ss.png = (plots.static_png(R), tag_)
    if "png" in ss:
        png, ptag = ss.png
        st.download_button("Download figure (PNG, 300 dpi)", png, f"rlc_response_{ptag}.png",
                           "image/png", key="dl_png")
        st.image(png, caption="Static figure (Matplotlib)", width=700)
    st.caption("Each interactive chart also has a camera button (top-right) that saves a PNG.")
    with st.expander("Preview the summary"):
        st.code(summary_text(R), language=None)


# ===========================================================================
# VALIDATION
# ===========================================================================
def page_validation():
    page_title("Validation", "Automatic checks on the current parameters. Failures are shown, not hidden.")
    if P_ERRORS:
        st.error("Fix the invalid parameters first.")
        return
    checks = []

    def add(name, ok, detail):
        checks.append({"Check": name, "Result": "PASS" if ok else "FAIL", "Detail": detail})

    t = time_grid(P.T, P.h)
    ex = analytical_rlc(P, t)
    add("Exact solution satisfies q(0) = 0 and i(0) = 0",
        abs(ex["q"][0]) < 1e-12 and abs(ex["i"][0]) < 1e-12,
        f"q(0) = {ex['q'][0]:.2e} C, i(0) = {ex['i'][0]:.2e} A")

    ch = characteristics(P)
    tt = np.linspace(0, min(P.T, 10 / max(ch["alpha"], 1e-9)), 20001)
    s = analytical_rlc(P, tt)
    dt = tt[1] - tt[0]
    res = P.L * np.gradient(s["i"], dt) + P.R * s["i"] + s["vc"] - P.Vs
    rel = np.max(np.abs(res[5:-5])) / max(abs(P.Vs), 1e-12)
    add("Exact solution satisfies KVL: L di/dt + R i + q/C = Vs", rel < 1e-3,
        f"largest relative residual (finite differences) = {rel:.2e}")

    slow = min(abs(z.real) for z in ch["roots"])
    T_long = 25.0 / slow
    long_ = analytical_rlc(P, np.array([0.0, T_long]))
    add("v_C → Vs at DC steady state", abs(long_["vc"][-1] - P.Vs) < 1e-6 * max(1, abs(P.Vs)),
        f"v_C({T_long:.3g} s) = {long_['vc'][-1]:.8g} V, Vs = {P.Vs:g} V")
    add("i → 0 at DC steady state", abs(long_["i"][-1]) < 1e-6 * max(1, abs(P.Vs)),
        f"i({T_long:.3g} s) = {long_['i'][-1]:.2e} A")

    disc = ch["alpha"] ** 2 - ch["omega0"] ** 2
    expected = ("Critically damped" if abs(ch["zeta"] - 1) < CRITICAL_TOL
                else "Underdamped" if disc < 0 else "Overdamped")
    add("Damping classification agrees with α² − ω₀²", expected == ch["classification"],
        f"α = {ch['alpha']:.5g}, ω₀ = {ch['omega0']:.5g}, α² − ω₀² = {disc:.4g} → {ch['classification']}")

    res_all = run_simulation(P, ALL_METHODS)
    same = all(res_all[m]["t"] is res_all["t"] for m in ALL_METHODS)
    ic = all(res_all[m]["q"][0] == 0 and res_all[m]["i"][0] == 0 for m in ALL_METHODS)
    add("All methods use the same grid, parameters and initial conditions", same and ic,
        f"N = {len(t) - 1} steps, h = {P.h:g} s, q₀ = i₀ = 0")

    e_an = energy(P, t, ex["q"], ex["i"])
    imb = float(np.max(np.abs(e_an["imbalance"]))) / max(float(np.max(np.abs(e_an["W_source"]))), 1e-30)
    add("Energy is conserved: Vs·q = W_C + W_L + W_R (exact solution)", imb < 1e-3,
        f"largest relative imbalance = {imb:.2e} (trapezoidal integration of R·i²)")

    stab = stability_report(P)
    hs = [P.h * 4, P.h * 2, P.h]
    if P.T / P.h <= 100_000:
        for m in ALL_METHODS:
            e = []
            for h in hs:
                ph = P.replace(h=h)
                tg = time_grid(ph.T, h)
                e.append(error_metrics(SOLVERS[m](ph, tg)["vc"], analytical_rlc(ph, tg)["vc"])["max_abs"])
            o = [math.log(e[k] / e[k + 1]) / math.log(2) if min(e[k], e[k + 1]) > ROUNDOFF_FLOOR
                 else float("nan") for k in range(2)]
            target = ORDER[m]
            valid = [x for x in o if np.isfinite(x)]
            if not valid:
                add(f"{m} converges with order ≈ {target}", True,
                    f"errors {e[0]:.1e} → {e[2]:.1e}: already at round-off level, order not measurable")
                continue
            ok = all(abs(x - target) < 0.4 for x in valid) and e[2] < e[0]
            add(f"{m} converges with order ≈ {target} when h is halved", ok,
                f"max errors {e[0]:.2e} → {e[1]:.2e} → {e[2]:.2e}; observed "
                + ", ".join(f"{x:.2f}" for x in valid)
                + ("" if stab["stable"][m] else " (unstable at this h)"))
    else:
        add("Convergence check", False, "Skipped: too many steps for an interactive check.")

    for m in ALL_METHODS:
        add(f"{m} is linearly stable at this h", stab["stable"][m],
            f"max |R(hλ)| = {stab['gains'][m]:.6f}; largest stable h = {stab['h_max'][m]:.4g} s")

    out = pd.DataFrame(checks)
    n_pass = int((out["Result"] == "PASS").sum())
    (st.success if n_pass == len(out) else st.warning)(f"{n_pass} of {len(out)} checks passed.")
    st.dataframe(out, hide_index=True, width="stretch", height=min(40 + 35 * len(out), 700))
    st.caption("A failed stability check is a correct numerical finding, not a software error: the "
               "chosen h is too large for that explicit method. The same properties are covered by "
               "the automated tests in the tests/ folder (run `python -m pytest`).")


ROUTES = dict(zip(PAGES, [page_overview, page_explorer, page_experiments, page_setup, page_lab, page_run, page_responses,
                          page_damping, page_errors, page_timestep, page_stability, page_steps,
                          page_whatif, page_data, page_validation]))
ROUTES[page]()
