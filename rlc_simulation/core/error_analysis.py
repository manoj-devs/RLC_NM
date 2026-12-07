"""
error_analysis.py
=================
Error metrics of the numerical methods measured against the analytical
reference, plus the time-step (convergence) experiment and response
metrics used for the automatically generated insights.

All numbers are computed from actual simulation arrays -- nothing is
hard-coded.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from core.circuit_model import CircuitParams, time_grid, stability_report
from core.euler import euler_rlc
from core.modified_euler import heun_rlc
from core.analytical_solution import analytical_rlc
from core.runge_kutta import rk4_rlc, brk5_rlc

METHOD_EULER = "Euler"
METHOD_HEUN = "Modified Euler (Heun)"
METHOD_RK4 = "RK4"
METHOD_BRK5 = "Butcher RK5"
CORE_METHODS = [METHOD_EULER, METHOD_HEUN]            # the project's main comparison
EXTRA_METHODS = [METHOD_RK4, METHOD_BRK5]             # higher-order extension
ALL_METHODS = CORE_METHODS + EXTRA_METHODS

SOLVERS = {METHOD_EULER: euler_rlc, METHOD_HEUN: heun_rlc,
           METHOD_RK4: rk4_rlc, METHOD_BRK5: brk5_rlc}
ORDER = {METHOD_EULER: 1, METHOD_HEUN: 2, METHOD_RK4: 4, METHOD_BRK5: 5}
EVALS_PER_STEP = {METHOD_EULER: 1, METHOD_HEUN: 2, METHOD_RK4: 4, METHOD_BRK5: 6}
SHORT = {METHOD_EULER: "euler", METHOD_HEUN: "modified_euler",
         METHOD_RK4: "rk4", METHOD_BRK5: "butcher_rk5"}

# Below this size an error is dominated by floating-point round-off, so it is
# not used to estimate an order of convergence.
ROUNDOFF_FLOOR = 1e-11


# --------------------------------------------------------------------------
# Basic metrics
# --------------------------------------------------------------------------
def abs_error(numeric: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """Point-wise absolute error |y_num - y_exact| at every time step."""
    return np.abs(np.asarray(numeric) - np.asarray(exact))


def error_metrics(numeric: np.ndarray, exact: np.ndarray) -> dict:
    """Maximum absolute error, mean absolute error and RMSE."""
    e = abs_error(numeric, exact)
    return {
        "max_abs": float(np.max(e)),
        "mae": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
    }


# --------------------------------------------------------------------------
# Full simulation run
# --------------------------------------------------------------------------
def run_simulation(p: CircuitParams, methods: list[str] | None = None) -> dict:
    """Run the requested methods plus the analytical reference on ONE grid.

    Every method receives the same CircuitParams object and the same time
    array, and starts from the same initial state, so the comparison is fair.
    """
    methods = ALL_METHODS if methods is None else methods
    t = time_grid(p.T, p.h)
    exact = analytical_rlc(p, t)
    results = {"params": p, "t": t, "Analytical": exact, "methods": list(methods),
               "timing": {}, "errors": {}}
    for m in methods:
        t0 = time.perf_counter()
        sol = SOLVERS[m](p, t)
        results["timing"][m] = time.perf_counter() - t0
        results[m] = sol
        results["errors"][m] = {
            "vc": error_metrics(sol["vc"], exact["vc"]),
            "i": error_metrics(sol["i"], exact["i"]),
            "q": error_metrics(sol["q"], exact["q"]),
            "finite": bool(np.all(np.isfinite(sol["vc"])) and np.all(np.isfinite(sol["i"]))),
        }
    results["stability"] = stability_report(p)
    return results


def error_table(results: dict) -> pd.DataFrame:
    """Comparison table of all error metrics, one row per method."""
    rows = []
    for m in results["methods"]:
        e = results["errors"][m]
        rows.append({
            "Method": m,
            "Max |error| vC (V)": e["vc"]["max_abs"],
            "MAE vC (V)": e["vc"]["mae"],
            "RMSE vC (V)": e["vc"]["rmse"],
            "Max |error| i (A)": e["i"]["max_abs"],
            "MAE i (A)": e["i"]["mae"],
            "RMSE i (A)": e["i"]["rmse"],
            "Order": ORDER[m],
            "Slope evals": EVALS_PER_STEP[m] * (len(results["t"]) - 1),
            "Run time (ms)": 1000 * results["timing"][m],
        })
    return pd.DataFrame(rows)


def results_dataframe(results: dict) -> pd.DataFrame:
    """Full per-time-step data for CSV export."""
    t = results["t"]
    ex = results["Analytical"]
    data = {"time_s": t}
    names = SHORT
    for m in results["methods"]:
        s = results[m]
        k = names[m]
        data[f"{k}_charge_C"] = s["q"]
        data[f"{k}_current_A"] = s["i"]
        data[f"{k}_vc_V"] = s["vc"]
    data["analytical_charge_C"] = ex["q"]
    data["analytical_current_A"] = ex["i"]
    data["analytical_vc_V"] = ex["vc"]
    for m in results["methods"]:
        s = results[m]
        k = names[m]
        data[f"{k}_abs_err_charge_C"] = abs_error(s["q"], ex["q"])
        data[f"{k}_abs_err_current_A"] = abs_error(s["i"], ex["i"])
        data[f"{k}_abs_err_vc_V"] = abs_error(s["vc"], ex["vc"])
    return pd.DataFrame(data)


# --------------------------------------------------------------------------
# Time-step (convergence) experiment
# --------------------------------------------------------------------------
def timestep_experiment(p: CircuitParams, steps: list[float],
                        methods: list[str] | None = None) -> pd.DataFrame:
    """Run both methods for several h with identical R, L, C, Vs and T.

    The observed order of convergence between consecutive step sizes is
        p_obs = log(E_k / E_{k+1}) / log(h_k / h_{k+1})
    where E is the maximum absolute error in vC. Euler should give ~1 and
    Heun ~2 when the step is small enough for both to be stable.
    """
    methods = ALL_METHODS if methods is None else methods
    rows = []
    for h in sorted(steps, reverse=True):
        ph = p.replace(h=h)
        t = time_grid(ph.T, h)
        exact = analytical_rlc(ph, t)
        stab = stability_report(ph)
        for m in methods:
            t0 = time.perf_counter()
            sol = SOLVERS[m](ph, t)
            dt = time.perf_counter() - t0
            ev = error_metrics(sol["vc"], exact["vc"])
            ei = error_metrics(sol["i"], exact["i"])
            rows.append({
                "h (s)": h,
                "Method": m,
                "Steps": len(t) - 1,
                "Slope evaluations": (len(t) - 1) * EVALS_PER_STEP[m],
                "Max |error| vC (V)": ev["max_abs"],
                "RMSE vC (V)": ev["rmse"],
                "Max |error| i (A)": ei["max_abs"],
                "RMSE i (A)": ei["rmse"],
                "Run time (ms)": 1000 * dt,
                "Linearly stable": stab["stable"][m],
            })
    df = pd.DataFrame(rows)
    df["Observed order"] = np.nan
    for m in methods:
        sub = df[df["Method"] == m].sort_values("h (s)", ascending=False)
        idx = sub.index.to_list()
        for a, b in zip(idx[:-1], idx[1:]):
            e1, e2 = df.at[a, "Max |error| vC (V)"], df.at[b, "Max |error| vC (V)"]
            h1, h2 = df.at[a, "h (s)"], df.at[b, "h (s)"]
            if e1 > ROUNDOFF_FLOOR and e2 > ROUNDOFF_FLOOR and np.isfinite(e1) and np.isfinite(e2):
                df.at[b, "Observed order"] = np.log(e1 / e2) / np.log(h1 / h2)
    return df


# --------------------------------------------------------------------------
# Response metrics (from a computed curve, not from formulas)
# --------------------------------------------------------------------------
def response_metrics(t: np.ndarray, vc: np.ndarray, Vs: float, band: float = 0.02) -> dict:
    """Peak, overshoot, rise time and settling time measured from data."""
    out = {"peak_v": None, "t_peak": None, "overshoot_pct": None,
           "rise_time": None, "settling_time": None, "final_v": float(vc[-1])}
    if Vs == 0 or len(t) < 2:
        return out
    s = np.sign(Vs)
    y = s * vc
    target = abs(Vs)
    k = int(np.argmax(y))
    out["peak_v"] = float(vc[k])
    out["t_peak"] = float(t[k])
    out["overshoot_pct"] = float(max(0.0, (y[k] - target) / target * 100.0))
    # 10 % - 90 % rise time
    try:
        t10 = t[np.argmax(y >= 0.1 * target)] if np.any(y >= 0.1 * target) else None
        t90 = t[np.argmax(y >= 0.9 * target)] if np.any(y >= 0.9 * target) else None
        if t10 is not None and t90 is not None:
            out["rise_time"] = float(t90 - t10)
    except ValueError:
        pass
    # Settling time: last time the curve is outside the +/- band
    outside = np.abs(y - target) > band * target
    if not outside[-1]:
        last_out = np.where(outside)[0]
        out["settling_time"] = float(t[last_out[-1] + 1]) if last_out.size else 0.0
    return out


# --------------------------------------------------------------------------
# Energy balance
# --------------------------------------------------------------------------
def energy(p: CircuitParams, t: np.ndarray, q: np.ndarray, i: np.ndarray) -> dict:
    """Energy bookkeeping for one solution.

    Energy delivered by the source  W_s(t) = integral Vs i dt = Vs q(t)
    must equal  W_C + W_L + W_R  where
        W_C = q^2 / (2C)   (stored in the capacitor's electric field)
        W_L = L i^2 / 2    (stored in the inductor's magnetic field)
        W_R = integral R i^2 dt   (dissipated as heat; trapezoidal rule)
    """
    w_c = q ** 2 / (2 * p.C)
    w_l = 0.5 * p.L * i ** 2
    p_r = p.R * i ** 2
    w_r = np.concatenate([[0.0], np.cumsum(0.5 * (p_r[1:] + p_r[:-1]) * np.diff(t))])
    w_s = p.Vs * q
    return {"W_C": w_c, "W_L": w_l, "W_R": w_r, "W_source": w_s,
            "imbalance": w_s - (w_c + w_l + w_r)}


def step_details(p: CircuitParams, method: str, n_steps: int = 3) -> pd.DataFrame:
    """Every intermediate quantity of the first few steps (for hand checking)."""
    R, L, C, Vs, h = p.R, p.L, p.C, p.Vs, p.h

    def f(q, i):
        return i, (Vs - R * i - q / C) / L

    rows = []
    q, i = 0.0, 0.0
    for n in range(n_steps):
        t = n * h
        if method == METHOD_EULER:
            k1 = f(q, i)
            qn, in_ = q + h * k1[0], i + h * k1[1]
            rows.append({"n": n, "t_n (s)": t, "q_n (C)": q, "i_n (A)": i,
                         "dq/dt = i_n": k1[0], "di/dt": k1[1],
                         "q_n+1 (C)": qn, "i_n+1 (A)": in_})
        elif method == METHOD_HEUN:
            k1 = f(q, i)
            qp, ip = q + h * k1[0], i + h * k1[1]
            k2 = f(qp, ip)
            qn = q + h / 2 * (k1[0] + k2[0])
            in_ = i + h / 2 * (k1[1] + k2[1])
            rows.append({"n": n, "t_n (s)": t, "q_n (C)": q, "i_n (A)": i,
                         "k1 (dq/dt)": k1[0], "k1 (di/dt)": k1[1],
                         "q_pred": qp, "i_pred": ip,
                         "k2 (dq/dt)": k2[0], "k2 (di/dt)": k2[1],
                         "q_n+1 (C)": qn, "i_n+1 (A)": in_})
        else:
            raise ValueError("Step details are shown for Euler and Modified Euler only.")
        q, i = qn, in_
    return pd.DataFrame(rows)
