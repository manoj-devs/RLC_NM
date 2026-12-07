"""
modified_euler.py
=================
Modified Euler method -- the EXPLICIT TRAPEZOIDAL / HEUN version.

    k1  = f(t_n, y_n)                      slope at the start of the step
    y_p = y_n + h * k1                     Euler predictor
    k2  = f(t_n + h, y_p)                  slope at the predicted end point
    y_{n+1} = y_n + (h/2) * (k1 + k2)      trapezoidal corrector

The predictor-corrector is applied to the whole state vector, i.e. to
BOTH charge q and current i at the same time. Global error is O(h^2) --
a second-order method (one order better than Euler, at the cost of two
slope evaluations per step instead of one).

Note: some textbooks use the name "Modified Euler" for the midpoint
method instead. This project deliberately implements the Heun /
explicit-trapezoidal variant.
"""

from __future__ import annotations

import numpy as np

from core.circuit_model import CircuitParams, make_rhs, initial_state, time_grid


def heun_solve(f, y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Generic Heun (explicit trapezoidal) integrator. Returns shape (N+1, m)."""
    y0 = np.asarray(y0, dtype=float)
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for n in range(len(t) - 1):
        h = t[n + 1] - t[n]
        k1 = f(t[n], Y[n])                 # initial slope
        y_pred = Y[n] + h * k1             # predictor (plain Euler step)
        k2 = f(t[n] + h, y_pred)           # slope at predicted end point
        Y[n + 1] = Y[n] + 0.5 * h * (k1 + k2)   # corrector (trapezoidal average)
    return Y


def heun_rlc(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Solve the Series RLC circuit with the Heun Modified Euler method.

    Written out explicitly for speed and readability; the tests confirm it
    is identical to heun_solve() applied to the same right-hand side.
    """
    if t is None:
        t = time_grid(p.T, p.h)
    R, L, C, Vs = p.R, p.L, p.C, p.Vs
    N = len(t)
    q = np.empty(N)
    i = np.empty(N)
    q[0], i[0] = initial_state()
    for n in range(N - 1):
        h = t[n + 1] - t[n]
        # k1: slopes at the current state
        k1_q = i[n]
        k1_i = (Vs - R * i[n] - q[n] / C) / L
        # Predictor
        q_p = q[n] + h * k1_q
        i_p = i[n] + h * k1_i
        # k2: slopes at the predicted state
        k2_q = i_p
        k2_i = (Vs - R * i_p - q_p / C) / L
        # Corrector
        q[n + 1] = q[n] + 0.5 * h * (k1_q + k2_q)
        i[n + 1] = i[n] + 0.5 * h * (k1_i + k2_i)
    return {"t": t, "q": q, "i": i, "vc": q / C}


def heun_rlc_generic(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Same result using the generic integrator (used for cross-checking)."""
    if t is None:
        t = time_grid(p.T, p.h)
    Y = heun_solve(make_rhs(p), initial_state(), t)
    return {"t": t, "q": Y[:, 0], "i": Y[:, 1], "vc": Y[:, 0] / p.C}
