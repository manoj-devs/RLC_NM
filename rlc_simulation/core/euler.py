"""
euler.py
========
Explicit (forward) Euler method.

    y_{n+1} = y_n + h * f(t_n, y_n)

For the RLC state y = [q, i] this is exactly

    q_{n+1} = q_n + h * i_n
    i_{n+1} = i_n + h * (Vs - R*i_n - q_n/C) / L

Both updates use only the PREVIOUS state (q_n, i_n): the slope vector
f(t_n, y_n) is evaluated once, before either component is updated.
Global error is O(h) -- a first-order method.
"""

from __future__ import annotations

import numpy as np

from core.circuit_model import CircuitParams, make_rhs, initial_state, time_grid


def euler_solve(f, y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Generic forward-Euler integrator.

    Parameters
    ----------
    f  : callable f(t, y) -> dy/dt
    y0 : initial state, shape (m,)
    t  : time grid, shape (N+1,), uniformly or non-uniformly spaced

    Returns
    -------
    Y : array of shape (N+1, m); Y[n] is the state at t[n].
    """
    y0 = np.asarray(y0, dtype=float)
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for n in range(len(t) - 1):
        h = t[n + 1] - t[n]
        slope = f(t[n], Y[n])          # slope from the previous state only
        Y[n + 1] = Y[n] + h * slope
    return Y


def euler_rlc(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Solve the Series RLC circuit with Euler's method.

    This is written out component-by-component (rather than calling the
    generic routine) so that it runs fast for large N and reads exactly like
    the textbook formulas. The tests confirm it agrees with euler_solve().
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
        # Both right-hand sides use q[n], i[n] (the previous state).
        q[n + 1] = q[n] + h * i[n]
        i[n + 1] = i[n] + h * (Vs - R * i[n] - q[n] / C) / L
    return {"t": t, "q": q, "i": i, "vc": q / C}


def euler_rlc_generic(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Same result using the generic integrator (used for cross-checking)."""
    if t is None:
        t = time_grid(p.T, p.h)
    Y = euler_solve(make_rhs(p), initial_state(), t)
    return {"t": t, "q": Y[:, 0], "i": Y[:, 1], "vc": Y[:, 0] / p.C}
