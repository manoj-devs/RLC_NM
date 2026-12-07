"""
runge_kutta.py
==============
Higher-order explicit Runge-Kutta methods, added as an EXTENSION so the
project can show where Euler and Modified Euler sit on the accuracy ladder:

    Euler (order 1) -> Modified Euler / Heun (order 2) -> RK4 (order 4)
                    -> Butcher's RK5 (order 5)

Classical RK4 (4 slope evaluations per step):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h k1/2)
    k3 = f(t + h/2, y + h k2/2)
    k4 = f(t + h,   y + h k3)
    y_{n+1} = y_n + h/6 (k1 + 2k2 + 2k3 + k4)

Butcher's fifth-order method (6 slope evaluations per step):
    k1 = f(t, y)
    k2 = f(t + h/4,  y + h k1/4)
    k3 = f(t + h/4,  y + h (k1 + k2)/8)
    k4 = f(t + h/2,  y - h k2/2 + h k3)
    k5 = f(t + 3h/4, y + 3h k1/16 + 9h k4/16)
    k6 = f(t + h,    y + h(-3k1 + 2k2 + 12k3 - 12k4 + 8k5)/7)
    y_{n+1} = y_n + h/90 (7k1 + 32k3 + 12k4 + 32k5 + 7k6)

This is the "BRK5" method used by Kafle et al. (BIBECHANA, 2021).

The module also stores the Butcher tableau (A, b, c) of EVERY method in the
project, which is used to compute each method's stability function exactly.
"""

from __future__ import annotations

import numpy as np

from core.circuit_model import CircuitParams, make_rhs, initial_state, time_grid

# --------------------------------------------------------------------------
# Butcher tableaux (A, b, c) of all four methods
# --------------------------------------------------------------------------
TABLEAUS = {
    "Euler": (np.array([[0.0]]), np.array([1.0]), np.array([0.0])),
    "Modified Euler (Heun)": (np.array([[0.0, 0.0],
                                        [1.0, 0.0]]),
                              np.array([0.5, 0.5]), np.array([0.0, 1.0])),
    "RK4": (np.array([[0, 0, 0, 0],
                      [0.5, 0, 0, 0],
                      [0, 0.5, 0, 0],
                      [0, 0, 1, 0]], dtype=float),
            np.array([1, 2, 2, 1]) / 6.0, np.array([0, 0.5, 0.5, 1.0])),
    "Butcher RK5": (np.array([[0, 0, 0, 0, 0, 0],
                              [1 / 4, 0, 0, 0, 0, 0],
                              [1 / 8, 1 / 8, 0, 0, 0, 0],
                              [0, -1 / 2, 1, 0, 0, 0],
                              [3 / 16, 0, 0, 9 / 16, 0, 0],
                              [-3 / 7, 2 / 7, 12 / 7, -12 / 7, 8 / 7, 0]]),
                    np.array([7, 0, 32, 12, 32, 7]) / 90.0,
                    np.array([0, 1 / 4, 1 / 4, 1 / 2, 3 / 4, 1.0])),
}


def stability_polynomial(method: str) -> np.ndarray:
    """Coefficients c_k of R(z) = sum c_k z^k (ascending powers).

    For an explicit method A is strictly lower triangular (nilpotent), so
    R(z) = 1 + z b^T (I - zA)^{-1} e = 1 + sum_{k>=1} (b^T A^{k-1} e) z^k
    is an exact polynomial.
    """
    A, b, _ = TABLEAUS[method]
    s = len(b)
    e = np.ones(s)
    coeffs = [1.0]
    Ak = np.eye(s)
    for _ in range(s):
        coeffs.append(float(b @ Ak @ e))
        Ak = Ak @ A
    while len(coeffs) > 1 and abs(coeffs[-1]) < 1e-15:
        coeffs.pop()
    return np.array(coeffs)


def stability_function(method: str, z):
    """Amplification factor R(z), z = h*lambda (scalar or array)."""
    c = stability_polynomial(method)
    z = np.asarray(z, dtype=complex)
    out = np.zeros_like(z)
    for k in range(len(c) - 1, -1, -1):        # Horner's rule
        out = out * z + c[k]
    return out


# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------
def rk4_solve(f, y0, t):
    """Generic classical RK4. Returns array (N+1, m)."""
    y0 = np.asarray(y0, dtype=float)
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for n in range(len(t) - 1):
        h, tn, y = t[n + 1] - t[n], t[n], Y[n]
        k1 = f(tn, y)
        k2 = f(tn + h / 2, y + h * k1 / 2)
        k3 = f(tn + h / 2, y + h * k2 / 2)
        k4 = f(tn + h, y + h * k3)
        Y[n + 1] = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return Y


def brk5_solve(f, y0, t):
    """Generic Butcher fifth-order RK. Returns array (N+1, m)."""
    y0 = np.asarray(y0, dtype=float)
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for n in range(len(t) - 1):
        h, tn, y = t[n + 1] - t[n], t[n], Y[n]
        k1 = f(tn, y)
        k2 = f(tn + h / 4, y + h * k1 / 4)
        k3 = f(tn + h / 4, y + h * (k1 + k2) / 8)
        k4 = f(tn + h / 2, y - h * k2 / 2 + h * k3)
        k5 = f(tn + 3 * h / 4, y + 3 * h * k1 / 16 + 9 * h * k4 / 16)
        k6 = f(tn + h, y + h * (-3 * k1 + 2 * k2 + 12 * k3 - 12 * k4 + 8 * k5) / 7)
        Y[n + 1] = y + h * (7 * k1 + 32 * k3 + 12 * k4 + 32 * k5 + 7 * k6) / 90
    return Y


def _rlc_scalar_rhs(p: CircuitParams):
    """Fast scalar right-hand side (avoids building small arrays each call)."""
    R, L, C, Vs = p.R, p.L, p.C, p.Vs

    def f(q, i):
        return i, (Vs - R * i - q / C) / L
    return f


def rk4_rlc(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Series RLC solved with classical RK4 (written out for speed)."""
    if t is None:
        t = time_grid(p.T, p.h)
    f = _rlc_scalar_rhs(p)
    N = len(t)
    q = np.empty(N)
    i = np.empty(N)
    q[0], i[0] = initial_state()
    for n in range(N - 1):
        h = t[n + 1] - t[n]
        a1, b1 = f(q[n], i[n])
        a2, b2 = f(q[n] + h * a1 / 2, i[n] + h * b1 / 2)
        a3, b3 = f(q[n] + h * a2 / 2, i[n] + h * b2 / 2)
        a4, b4 = f(q[n] + h * a3, i[n] + h * b3)
        q[n + 1] = q[n] + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
        i[n + 1] = i[n] + h * (b1 + 2 * b2 + 2 * b3 + b4) / 6
    return {"t": t, "q": q, "i": i, "vc": q / p.C}


def brk5_rlc(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Series RLC solved with Butcher's fifth-order RK (written out for speed)."""
    if t is None:
        t = time_grid(p.T, p.h)
    f = _rlc_scalar_rhs(p)
    N = len(t)
    q = np.empty(N)
    i = np.empty(N)
    q[0], i[0] = initial_state()
    for n in range(N - 1):
        h, Q, I = t[n + 1] - t[n], q[n], i[n]
        a1, b1 = f(Q, I)
        a2, b2 = f(Q + h * a1 / 4, I + h * b1 / 4)
        a3, b3 = f(Q + h * (a1 + a2) / 8, I + h * (b1 + b2) / 8)
        a4, b4 = f(Q - h * a2 / 2 + h * a3, I - h * b2 / 2 + h * b3)
        a5, b5 = f(Q + 3 * h * a1 / 16 + 9 * h * a4 / 16, I + 3 * h * b1 / 16 + 9 * h * b4 / 16)
        a6, b6 = f(Q + h * (-3 * a1 + 2 * a2 + 12 * a3 - 12 * a4 + 8 * a5) / 7,
                   I + h * (-3 * b1 + 2 * b2 + 12 * b3 - 12 * b4 + 8 * b5) / 7)
        q[n + 1] = Q + h * (7 * a1 + 32 * a3 + 12 * a4 + 32 * a5 + 7 * a6) / 90
        i[n + 1] = I + h * (7 * b1 + 32 * b3 + 12 * b4 + 32 * b5 + 7 * b6) / 90
    return {"t": t, "q": q, "i": i, "vc": q / p.C}


def rk4_rlc_generic(p, t=None):
    t = time_grid(p.T, p.h) if t is None else t
    Y = rk4_solve(make_rhs(p), initial_state(), t)
    return {"t": t, "q": Y[:, 0], "i": Y[:, 1], "vc": Y[:, 0] / p.C}


def brk5_rlc_generic(p, t=None):
    t = time_grid(p.T, p.h) if t is None else t
    Y = brk5_solve(make_rhs(p), initial_state(), t)
    return {"t": t, "q": Y[:, 0], "i": Y[:, 1], "vc": Y[:, 0] / p.C}
