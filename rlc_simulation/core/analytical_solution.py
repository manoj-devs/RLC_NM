"""
analytical_solution.py
======================
Exact (closed-form) step response of a Series RLC circuit with
q(0) = 0 and i(0) = 0, for all three damping conditions.

    alpha  = R / (2L)          omega0 = 1 / sqrt(LC)

Underdamped (alpha < omega0), omega_d = sqrt(omega0^2 - alpha^2):
    vC(t) = Vs [1 - e^{-alpha t} (cos(omega_d t) + (alpha/omega_d) sin(omega_d t))]
    i(t)  = (Vs / (L omega_d)) e^{-alpha t} sin(omega_d t)

Critically damped (alpha = omega0, within a tolerance):
    vC(t) = Vs [1 - (1 + alpha t) e^{-alpha t}]
    i(t)  = (Vs / L) t e^{-alpha t}

Overdamped (alpha > omega0), s1,2 = -alpha +/- sqrt(alpha^2 - omega0^2):
    vC(t) = Vs [1 - (s2 e^{s1 t} - s1 e^{s2 t}) / (s2 - s1)]
    i(t)  = (Vs / L) (e^{s1 t} - e^{s2 t}) / (s1 - s2)

In every case q(t) = C vC(t) and i(t) = C dvC/dt.
"""

from __future__ import annotations

import numpy as np

from core.circuit_model import CircuitParams, characteristics, time_grid


def analytical_rlc(p: CircuitParams, t: np.ndarray | None = None) -> dict:
    """Evaluate the exact solution on the time grid t."""
    if t is None:
        t = time_grid(p.T, p.h)
    t = np.asarray(t, dtype=float)
    ch = characteristics(p)
    Vs, L, C = p.Vs, p.L, p.C
    alpha, omega0 = ch["alpha"], ch["omega0"]
    case = ch["classification"]

    if case == "Underdamped":
        wd = ch["omega_d"]
        env = np.exp(-alpha * t)
        vc = Vs * (1.0 - env * (np.cos(wd * t) + (alpha / wd) * np.sin(wd * t)))
        i = (Vs / (L * wd)) * env * np.sin(wd * t)

    elif case == "Critically damped":
        # Use omega0 (= alpha within tolerance) for the exponent: this is the
        # limit of both other formulas as alpha -> omega0.
        a = omega0
        env = np.exp(-a * t)
        vc = Vs * (1.0 - (1.0 + a * t) * env)
        i = (Vs / L) * t * env

    else:  # Overdamped
        beta = np.sqrt(alpha ** 2 - omega0 ** 2)
        s1 = -alpha + beta          # slower root (closer to 0)
        s2 = -alpha - beta          # faster root
        e1 = np.exp(s1 * t)
        e2 = np.exp(s2 * t)
        vc = Vs * (1.0 - (s2 * e1 - s1 * e2) / (s2 - s1))
        i = (Vs / L) * (e1 - e2) / (s1 - s2)

    return {"t": t, "q": C * vc, "i": i, "vc": vc, "classification": case}
