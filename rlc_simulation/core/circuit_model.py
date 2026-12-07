"""
circuit_model.py
================
Mathematical model of a Series RLC circuit driven by a DC step source.

State vector  y = [q, i]
    q : capacitor charge  (C)
    i : loop current      (A)

From Kirchhoff's Voltage Law  Vs = R*i + L*di/dt + q/C  we get the
first-order state equations used by every solver in this project:

    dq/dt = i
    di/dt = (Vs(t) - R*i - q/C) / L

Everything in this module is pure NumPy -- no user-interface code --
so it can be unit-tested and reused independently of Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np

# Relative tolerance on the damping ratio used to decide "critically damped".
# Exact floating-point equality (alpha == omega0) is almost never true, so we
# treat |zeta - 1| < CRITICAL_TOL as critical damping.
CRITICAL_TOL = 1e-6

# Hard upper limit on the number of time steps, to keep the app responsive.
MAX_STEPS = 500_000

DEFAULTS = {
    "Vs": 10.0,     # V
    "R": 10.0,      # ohm
    "L": 1.0,       # H
    "C": 0.01,      # F
    "T": 2.0,       # s
    "h": 0.001,     # s
}


@dataclass(frozen=True)
class CircuitParams:
    """Immutable bundle of circuit + simulation parameters."""

    Vs: float = DEFAULTS["Vs"]
    R: float = DEFAULTS["R"]
    L: float = DEFAULTS["L"]
    C: float = DEFAULTS["C"]
    T: float = DEFAULTS["T"]
    h: float = DEFAULTS["h"]

    def as_dict(self) -> dict:
        return asdict(self)

    def replace(self, **changes) -> "CircuitParams":
        d = self.as_dict()
        d.update(changes)
        return CircuitParams(**d)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def validate_params(p: CircuitParams) -> list[str]:
    """Return a list of human-readable error messages (empty list = valid)."""
    errors: list[str] = []
    values = p.as_dict()
    for name, val in values.items():
        if val is None or not math.isfinite(float(val)):
            errors.append(f"{name} must be a finite number.")
    if errors:
        return errors

    if p.R <= 0:
        errors.append("Resistance R must be greater than 0 Ω "
                      "(R = 0 is an ideal loss-less LC circuit that never settles).")
    if p.L <= 0:
        errors.append("Inductance L must be greater than 0 H (L appears in the "
                      "denominator of di/dt).")
    if p.C <= 0:
        errors.append("Capacitance C must be greater than 0 F (C appears in the "
                      "denominator of q/C).")
    if p.T <= 0:
        errors.append("Simulation duration must be greater than 0 s.")
    if p.h <= 0:
        errors.append("Time step h must be greater than 0 s.")
    if p.h > 0 and p.T > 0:
        if p.h >= p.T:
            errors.append("Time step h must be smaller than the simulation duration.")
        elif p.T / p.h > MAX_STEPS:
            errors.append(f"T/h = {p.T / p.h:,.0f} steps exceeds the limit of "
                          f"{MAX_STEPS:,}. Increase h or reduce T.")
    return errors


# --------------------------------------------------------------------------
# Time grid
# --------------------------------------------------------------------------
def time_grid(T: float, h: float) -> np.ndarray:
    """Uniform grid t_n = n*h, n = 0..N with N = round(T/h).

    Using n*h (instead of repeated addition) avoids floating-point drift.
    If T is not an exact multiple of h, the final time is N*h, which differs
    from T by less than h/2.
    """
    n_steps = int(round(T / h))
    n_steps = max(n_steps, 1)
    return np.arange(n_steps + 1, dtype=float) * h


# --------------------------------------------------------------------------
# Right-hand side of the ODE system
# --------------------------------------------------------------------------
def source_voltage(t: float, Vs: float) -> float:
    """DC step source: Vs for t >= 0 (the simulation starts at t = 0)."""
    return Vs if t >= 0 else 0.0


def make_rhs(p: CircuitParams):
    """Return f(t, y) -> dy/dt for the Series RLC state equations."""
    R, L, C, Vs = p.R, p.L, p.C, p.Vs

    def f(t: float, y: np.ndarray) -> np.ndarray:
        q, i = y[0], y[1]
        dq_dt = i
        di_dt = (source_voltage(t, Vs) - R * i - q / C) / L
        return np.array([dq_dt, di_dt])

    return f


def initial_state() -> np.ndarray:
    """q(0) = 0 C, i(0) = 0 A (capacitor uncharged, no current)."""
    return np.array([0.0, 0.0])


def system_matrix(p: CircuitParams) -> np.ndarray:
    """Matrix A of the homogeneous part  y' = A y + b."""
    return np.array([[0.0, 1.0],
                     [-1.0 / (p.L * p.C), -p.R / p.L]])


# --------------------------------------------------------------------------
# Characteristic values and damping classification
# --------------------------------------------------------------------------
def characteristics(p: CircuitParams) -> dict:
    """All characteristic quantities of the circuit (no simulation needed)."""
    alpha = p.R / (2.0 * p.L)                      # neper frequency, 1/s
    omega0 = 1.0 / math.sqrt(p.L * p.C)            # undamped natural freq., rad/s
    zeta = alpha / omega0                          # damping ratio
    classification = classify_damping(zeta)

    disc = alpha ** 2 - omega0 ** 2
    if classification == "Underdamped":
        omega_d = math.sqrt(-disc)
        roots = (complex(-alpha, omega_d), complex(-alpha, -omega_d))
    else:
        omega_d = 0.0
        beta = math.sqrt(max(disc, 0.0))
        roots = (complex(-alpha + beta, 0), complex(-alpha - beta, 0))

    return {
        "alpha": alpha,
        "omega0": omega0,
        "f0": omega0 / (2 * math.pi),
        "zeta": zeta,
        "Q": 1.0 / (2.0 * zeta),
        "omega_d": omega_d,
        "R_critical": 2.0 * math.sqrt(p.L / p.C),
        "classification": classification,
        "roots": roots,
        "tau_env": 1.0 / alpha,                    # envelope time constant e^{-alpha t}
        # Peak time and overshoot only exist for the underdamped case
        "t_peak": math.pi / omega_d if omega_d > 0 else None,
        "overshoot_pct": (100.0 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2))
                          if classification == "Underdamped" else 0.0),
    }


def classify_damping(zeta: float, tol: float = CRITICAL_TOL) -> str:
    """Classify by damping ratio, with a tolerance band for critical damping."""
    if abs(zeta - 1.0) < tol:
        return "Critically damped"
    return "Underdamped" if zeta < 1.0 else "Overdamped"


# --------------------------------------------------------------------------
# Numerical stability of the explicit methods
# --------------------------------------------------------------------------
def stability_report(p: CircuitParams, h: float | None = None) -> dict:
    """Linear-stability check of Euler and Heun for this circuit and step.

    For y' = A y the explicit methods multiply each eigen-mode by
        Euler:  G(z) = 1 + z
        Heun :  G(z) = 1 + z + z^2/2          with z = h*lambda.
    The scheme is stable when |G| <= 1 for every eigenvalue lambda of A.
    """
    # Imported here to avoid a circular import (runge_kutta imports this module).
    from core.runge_kutta import TABLEAUS, stability_function

    h = p.h if h is None else h
    lam = np.linalg.eigvals(system_matrix(p))
    z = h * lam
    g_euler = np.max(np.abs(1 + z))
    g_heun = np.max(np.abs(1 + z + z ** 2 / 2))

    # Largest stable h for Euler, from |1 + h*lambda| <= 1:
    # h <= -2 Re(lambda) / |lambda|^2  for each eigenvalue.
    h_max_euler = float(np.min(-2 * lam.real / np.abs(lam) ** 2))

    # Every method: gain at this h and (numerically) its largest stable h
    gains, stable, h_max = {}, {}, {}
    for m in TABLEAUS:
        g = float(np.max(np.abs(stability_function(m, z))))
        gains[m] = g
        stable[m] = bool(g <= 1.0 + 1e-12)
        h_max[m] = _largest_stable_h(m, lam, stability_function)
    h_max["Euler"] = h_max_euler                      # exact formula
    return {
        "eigenvalues": lam,
        "euler_gain": float(g_euler),
        "heun_gain": float(g_heun),
        "euler_stable": bool(g_euler <= 1.0 + 1e-12),
        "heun_stable": bool(g_heun <= 1.0 + 1e-12),
        "h_max_euler": h_max_euler,
        "gains": gains,
        "stable": stable,
        "h_max": h_max,
    }


def _largest_stable_h(method: str, lam: np.ndarray, R) -> float:
    """First h (scanning upward from 0) where max|R(h*lambda)| exceeds 1."""
    scale = 1.0 / np.max(np.abs(lam))
    hs = np.linspace(0, 6.0 * scale, 6001)[1:]
    g = np.max(np.abs(R(method, np.outer(hs, lam))), axis=1)
    bad = np.where(g > 1.0 + 1e-12)[0]
    if bad.size == 0:
        return float(hs[-1])
    lo = hs[bad[0] - 1] if bad[0] > 0 else 0.0
    hi = hs[bad[0]]
    for _ in range(50):                               # bisection refinement
        mid = 0.5 * (lo + hi)
        if np.max(np.abs(R(method, mid * lam))) > 1.0 + 1e-12:
            hi = mid
        else:
            lo = mid
    return float(lo)
