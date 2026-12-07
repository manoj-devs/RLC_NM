"""Tests for the higher-order extension methods (RK4, Butcher RK5) and stability."""
import math

import numpy as np
import pytest

from core.circuit_model import CircuitParams, time_grid, stability_report
from core.runge_kutta import (rk4_rlc, brk5_rlc, rk4_rlc_generic, brk5_rlc_generic,
                              rk4_solve, brk5_solve, stability_polynomial, stability_function)
from core.analytical_solution import analytical_rlc
from core.error_analysis import error_metrics, timestep_experiment, step_details


@pytest.mark.parametrize("fast,generic", [(rk4_rlc, rk4_rlc_generic), (brk5_rlc, brk5_rlc_generic)])
def test_fast_matches_generic(fast, generic):
    p = CircuitParams(R=35, L=2, C=0.005, T=1.0, h=0.004)
    a, b = fast(p), generic(p)
    np.testing.assert_allclose(a["q"], b["q"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a["i"], b["i"], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("solver,order", [(rk4_solve, 4), (brk5_solve, 5)])
def test_scalar_exponential_order(solver, order):
    # y' = -y, y(1) = e^-1; global error should scale like h^order
    errs = []
    for N in (10, 20):
        t = np.linspace(0, 1, N + 1)
        errs.append(abs(solver(lambda t, y: -y, np.array([1.0]), t)[-1, 0] - math.exp(-1)))
    obs = math.log(errs[0] / errs[1]) / math.log(2)
    assert abs(obs - order) < 0.3, obs


@pytest.mark.parametrize("solver,order", [(rk4_rlc, 4), (brk5_rlc, 5)])
def test_rlc_convergence_order(solver, order):
    p = CircuitParams(T=1.0)
    hs = [0.02, 0.01, 0.005]
    errs = []
    for h in hs:
        ph = p.replace(h=h)
        t = time_grid(ph.T, h)
        errs.append(error_metrics(solver(ph, t)["vc"], analytical_rlc(ph, t)["vc"])["max_abs"])
    orders = [math.log(errs[k] / errs[k + 1]) / math.log(2) for k in range(2)]
    assert all(abs(o - order) < 0.35 for o in orders), orders


def test_stability_polynomials():
    np.testing.assert_allclose(stability_polynomial("Euler"), [1, 1])
    np.testing.assert_allclose(stability_polynomial("Modified Euler (Heun)"), [1, 1, 0.5])
    np.testing.assert_allclose(stability_polynomial("RK4"), [1, 1, 1 / 2, 1 / 6, 1 / 24])
    c = stability_polynomial("Butcher RK5")
    # A 5th-order method matches e^z up to z^5
    np.testing.assert_allclose(c[:6], [1, 1, 1 / 2, 1 / 6, 1 / 24, 1 / 120], atol=1e-14)


def test_rk4_real_axis_stability_limit():
    # RK4 is stable on the negative real axis for z >= -2.785...
    assert abs(stability_function("RK4", -2.78)) < 1
    assert abs(stability_function("RK4", -2.80)) > 1


def test_higher_order_more_stable_and_more_accurate():
    p = CircuitParams()
    rep = stability_report(p)
    assert rep["h_max"]["RK4"] > rep["h_max"]["Modified Euler (Heun)"] > 0
    df = timestep_experiment(p, [0.01, 0.005])
    e = df[df["h (s)"] == 0.005].set_index("Method")["RMSE vC (V)"]
    assert e["Butcher RK5"] < e["RK4"] < e["Modified Euler (Heun)"] < e["Euler"]


def test_step_details_match_solvers():
    from core.euler import euler_rlc
    from core.modified_euler import heun_rlc
    p = CircuitParams()
    d = step_details(p, "Euler", 3)
    s = euler_rlc(p)
    np.testing.assert_allclose(d["i_n+1 (A)"], s["i"][1:4])
    d = step_details(p, "Modified Euler (Heun)", 3)
    s = heun_rlc(p)
    np.testing.assert_allclose(d["q_n+1 (C)"], s["q"][1:4])
