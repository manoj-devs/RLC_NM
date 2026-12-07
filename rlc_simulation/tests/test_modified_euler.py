"""Tests for the Modified Euler (Heun / explicit trapezoidal) method."""
import numpy as np
import pytest

from core.circuit_model import CircuitParams, time_grid
from core.modified_euler import heun_rlc, heun_rlc_generic, heun_solve
from core.euler import euler_rlc
from core.analytical_solution import analytical_rlc
from core.error_analysis import error_metrics, run_simulation, ALL_METHODS


def test_first_step_matches_hand_calculation():
    p = CircuitParams()
    h, Vs, R, L, C = p.h, p.Vs, p.R, p.L, p.C
    # k1 = [0, Vs/L];  predictor = [0, h Vs/L]
    i_p = h * Vs / L
    k2 = [i_p, (Vs - R * i_p - 0.0 / C) / L]
    q1 = 0.5 * h * (0.0 + k2[0])
    i1 = 0.5 * h * (Vs / L + k2[1])
    s = heun_rlc(p)
    assert s["q"][1] == pytest.approx(q1)
    assert s["i"][1] == pytest.approx(i1)


def test_explicit_matches_generic_integrator():
    p = CircuitParams(R=35, L=2, C=0.005, T=1.5, h=0.003)
    a, b = heun_rlc(p), heun_rlc_generic(p)
    np.testing.assert_allclose(a["q"], b["q"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a["i"], b["i"], rtol=1e-12, atol=1e-15)


def test_scalar_exponential_decay():
    # Heun on y' = -y gives the factor (1 - h + h^2/2) per step
    h = 0.1
    t = np.arange(11) * h
    Y = heun_solve(lambda t, y: -y, np.array([1.0]), t)
    np.testing.assert_allclose(Y[:, 0], (1 - h + h * h / 2) ** np.arange(11))


def test_second_order_convergence():
    p = CircuitParams(T=1.0)
    hs = [0.004, 0.002, 0.001]
    errs = []
    for h in hs:
        ph = p.replace(h=h)
        t = time_grid(ph.T, h)
        errs.append(error_metrics(heun_rlc(ph, t)["vc"], analytical_rlc(ph, t)["vc"])["max_abs"])
    orders = [np.log(errs[k] / errs[k + 1]) / np.log(hs[k] / hs[k + 1]) for k in range(2)]
    assert all(1.8 < o < 2.2 for o in orders), orders


@pytest.mark.parametrize("R", [10.0, 20.0, 50.0])
def test_heun_more_accurate_than_euler(R):
    p = CircuitParams(R=R)
    t = time_grid(p.T, p.h)
    ex = analytical_rlc(p, t)
    e_eu = error_metrics(euler_rlc(p, t)["vc"], ex["vc"])["rmse"]
    e_he = error_metrics(heun_rlc(p, t)["vc"], ex["vc"])["rmse"]
    assert e_he < e_eu


def test_methods_share_grid_parameters_and_initial_conditions():
    p = CircuitParams()
    res = run_simulation(p, ALL_METHODS)
    for m in ALL_METHODS:
        assert res[m]["t"] is res["t"]
        assert res[m]["q"][0] == 0.0 and res[m]["i"][0] == 0.0
    assert len(res[ALL_METHODS[0]]["t"]) == len(res[ALL_METHODS[1]]["t"]) == len(res["Analytical"]["t"])
