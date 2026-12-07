"""Tests for the explicit Euler method."""
import numpy as np
import pytest

from core.circuit_model import CircuitParams, time_grid
from core.euler import euler_rlc, euler_rlc_generic, euler_solve
from core.analytical_solution import analytical_rlc
from core.error_analysis import error_metrics


def test_first_step_matches_hand_calculation():
    # With q0 = i0 = 0:  q1 = 0,  i1 = h * Vs / L
    p = CircuitParams()
    s = euler_rlc(p)
    assert s["q"][1] == 0.0
    assert s["i"][1] == pytest.approx(p.h * p.Vs / p.L)


def test_second_step_uses_previous_state():
    # q2 = q1 + h*i1 ; i2 = i1 + h*(Vs - R*i1 - q1/C)/L
    p = CircuitParams()
    s = euler_rlc(p)
    q1, i1 = s["q"][1], s["i"][1]
    assert s["q"][2] == pytest.approx(q1 + p.h * i1)
    assert s["i"][2] == pytest.approx(i1 + p.h * (p.Vs - p.R * i1 - q1 / p.C) / p.L)


def test_explicit_matches_generic_integrator():
    p = CircuitParams(R=7, L=0.5, C=0.02, T=1.0, h=0.002)
    a, b = euler_rlc(p), euler_rlc_generic(p)
    np.testing.assert_allclose(a["q"], b["q"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a["i"], b["i"], rtol=1e-12, atol=1e-15)


def test_scalar_exponential_decay():
    # y' = -y, y(0)=1 -> Euler gives (1-h)^n exactly
    h = 0.1
    t = np.arange(11) * h
    Y = euler_solve(lambda t, y: -y, np.array([1.0]), t)
    np.testing.assert_allclose(Y[:, 0], (1 - h) ** np.arange(11))


def test_first_order_convergence():
    p = CircuitParams(T=1.0)
    errs = []
    hs = [0.002, 0.001, 0.0005]
    for h in hs:
        ph = p.replace(h=h)
        t = time_grid(ph.T, h)
        errs.append(error_metrics(euler_rlc(ph, t)["vc"], analytical_rlc(ph, t)["vc"])["max_abs"])
    orders = [np.log(errs[k] / errs[k + 1]) / np.log(hs[k] / hs[k + 1]) for k in range(2)]
    assert all(0.85 < o < 1.15 for o in orders), orders


def test_euler_steady_state():
    p = CircuitParams(T=10.0, h=0.001)
    s = euler_rlc(p)
    assert s["vc"][-1] == pytest.approx(p.Vs, abs=1e-3)
    assert s["i"][-1] == pytest.approx(0.0, abs=1e-3)


def test_unstable_step_is_not_hidden():
    # h far above the Euler stability limit (RC = 0.1 s here) must blow up
    p = CircuitParams(T=5.0, h=0.15)
    s = euler_rlc(p)
    assert np.max(np.abs(s["vc"])) > 1e3
