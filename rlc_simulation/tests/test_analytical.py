"""Tests for the analytical reference, damping classification and validation."""
import numpy as np
import pytest

from core.circuit_model import (CircuitParams, characteristics, classify_damping,
                                validate_params, stability_report)
from core.analytical_solution import analytical_rlc
from core.error_analysis import error_metrics, response_metrics, timestep_experiment

CASES = {
    "Underdamped": CircuitParams(R=10),
    "Critically damped": CircuitParams(R=20),
    "Overdamped": CircuitParams(R=50),
}


@pytest.mark.parametrize("name,p", CASES.items())
def test_classification(name, p):
    assert characteristics(p)["classification"] == name


def test_classification_tolerance():
    assert classify_damping(1.0 + 1e-9) == "Critically damped"
    assert classify_damping(0.999) == "Underdamped"
    assert classify_damping(1.001) == "Overdamped"


def test_damping_ratio_formula():
    ch = characteristics(CircuitParams())
    assert ch["alpha"] == pytest.approx(5.0)
    assert ch["omega0"] == pytest.approx(10.0)
    assert ch["zeta"] == pytest.approx(0.5)
    assert ch["R_critical"] == pytest.approx(20.0)


@pytest.mark.parametrize("p", CASES.values())
def test_initial_conditions(p):
    s = analytical_rlc(p)
    assert s["q"][0] == pytest.approx(0.0, abs=1e-12)
    assert s["i"][0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("p", CASES.values())
def test_dc_steady_state(p):
    s = analytical_rlc(p.replace(T=20.0, h=0.01))
    assert s["vc"][-1] == pytest.approx(p.Vs, rel=1e-6)
    assert s["i"][-1] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("p", CASES.values())
def test_satisfies_differential_equation(p):
    # Check L di/dt + R i + vC = Vs and i = C dvC/dt using central differences
    t = np.linspace(0, 1.5, 30001)
    s = analytical_rlc(p, t)
    dt = t[1] - t[0]
    di = np.gradient(s["i"], dt)
    dv = np.gradient(s["vc"], dt)
    kvl = p.L * di + p.R * s["i"] + s["vc"] - p.Vs
    assert np.max(np.abs(kvl[5:-5])) < 1e-4
    assert np.max(np.abs(p.C * dv - s["i"])[5:-5]) < 1e-6


def test_continuous_across_critical_damping():
    # Solutions just below / at / just above critical R must nearly agree
    t = np.linspace(0, 2, 2001)
    near = [analytical_rlc(CircuitParams(R=r), t)["vc"] for r in (19.999, 20.0, 20.001)]
    assert np.max(np.abs(near[0] - near[1])) < 1e-3
    assert np.max(np.abs(near[2] - near[1])) < 1e-3


def test_underdamped_overshoot_matches_theory():
    p = CircuitParams(T=3.0, h=1e-4)
    s = analytical_rlc(p)
    m = response_metrics(s["t"], s["vc"], p.Vs)
    ch = characteristics(p)
    assert m["overshoot_pct"] == pytest.approx(ch["overshoot_pct"], rel=1e-3)
    assert m["t_peak"] == pytest.approx(ch["t_peak"], abs=2e-4)


def test_error_metrics_known_values():
    m = error_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]))
    assert m["max_abs"] == 2.0
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(np.sqrt(5 / 3))


def test_validation_rejects_invalid_inputs():
    assert validate_params(CircuitParams()) == []
    for bad in ({"R": 0}, {"L": -1}, {"C": 0}, {"h": 0}, {"T": -2}, {"h": 5.0}):
        assert validate_params(CircuitParams().replace(**bad)), bad


def test_stability_limit_euler():
    # Underdamped: Euler stable iff h < 2*alpha/omega0^2 = R*C
    rc = 10 * 0.01
    assert stability_report(CircuitParams(), h=0.9 * rc)["euler_stable"]
    assert not stability_report(CircuitParams(), h=1.1 * rc)["euler_stable"]
    assert stability_report(CircuitParams())["h_max_euler"] == pytest.approx(rc)


def test_timestep_experiment_shows_convergence():
    df = timestep_experiment(CircuitParams(), [0.01, 0.005, 0.001, 0.0005],
                             ["Euler", "Modified Euler (Heun)"])
    for m in df["Method"].unique():
        sub = df[df["Method"] == m].sort_values("h (s)", ascending=False)
        errs = sub["Max |error| vC (V)"].to_numpy()
        assert np.all(np.diff(errs) < 0)          # error shrinks with h
    eu = df[df["Method"] == "Euler"]["Observed order"].dropna()
    he = df[df["Method"] == "Modified Euler (Heun)"]["Observed order"].dropna()
    assert eu.between(0.8, 1.2).all() and he.between(1.7, 2.3).all()


def test_energy_balance_analytical():
    from core.error_analysis import energy
    p = CircuitParams(h=1e-4)
    s = analytical_rlc(p)
    e = energy(p, s["t"], s["q"], s["i"])
    assert np.max(np.abs(e["imbalance"])) < 1e-5 * np.max(e["W_source"])
