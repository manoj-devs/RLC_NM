"""The rule-based text must agree with the computed numbers."""
import numpy as np

from core.circuit_model import CircuitParams, characteristics
from core.error_analysis import run_simulation, CORE_METHODS, response_metrics
from components.explain import conclusions, explain_change, EXPERIMENTS, experiment_observations


def test_conclusion_states_heun_beats_euler_at_default():
    text = " ".join(conclusions(run_simulation(CircuitParams(), CORE_METHODS)))
    assert "Modified Euler produced lower RMSE than Euler for the selected time step" in text


def test_explain_change_reports_class_change():
    msgs = " ".join(explain_change(CircuitParams(R=10), CircuitParams(R=60)))
    assert "underdamped to overdamped" in msgs and "increased the resistance" in msgs


def test_guided_experiment_answer_keys_match_simulation():
    expect_class = {"under": "Underdamped", "critical": "Critically damped", "over": "Overdamped"}
    for exp in EXPERIMENTS:
        p = CircuitParams(**exp["params"])
        res = run_simulation(p, CORE_METHODS)
        assert experiment_observations(exp, res)
        if exp["id"] in expect_class:
            assert characteristics(p)["classification"] == expect_class[exp["id"]]
        if exp["id"] == "under":
            assert response_metrics(res["t"], res["Analytical"]["vc"], p.Vs)["overshoot_pct"] > 10
        if exp["id"] in ("critical", "over"):
            assert response_metrics(res["t"], res["Analytical"]["vc"], p.Vs)["overshoot_pct"] < 0.05
        if exp["id"] == "accuracy":
            e = res["errors"]
            assert e["Modified Euler (Heun)"]["vc"]["rmse"] < e["Euler"]["vc"]["rmse"]
        if exp["id"] == "stability":
            assert not res["stability"]["stable"]["Euler"]
            assert res["errors"]["Euler"]["vc"]["max_abs"] > 5 * p.Vs
