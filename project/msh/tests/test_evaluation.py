from msh.evaluation import TwoByTwo, interaction_term, paired_delta


def test_interaction_term():
    assert interaction_term(0.6, 0.5, 0.45, 0.4) == 0.6 - 0.5 - 0.45 + 0.4
    t = TwoByTwo(0.6, 0.5, 0.45, 0.4)
    assert abs(t.interaction - 0.05) < 1e-12
    assert abs(t.harness_gain - 0.1) < 1e-12
    assert abs(t.model_gain - 0.15) < 1e-12
    assert t.to_dict()["interaction"] == t.interaction


def test_paired_delta():
    r = paired_delta([1, 1, 0, 1], [0, 1, 0, 0], n_boot=500)
    assert r["n"] == 4
    assert abs(r["delta"] - 0.5) < 1e-12
    assert r["ci95"][0] <= r["delta"] <= r["ci95"][1]
