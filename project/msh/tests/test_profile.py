"""Profile statistics and routing on synthetic repair records."""

from msh.profile import HelpProfile, deployable_d1


def _repaired(level=2, kappa=0.01, tokens=100, helptext="hint"):
    return {
        "status": "repaired",
        "category": "c",
        "chosen_level": level,
        "levels": [{"level": level, "kappa": {"kappa": kappa * tokens, "mean_tokens": tokens},
                    "help_text": helptext}],
    }


def test_rep_and_cov_are_separate():
    p = HelpProfile()
    p.add(_repaired(kappa=0.01))
    p.add({"status": "unrealizable", "category": "c"})
    c = p.clusters["c"]
    assert c.rep == 0.5
    assert c.cov(0.05) == 0.5
    assert c.cov(0.005) == 0.0


def test_d1_deployability():
    assert deployable_d1([2, 2])
    assert not deployable_d1([1])
    assert not deployable_d1([4])
    assert not deployable_d1([])


def test_route_internalize_externalize_defer():
    p = HelpProfile()
    p.add(_repaired(level=2, kappa=0.01))
    p.add(_repaired(level=2, kappa=0.01))
    p.route(0.05)
    assert p.clusters["c"].route == "internalize"

    p2 = HelpProfile()
    p2.add(_repaired(level=2, kappa=0.50))
    p2.add(_repaired(level=2, kappa=0.50))
    p2.clusters["c"].ext_gain_ci = [0.01, 0.10]
    p2.route(0.05)
    assert p2.clusters["c"].route == "externalize"

    p3 = HelpProfile()
    p3.add(_repaired(level=4, kappa=0.50))
    p3.add(_repaired(level=4, kappa=0.50))
    p3.route(0.05)
    assert p3.clusters["c"].route == "defer"


def test_history_snapshot():
    p = HelpProfile()
    p.add(_repaired(kappa=0.01))
    p.end_round(0.05)
    assert p.clusters["c"].history[-1]["round"] == 1
    assert p.clusters["c"].history[-1]["cov"] == 1.0
