"""Routing baselines on a synthetic profile."""

from msh.profile import ClusterStats, HelpProfile
from msh.routing import (
    route_all_externalize,
    route_all_internalize,
    route_cove,
    route_fault_side,
    route_random,
)


def _profile():
    p = HelpProfile()
    p.clusters["a"] = ClusterStats("a", n_states=1)
    p.clusters["b"] = ClusterStats("b", n_states=1)
    return p


def test_all_and_random():
    p = _profile()
    assert set(route_all_internalize(p).values()) == {"internalize"}
    assert set(route_all_externalize(p).values()) == {"externalize"}
    r = route_random(p, seed=0)
    assert set(r) == {"a", "b"}
    assert all(v in ("internalize", "externalize", "defer") for v in r.values())


def test_fault_side_and_cove():
    p = _profile()
    assert route_fault_side(p, {"a": "MODEL", "b": "HARNESS"}) == {"a": "internalize", "b": "externalize"}
    p = _profile()
    assert route_cove(p, {"a": "parametric", "b": "harness"}) == {"a": "internalize", "b": "externalize"}
