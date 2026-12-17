import pytest

from msh import baselines


def test_families_and_names():
    assert set(baselines.names("repair")) >= {"fixed_L0", "fixed_L4", "random_level", "msh", "psp_sft"}
    assert set(baselines.names("routing")) >= {"ours", "all_internalize", "all_externalize", "random"}
    assert set(baselines.names("system")) >= {"model_only", "harness_only", "alternating", "ours"}


def test_repair_kwargs():
    assert baselines.repair_kwargs("fixed_L2") == {"fixed_level": 2}
    assert baselines.repair_kwargs("random_level") == {"random_level": True}
    assert baselines.repair_kwargs("select_dependence") == {"selection": "dependence"}
    assert baselines.repair_kwargs("msh") == {"selection": "kappa"}


def test_routing_functions_are_callable():
    for name in baselines.names("routing"):
        assert callable(baselines.routing_fn(name))


def test_unknown_and_wrong_family():
    with pytest.raises(KeyError):
        baselines.get("not_a_baseline")
    with pytest.raises(ValueError):
        baselines.repair_kwargs("ours")  # routing
    with pytest.raises(ValueError):
        baselines.routing_fn("fixed_L0")


def test_registry_serializes():
    r = baselines.registry()
    assert r["repair"]["msh"]["family"] == "repair"
    assert r["routing"]["ours"]["params"]["fn"] == "route_ours"
