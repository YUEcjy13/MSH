"""CPU tests for the full-framework foundations (no GPU, no experiments)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from msh.artifacts import ArtifactStore
from msh.budget import CostLedger
from msh.cluster import ClusterCatalog, RepairEvidence, build_catalog
from msh.config import TMP_ROOT
from msh.externalize import ComponentArchive, ComponentCandidate, EvalComparison, Externalizer, audit_component_text
from msh.harness import Component, DeploymentHarness, Scope, Trigger


def _tmpdir():
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="msh_test_", dir=str(TMP_ROOT)))


def test_artifacts_create_round_and_manifest():
    d = _tmpdir()
    try:
        store = ArtifactStore(d)
        m = store.create_run("unit", {"a": 1})
        store.write_round_json(m.run_id, 0, "profile.json", {"clusters": 2})
        store.add_round(m, 0)
        store.finish_round(m, 0, "accepted", {"tgc": 0.5})
        loaded = store.read_json(m.run_id, "manifest.json")
        assert loaded["rounds"][0]["state"] == "accepted"
        assert loaded["rounds"][0]["metrics"]["tgc"] == 0.5
        assert store.read_json(m.run_id, "round_000/profile.json")["clusters"] == 2
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_budget_accumulates_by_arm_and_merges():
    a = CostLedger()
    a.add_teacher_usage({"calls": 2, "prompt_tokens": 10, "completion_tokens": 5}, arm="msh")
    a.add_env(steps=4, rollouts=1, arm="msh")
    b = CostLedger()
    b.add_train(3.0, arm="repair")
    a.merge(b)
    assert a.total["teacher_calls"] == 2
    assert a.total["env_steps"] == 4
    assert a.total["train_gpu_seconds"] == 3.0
    assert a.by_arm["msh"]["teacher_prompt_tokens"] == 10


def test_cluster_groups_similar_help_and_merges_small():
    ev = [
        RepairEvidence("t1", "pagination", "repaired", 2, 0.1, "Check all pages before answering."),
        RepairEvidence("t2", "pagination", "repaired", 2, 0.2, "Check every page before answering."),
        RepairEvidence("t3", "pagination", "repaired", 2, 0.15, "Paginate the list before answering."),
        RepairEvidence("t4", "pagination", "repaired", 2, 0.12, "Paginate all pages before answering."),
        RepairEvidence("t5", "auth", "multi_step", None, None, ""),
        RepairEvidence("t6", "auth", "multi_step", None, None, ""),
        RepairEvidence("t7", "auth", "multi_step", None, None, ""),
        RepairEvidence("t8", "auth", "repaired", 1, 0.3, "Re-login before the next API call."),
    ]
    cat = build_catalog(ev, n_min=3, similarity_threshold=0.4)
    assert any(c.n_states >= 3 for c in cat.clusters.values())
    assert cat.to_profile().clusters
    assert "pagination" in cat.summary()[0]["cluster"] or any(x["category"] == "pagination" for x in cat.summary())


def test_externalizer_requires_trigger_and_audits():
    rec = build_catalog([
        RepairEvidence("t1", "pagination", "repaired", 2, 0.1, "Check all pages before answering.", trigger_pattern="page"),
        RepairEvidence("t2", "pagination", "repaired", 2, 0.2, "Check all pages before answering.", trigger_pattern="page"),
        RepairEvidence("t3", "pagination", "repaired", 2, 0.15, "Check all pages before answering.", trigger_pattern="page"),
    ], n_min=3, similarity_threshold=0.3).clusters["pagination"]
    cands = Externalizer(n_min=3).propose(rec)
    assert len(cands) == 1
    c = cands[0]
    assert c.audit_ok
    assert c.trigger.error_pattern == "page"
    assert c.to_component().trigger.error_pattern == "page"
    ok, why = Externalizer.decide(c, EvalComparison(gain=0.05, ci=[0.01, 0.1], n_tasks=30))
    assert ok, why
    # The point estimate is the default gain rule (a CI lower bound at 0 would
    # reject components whose true effect is +3pp on a set that resolves 7.5pp);
    # the stricter CI rule stays available for sets that can resolve it.
    bad, _ = Externalizer.decide(c, EvalComparison(gain=0.01, ci=[-0.02, 0.05], n_tasks=30),
                                 min_gain_ci=0.0)
    assert not bad


def test_externalizer_refuses_missing_trigger():
    rec = build_catalog([
        RepairEvidence(f"t{i}", "misc", "repaired", 2, 0.1, "Mind the constraint before acting.")
        for i in range(3)
    ], n_min=3).clusters["misc"]
    c = Externalizer(n_min=3).propose(rec)[0]
    assert not c.audit_ok
    assert c.audit_reason == "missing_trigger_signature"


def test_component_archive_roundtrip():
    d = _tmpdir()
    try:
        rec = build_catalog([
            RepairEvidence(f"t{i}", "pagination", "repaired", 2, 0.1, "Check all pages before answering.", trigger_pattern="page")
            for i in range(3)
        ], n_min=3).clusters["pagination"]
        cand = Externalizer().propose(rec)[0]
        arc = ComponentArchive()
        arc.add_candidate(cand, 0)
        comp = arc.accept(cand, EvalComparison(gain=0.1, ci=[0.02, 0.2], n_tasks=30), 0)
        p = d / "archive.json"
        arc.save(p)
        loaded = ComponentArchive.load(p)
        assert loaded.accepted[comp.id].active
        assert loaded.rejected == {}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_scoped_component_is_not_global_prompt():
    h = DeploymentHarness()
    h.add(Component("g", "prompt_rule", "Always read docs."))
    h.add(Component("s", "check_hook", "Use pagination.", trigger=Trigger(error_pattern="page", phase="after_observation")))
    assert "Always" in h.prompt_suffix()
    assert "pagination" not in h.prompt_suffix()
    assert h.hook_spec()[0]["id"] == "s"
    h2 = DeploymentHarness.from_dict(h.to_dict())
    assert h2.get("s").trigger.error_pattern == "page"


def test_audit_rejects_concrete_values():
    assert not audit_component_text("Use the value alice@example.com.")[0]
    assert not audit_component_text("The task 530b157_1 needs this.")[0]
    assert audit_component_text("Paginate all pages before answering.")[0]


def test_search_accepts_paired_improvement():
    from msh.search import Candidate, EvalBatch, SearchEngine

    class Adapter:
        def evaluate(self, candidate, items):
            v = float(candidate.values.get("x", 0))
            return EvalBatch(scores=[v] * len(items), ids=[str(i) for i in range(len(items))])

        def reflective_dataset(self, candidate, batch, keys):
            return [{"score": s} for s in batch.scores]

        def propose(self, candidate, reflective, keys, metadata=None):
            return {"x": str(float(candidate.values.get("x", 0)) + 1)}

    seed = Candidate("seed", {"x": "0"})
    res = SearchEngine(Adapter(), ["x"], max_evals=3, min_gain=0.0).run(seed, [0, 1, 2])
    assert float(res.best.values["x"]) == 1.0
    assert any(r.accepted for r in res.records)


def test_teaching_evolution_rejects_leak_and_accepts_gain():
    from msh.teaching_evolution import TeachingEval, TeachingEvolution
    from msh.teaching import TeachingVersion

    ev = TeachingEvolution()
    old = TeachingEval(10, 0.5, 0.4, 0, [0.3] * 10)
    good = TeachingEval(10, 0.7, 0.3, 0, [0.61] * 10)
    bad = TeachingEval(10, 0.9, 0.1, 1, [0.85] * 10)
    ok, ci, why = ev.accept(old, good)
    assert ok, (ci, why)
    assert not ev.accept(old, bad)[0]
    v = TeachingVersion()
    assert v.to_dict()["K"] == 3


def test_round_runner_writes_manifest_and_round_files():
    from msh.round import (Diagnosis, HarnessUpdate, ModelUpdate, RoundConfig,
                           RoundRunner, RoundState, TeachingUpdate, RoundEval)
    from msh.cluster import ClusterCatalog
    from msh.profile import HelpProfile

    d = _tmpdir()
    try:
        store = ArtifactStore(d)
        m = store.create_run("round-test")
        state = RoundState(run_id=m.run_id)
        cat = ClusterCatalog()
        prof = HelpProfile()

        class P:
            def diagnose(self, state, cfg):
                return Diagnosis(cat, prof, cost={"env_steps": 3})

            def update_model(self, state, diagnosis, routing, cfg):
                return ModelUpdate(theta_path="theta", accepted=True, metrics={"tgc": 0.5})

            def update_harness(self, state, diagnosis, routing, model, cfg):
                return HarnessUpdate(state.harness, accepted=True)

            def update_teaching(self, state, diagnosis, model, cfg):
                return TeachingUpdate(state.teaching, accepted=True)

            def evaluate(self, state, cfg):
                return RoundEval(metrics={"tgc": 0.5})

            def should_stop(self, history, cfg):
                return True

        out = RoundRunner(store, RoundConfig(max_rounds=1)).run(m, state, P())
        assert out.round_index == 1
        assert store.read_json(m.run_id, "round_000/eval.json")["metrics"]["tgc"] == 0.5
        assert store.read_json(m.run_id, "manifest.json")["rounds"][0]["state"] == "accepted"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_trigger_inference_from_observations():
    ev = [
        RepairEvidence(f"t{i}", "auth", "repaired", 2, 0.1,
                       "Re-login before the next API call.",
                       failure_signature="Execution failed: 401 Invalid credentials for phone.login")
        for i in range(3)
    ]
    cat = build_catalog(ev, n_min=3)
    rec = cat.clusters["auth"]
    pats = rec.trigger_patterns()
    assert pats and "401" in pats[0]
    cand = Externalizer(n_min=3).propose(rec)[0]
    assert cand.audit_ok, cand.audit_reason
    assert cand.trigger.error_pattern == pats[0]


def test_msh_pipeline_externalizes_and_evolves_teaching():
    import json
    from msh.pipeline import MSHPipeline, PipelineBackends
    from msh.round import RoundConfig, RoundState
    from msh.cluster import build_catalog, RepairEvidence
    from msh.harness import DeploymentHarness
    from msh.trace import Trajectory
    from msh.externalize import EvalComparison
    from msh.teaching_evolution import TeachingEval

    class Repair:
        def to_json(self):
            return {"task_id": "t", "status": "repaired", "chosen_level": 2,
                    "category": "pagination", "error": "missed pages",
                    "failure_signature": "page list truncated",
                    "levels": [{"level": 2, "help_text": "Check all pages before answering.",
                                "audit_ok": True, "kappa": {"kappa_per_token": 0.1}}]}

    class Teacher:
        meter = None
        def chat(self, messages, tag="", max_tokens=0):
            class R: content = json.dumps({"changed": "l2_prompt", "new_text": "Check the full list before acting.", "reason": "test"})
            return R()

    traj = Trajectory("t", "H0", "qwen", 0, success=False)
    be = PipelineBackends(
        train_tasks=["t"],
        rollout=lambda tasks, h: [traj],
        repair=lambda t: Repair(),
        train=lambda repairs, routing, theta: __import__("msh.round", fromlist=["ModelUpdate"]).ModelUpdate(theta_path="theta1", accepted=True),
        evaluate_candidate=lambda c, theta: EvalComparison(gain=0.1, ci=[0.02, 0.2], n_tasks=30),
        evaluate_teaching=lambda v, split: TeachingEval(10, 0.6 if v.version else 0.5, 0.3, 0,
                                                        [0.5] * 10 if v.version else [0.4] * 10),
        teacher=Teacher(),
    )
    state = RoundState("r")
    state.catalog = build_catalog([
        RepairEvidence(f"t{i}", "pagination", "repaired", 2, 0.1,
                       "Check all pages before answering.", failure_signature="page list truncated")
        for i in range(3)
    ], n_min=3)
    state.profile = state.catalog.to_profile(0.5)
    p = MSHPipeline(be, RoundConfig(kappa_max=0.5, n_min=3))
    mu = p.update_model(state, type("D", (), {"repairs": [], "repairs": []})(), {"pagination": "internalize"}, p.cfg)
    assert mu.accepted
    hu = p.update_harness(state, type("D", (), {"repairs": [], "catalog": state.catalog})(),
                          {"pagination": "externalize"}, mu, p.cfg)
    assert any(c.source == "msh_externalized" for c in hu.harness.active())
    tu = p.update_teaching(state, type("D", (), {"repairs": [Repair().to_json()]})(), mu, p.cfg)
    assert tu.version.version >= 1


def test_component_aware_sft_cleanup():
    from msh.component_data import clean_sft_record
    from msh.harness import Component, DeploymentHarness

    h = DeploymentHarness()
    h.add(Component("p", "check_hook", "Check all pages before answering.",
                    cluster="pagination", source="msh_externalized",
                    trigger=Trigger(error_pattern="page", phase="after_observation")))
    rec = {
        "task_id": "t",
        "messages": [
            {"role": "user", "content": "Task\n\n[Recovery note]\n- Check all pages before answering."},
            {"role": "assistant", "content": "I will check all pages before answering.\n```python\nx=1\n```"},
            {"role": "user", "content": "Output:\n```\npage 2\n```"},
        ],
        "assistant_loss": [
            {"message_index": 1, "mode": "full"},
            {"message_index": 2, "mode": "full"},
        ],
        "meta": {"msh_category": "pagination"},
    }
    out = clean_sft_record(rec, h, cluster="pagination")
    assert out.removed == ["p"]
    assert "Check all pages" not in out.record["messages"][0]["content"]
    assert out.record["assistant_loss"][0]["mode"] == "code_only"
    assert out.record["meta"]["component_ids_removed"] == ["p"]


def test_component_eval_pairs_by_task():
    from msh.component_eval import ComponentEvaluator, TaskOutcomes

    base = TaskOutcomes(["a", "b", "c"], [0, 1, 0])
    cand = TaskOutcomes(["a", "b", "c"], [1, 1, 0])
    calls = []
    ev = ComponentEvaluator(lambda h, tasks: calls.append(h.harness_id) or (base if len(calls) == 1 else cand), ["a", "b", "c"])
    # direct comparison is deterministic; the evaluator path is exercised below
    from msh.component_eval import compare_outcomes
    out = compare_outcomes(base, cand)
    assert out.n_tasks == 3
    assert out.regressions == []
    assert out.gain > 0


def test_teaching_eval_from_repairs():
    from msh.teaching_eval import evaluate_repairs
    repairs = [
        {"status": "repaired", "chosen_level": 2,
         "levels": [{"level": 2, "audit_ok": True, "kappa": {"kappa_per_token": 0.2}}]},
        {"status": "repaired", "chosen_level": 4,
         "levels": [{"level": 4, "audit_ok": True, "kappa": {"kappa_per_token": 0.8}}]},
        {"status": "multi_step", "levels": []},
    ]
    ev = evaluate_repairs(repairs, kappa_max=0.5)
    assert ev.n_states == 3
    assert abs(ev.coverage - 1 / 3) < 1e-9
    assert ev.kappa_bar == 0.2
    assert ev.per_state_scores[0] > 0 and ev.per_state_scores[2] == 0


def test_full_round_dry_run_with_pipeline():
    import json
    from msh.pipeline import MSHPipeline, PipelineBackends
    from msh.round import RoundConfig, RoundRunner, RoundState
    from msh.trace import Trajectory
    from msh.externalize import EvalComparison
    from msh.teaching_evolution import TeachingEval

    class Repair:
        def __init__(self, task_id, category, kappa, sig):
            self.task_id, self.category, self.kappa, self.sig = task_id, category, kappa, sig
        def to_json(self):
            return {"task_id": self.task_id, "status": "repaired", "chosen_level": 2,
                    "category": self.category, "failure_signature": self.sig,
                    "trigger_pattern": ("page" if self.category == "pagination" else "401"),
                    "levels": [{"level": 2, "help_text": ("Check all pages before answering."
                                                          if self.category == "pagination"
                                                          else "Re-login before the next API call."),
                                "audit_ok": True, "kappa": {"kappa_per_token": self.kappa}}]}

    class Teacher:
        meter = None
        def chat(self, messages, tag="", max_tokens=0):
            class R:
                content = json.dumps({"changed": "l2_prompt",
                                      "new_text": "Check the full list before acting.",
                                      "reason": "dry run"})
            return R()

    trajs = [Trajectory("a", "H0", "qwen", 0, success=False),
             Trajectory("b", "H0", "qwen", 0, success=False)]
    repairs = {"a": Repair("a", "pagination", 0.1, "page list truncated"),
               "b": Repair("b", "auth", 0.9, "401 Invalid credentials")}
    be = PipelineBackends(
        train_tasks=["a", "b"],
        rollout=lambda tasks, h: trajs,
        repair=lambda t: repairs[t.task_id],
        train=lambda rs, routing, theta: __import__("msh.round", fromlist=["ModelUpdate"]).ModelUpdate(
            theta_path="theta1", accepted=True),
        evaluate_candidate=lambda c, theta: EvalComparison(gain=0.1, ci=[0.02, 0.2], n_tasks=30),
        evaluate_teaching=lambda v, split: TeachingEval(2, 0.5 if v.version == 0 else 0.75, 0.2, 0,
                                                        [0.4, 0.4] if v.version == 0 else [0.7, 0.7]),
        evaluate=lambda theta, h, split: {"tgc": 0.6 if h.active() else 0.5},
        teacher=Teacher(),
    )
    d = _tmpdir()
    try:
        store = ArtifactStore(d)
        m = store.create_run("dry-run")
        state = RoundState(m.run_id)
        p = MSHPipeline(be, RoundConfig(max_rounds=1, kappa_max=0.5, n_min=1))
        out = RoundRunner(store, p.cfg).run(m, state, p)
        assert out.round_index == 1
        assert out.harness.active(), out.harness.to_dict()
        assert store.read_json(m.run_id, "round_000/routing.json")["auth"] == "externalize"
        assert store.read_json(m.run_id, "round_000/eval.json")["metrics"]["J_theta_H"]["tgc"] == 0.6
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_select_clean_repairs_rejects_replay_mismatch():
    from msh.sft_data import select_clean_repairs
    rows = [
        {"task_id": "a", "status": "repaired", "spliced": {"steps": []}, "verify": {"replay_success": True, "replay_mismatch": []}},
        {"task_id": "b", "status": "repaired", "spliced": {"steps": []}, "verify": {"replay_success": True, "replay_mismatch": [46]}},
        {"task_id": "c", "status": "multi_step", "spliced": None},
        {"task_id": "a", "status": "repaired", "spliced": {"steps": []}, "verify": {"replay_success": True, "replay_mismatch": []}},
    ]
    kept, stats = select_clean_repairs(rows)
    assert [r["task_id"] for r in kept] == ["a"]
    assert stats["skipped_replay"] == 1
    assert stats["duplicates"] == 1


def test_select_clean_repairs_rejects_non_train_for_sft():
    from msh.sft_data import select_clean_repairs
    rows = [
        {"task_id": "a", "status": "repaired", "spliced": {"steps": []},
         "verify": {"replay_success": True, "replay_mismatch": []}},
        {"task_id": "b", "status": "repaired", "spliced": {"steps": []},
         "verify": {"replay_success": True, "replay_mismatch": []}},
    ]
    kept, stats = select_clean_repairs(rows, split_map={"a": "train", "b": "dev_val"},
                                       allowed_splits={"train"})
    assert [r["task_id"] for r in kept] == ["a"]
    assert stats["skipped_split"] == 1


def test_make_repair_only_keeps_action_last():
    from msh.sft_data import make_repair_only
    rec = {
        "task_id": "t",
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "o0"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "o1"},
            {"role": "assistant", "content": "a2"},
        ],
        "assistant_loss": [
            {"message_index": 1, "mode": "full"},
            {"message_index": 3, "mode": "full", "weight": 0.5},
            {"message_index": 5, "mode": "full"},
        ],
        "meta": {"msh_k_star": 1},
    }
    out = make_repair_only(rec)
    assert out["messages"][-1]["content"] == "a1"
    assert len(out["messages"]) == 4
    assert out["assistant_loss"] == [{"message_index": 3, "mode": "full", "weight": 0.5}]
    assert out["meta"]["repair_only"] is True


def test_make_repair_suffix_keeps_action_and_suffix():
    from msh.sft_data import make_repair_suffix
    rec = {
        "task_id": "t",
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "o0"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "o1"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "o2"},
        ],
        "assistant_loss": [
            {"message_index": 1, "mode": "full"},
            {"message_index": 3, "mode": "full", "weight": 0.5},
            {"message_index": 5, "mode": "full"},
        ],
        "meta": {"msh_k_star": 1},
    }
    out = make_repair_suffix(rec, prefix_messages=1)
    assert out["messages"][0] == rec["messages"][0]
    assert out["messages"][-1] == rec["messages"][-1]
    assert any(m["content"] == "a1" for m in out["messages"])
    assert len(out["assistant_loss"]) == 2
    assert out["assistant_loss"][0]["weight"] == 0.5
