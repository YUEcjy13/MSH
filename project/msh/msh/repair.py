"""MSH repair of one failed trajectory (v0.3.1 §4.2–4.7; plan_P0 T5–T8).

Pipeline for a failed trajectory tau:
  1. locator proposes candidate steps with teacher replacements;
  2. counterfactual verification picks the earliest k* where the teacher step
     lets the student finish unaided with Q_hat >= beta;
  3. at s_k*, climb the help ladder L0..L4: sample m student actions under each
     help, estimate Q_hat for each with n unaided continuations;
  4. compute kappa_hat per repairable level (log-probs from a local scorer);
  5. pick the level with minimal kappa, the action the student finds most likely,
     and splice: student prefix + a* (help removed) + a successful unaided continuation.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field

from msh.agent import ReactCodeAgent, extract_code
from msh.counterfactual import QEstimate, estimate_q, first_success, make_step
from msh.kappa import ActionScorer, KappaEstimate, kappa_hat
from msh.ladder import Candidate, TeachingHarness, teacher_step, with_help
from msh.teaching import TeachingVersion
from msh.trace import Step, Trajectory
from msh.splice import verify_spliced


@dataclass
class LevelResult:
    level: int
    help_text: str | None
    audit_ok: bool
    n_sampled: int
    n_accepted: int
    q_values: list[float] = field(default_factory=list)
    kappa: dict | None = None
    # ell prefilter (two-stage ladder): ell of the actions dropped before Q
    n_dropped_ell: int = 0
    dropped_by_ell: list[float] = field(default_factory=list)
    best_action: str | None = None
    # --- added for shared-ladder arm construction -----------------------
    n_sampled_raw: int = 0  # attempts, including generations without code
    kappa_per_token: float | None = None  # always the kappa of eq. (1)
    selection_key: float | None = None  # value the arm actually minimises
    spliced: dict | None = None  # Trajectory json for this level, if exported
    verify: dict | None = None  # replay check for this level, if requested


@dataclass
class RepairResult:
    task_id: str
    status: str  # repaired | multi_step | no_candidates | unrealizable | error
    k_star: int | None = None
    category: str = ""
    error: str = ""
    candidates_tried: list[dict] = field(default_factory=list)
    levels: list[LevelResult] = field(default_factory=list)
    chosen_level: int | None = None
    spliced: dict | None = None  # Trajectory json
    failure_signature: str = ""  # observation at k* (for cluster trigger inference)
    iterations: list[dict] = field(default_factory=list)
    verify: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


class Repairer:
    def __init__(self, teacher, scorer: ActionScorer | None, sample_policy_factory, beta: float = 0.5,
                 m: int = 4, n: int = 4, max_levels_after_first: int = 1, kappa_max: float | None = None,
                 workers: int = 4, max_steps: int = 40, fixed_level: int | None = None,
                 random_level: bool = False, random_seed: int = 20261214,
                 ell_max: float | None = None, selection: str = "kappa", harness_suffix: str = "",
                 teaching_version: TeachingVersion | None = None,
                 help_teacher=None, model_name: str | None = None,
                 full_ladder: bool = False, export_all_levels: bool = False,
                 verify_all_levels: bool = False, continuation_extra: int = 15,
                 verify_harness_suffix: str | None = None,
                 hook_spec: list[dict] | None = None,
                 before_action_spec: list[dict] | None = None):
        self.teaching_version = teaching_version or TeachingVersion()
        self.teacher = teacher
        self.help_teacher = help_teacher or teacher
        self.G = self.teaching_version.harness(teacher, help_teacher=self.help_teacher)
        self.scorer = scorer
        self.sample_policy_factory = sample_policy_factory  # () -> (policy(messages, temperature)), for helped sampling
        self.beta, self.m, self.n = beta, m, n
        self.extra_levels = max_levels_after_first
        self.kappa_max = kappa_max
        # Two-stage ladder filter: drop candidate actions whose emission score
        # ell = -log pi_theta(a) exceeds this **before** paying m*n continuations
        # for estimate_q.  None keeps the historical behaviour (filter after).
        self.ell_max = ell_max
        self.workers = workers
        self.max_steps = max_steps
        self.fixed_level = fixed_level
        self.random_level = random_level
        self.selection = selection
        self.rng = random.Random(random_seed)
        self.agent = ReactCodeAgent(max_steps=max_steps, harness_suffix=harness_suffix)
        # Continuations must use the same student alias as helped sampling;
        # otherwise Stage C silently verifies theta1 repairs with theta0.
        self.model_name = model_name
        # Full ladder: never stop early.  Needed whenever several arms (fixed
        # L0..L4, random, selection-signal ablations) must be built from one
        # shared repair run, so that the arms are paired by construction.
        self.full_ladder = full_ladder
        # Export the spliced trajectory of every accepted level, not just the
        # chosen one, so arm datasets can be built without re-running repair.
        self.export_all_levels = export_all_levels
        self.verify_all_levels = verify_all_levels
        # Extra steps granted to a continuation after the repaired step.  0
        # makes the repair budget identical to the deployment budget, which is
        # what the acceptance criterion should compare against.
        self.continuation_extra = continuation_extra
        self.verify_harness_suffix = verify_harness_suffix
        # Observation hook of the deployment harness; continuations and the
        # replay check must use it too (see counterfactual.estimate_q).
        self.hook_spec = hook_spec or []
        # Pre-execution validator rules of the harness the repair is verified
        # under.  Without them Q_hat measures a system without the validator.
        self.before_action_spec = before_action_spec or []

    def _teacher_usage(self) -> dict:
        out = self.teacher.meter.as_dict()
        if self.help_teacher is not self.teacher:
            out = dict(out)
            out["help_teacher"] = self.help_teacher.meter.as_dict()
        return out

    def _usage_mark(self) -> dict:
        return self._teacher_usage()

    @staticmethod
    def _usage_delta(after: dict, before: dict) -> dict:
        """Subtract two cumulative meter snapshots (per repair, not per run)."""
        def subtract(current, prior):
            if isinstance(current, dict):
                prior = prior if isinstance(prior, dict) else {}
                return {key: subtract(value, prior.get(key, 0))
                        for key, value in current.items()}
            if isinstance(current, (int, float)) and isinstance(prior, (int, float)):
                return current - prior
            return current
        return subtract(after, before)

    def _teacher_usage_delta(self, mark: dict) -> dict:
        return self._usage_delta(self._teacher_usage(), mark)

    # -----------------------------------------------------------------
    def _context(self, traj: Trajectory, k: int) -> tuple[list[dict], str]:
        from appworld import AppWorld
        import uuid, shutil
        from msh.config import DATA_ROOT

        exp = f"msh_scratch/{uuid.uuid4().hex[:12]}"
        with AppWorld(task_id=traj.task_id, experiment_name=exp, random_seed=traj.seed) as w:
            init = self.agent.initial_messages(w)
            instruction = w.task.instruction
        shutil.rmtree(DATA_ROOT / "experiments" / "outputs" / exp, ignore_errors=True)
        msgs = self.agent.fit_history(init, traj.steps[:k])
        return msgs, instruction

    def _kappa(self, level: int, msgs: list[dict], help_text: str | None, accepted: list[Step], m: int) -> KappaEstimate | None:
        if self.scorer is None or not accepted:
            return None
        lw, lo, nt = [], [], []
        for a in accepted:
            lp0, ntok = self.scorer.logprob(msgs, a.assistant)
            if level == 0:
                lp1 = lp0
            elif level == 4:
                lp1 = 0.0
            else:
                lp1, _ = self.scorer.logprob(with_help(msgs, help_text), a.assistant)
            lw.append(lp1); lo.append(lp0); nt.append(ntok)
        return kappa_hat(level, lw, lo, n_sampled=m, n_tokens=nt)

    # -----------------------------------------------------------------
    def _budget(self, k: int, extra: int | None = None) -> int:
        """Continuation step budget after the repaired step.

        ``extra`` defaults to ``self.continuation_extra``.  With ``extra=0`` the
        continuation gets exactly the deployment budget, so a state that only
        succeeds because the repair run may take more steps than a rollout is
        not counted as repaired.
        """
        extra = self.continuation_extra if extra is None else extra
        return max(self.max_steps, k + 1 + extra)

    def _log(self, t0, msg):
        import sys
        print(f"[repair {time.perf_counter() - t0:7.1f}s] {msg}", file=sys.stderr, flush=True)

    def _verify_hook(self):
        if not self.hook_spec:
            return None
        from msh.harness import RecoveryHook
        return RecoveryHook(self.hook_spec)

    def _export_level(self, res: RepairResult, lr: LevelResult, traj: Trajectory, k: int,
                      level: int, a_star: Step, e_star: QEstimate, category: str,
                      kv: float) -> None:
        """Store this level's own spliced trajectory so arms can reuse it.

        The continuation was already produced while estimating Q, so exporting
        costs no extra rollout; only ``verify_all_levels`` adds a replay.
        """
        spliced = first_success(e_star)
        if spliced is None or not spliced.success:
            return
        spliced.steps[k].help_level = level
        spliced.steps[k].help_text = a_star.help_text
        spliced.steps[k].source = a_star.source
        spliced.meta.update({"msh_k_star": k, "msh_level": level,
                             "msh_kappa_per_token": lr.kappa_per_token,
                             "msh_selection_key": kv, "msh_category": category})
        lr.spliced = spliced.to_json()
        if self.verify_all_levels:
            lr.verify = verify_spliced(Trajectory.from_json(lr.spliced),
                                       harness_suffix=self.verify_harness_suffix,
                                       obs_hook=self._verify_hook())

    def repair(self, traj: Trajectory, force: bool = False) -> RepairResult:
        """Repair one decisive step.

        ``force=True`` is used by iterative repair when no candidate reaches
        beta: it takes the earliest candidate with a replacement and keeps the
        best available action/level even if Q_hat < beta, producing a
        ``partial`` continuation for the next iteration.
        """
        t0 = time.perf_counter()
        usage_mark = self._usage_mark()
        self._log(t0, f"start {traj.task_id} steps={len(traj.steps)} force={force}")
        res = RepairResult(task_id=traj.task_id, status="error")
        msgs0, instruction = self._context(traj, 0)
        try:
            cands = self.G.locate_candidates(traj, instruction)
        except Exception as e:
            res.error = f"locator: {e!r}"[:300]
            return res
        self._log(t0, f"locator -> {[c.step for c in cands]}")
        if not cands:
            res.status = "no_candidates"
            return res
        pool = None
        try:
            chosen: Candidate | None = None
            est4: QEstimate | None = None
            for c in cands:
                st = teacher_step(c.step, c)
                if not st.code:
                    continue
                est = estimate_q(traj, c.step, st, n=self.n, max_steps=self._budget(c.step), pool=pool,
                           model_name=self.model_name, harness_suffix=self.agent.harness_suffix,
                           hook_spec=self.hook_spec,
                           before_action_spec=self.before_action_spec)
                self._log(t0, f"candidate k={c.step} q={est.q:.2f} n={est.n}")
                res.candidates_tried.append({"step": c.step, "category": c.category, "error": c.error, "q": est.q, "n": est.n})
                if force:
                    # Iterative repair: take the earliest candidate with a replacement.
                    chosen, est4 = c, est
                    break
                if est.n and est.q >= self.beta:
                    chosen, est4 = c, est
                    break
            if chosen is None:
                res.status = "multi_step"
                return res
            k = chosen.step
            res.k_star, res.category, res.error = k, chosen.category, chosen.error
            res.failure_signature = (traj.steps[k].output or "")[:2000]
            msgs, _ = self._context(traj, k)
            first_ok = None
            best = None  # (kappa, level, step, est)
            if self.fixed_level is not None:
                levels = [self.fixed_level]
            elif self.random_level:
                levels = [self.rng.randrange(5)]
            else:
                levels = list(range(5))
            for level in levels:
                # L0 repairs -> stop: kappa_l >= kappa_0 for every level (v0.3.1 eq. 1b, §4.6).
                # ``full_ladder`` disables both early stops so that every arm can
                # be built from this single run (and eq. 1b stays testable).
                if not self.full_ladder:
                    if first_ok == 0 and level > 0:
                        break
                    if first_ok is not None and level > first_ok + self.extra_levels:
                        break
                if level == 4:
                    # L4 is the teacher's reference-derived action, not a
                    # hidden help string in the prompt.  It is environment-
                    # verified and is the top rung of the defined ladder; keep
                    # audit_ok=True so it is not misclassified as a text leak.
                    acts, ests = [teacher_step(k, chosen)], [est4]
                    hi = None
                    lr = LevelResult(4, None, True, 1, 0)
                    lr.n_sampled_raw = 1
                else:
                    hi = self.G.make_help(level, traj, k, instruction, chosen)
                    lr = LevelResult(level, hi.text, hi.audit_ok, 0, 0)
                    if not hi.audit_ok:
                        res.levels.append(lr)
                        continue
                    policy = self.sample_policy_factory()
                    acts, ests = [], []
                    lr.n_sampled_raw = self.m
                    dropped = 0
                    for _ in range(self.m):
                        po = policy(with_help(msgs, hi.text))
                        st = make_step(k, po.content, source="student", help_level=level, help_text=hi.text)
                        if not st.code:
                            continue
                        # Two-stage filter: the emission score ell = -log pi_theta(a)
                        # costs one forward pass, while estimate_q costs m*n
                        # continuations.  An action the student cannot emit is not
                        # internalisable whatever its Q, so it is dropped before the
                        # expensive stage instead of after (E16: 8 of 17 records had
                        # ell 292-810 and could never be emitted).
                        if self.ell_max is not None and self.scorer is not None:
                            try:
                                lp, _ = self.scorer.logprob(msgs, st.assistant)
                            except Exception as e:
                                self._log(t0, f"ell prefilter failed at L{level}: {e!r}"[:200])
                            else:
                                st_ell = -float(lp)
                                if st_ell > self.ell_max:
                                    dropped += 1
                                    lr.dropped_by_ell.append(st_ell)
                                    continue
                        acts.append(st)
                        ests.append(estimate_q(traj, k, st, n=self.n, max_steps=self._budget(k), pool=pool,
                                           model_name=self.model_name,
                                           harness_suffix=self.agent.harness_suffix,
                                           hook_spec=self.hook_spec,
                                           before_action_spec=self.before_action_spec))
                    lr.n_dropped_ell = dropped
                    # m in eq. (1) is the number of *sampled actions*; a
                    # generation without a code block is not an action.
                    lr.n_sampled = len(acts)
                lr.q_values = [e.q for e in ests]
                self._log(t0, f"level L{level} q={lr.q_values} audit_ok={lr.audit_ok}")
                ok = [(a, e) for a, e in zip(acts, ests) if e.n and (e.q >= self.beta or force)]
                lr.n_accepted = len(ok)
                if ok:
                    # In force mode keep searching every level: the first
                    # "accepted" action may merely be a partial repair.
                    if not force:
                        first_ok = level if first_ok is None else first_ok
                    # A scorer failure (over-long context, vLLM 5xx) must not
                    # kill the whole repair batch: fall back to no kappa.
                    try:
                        ke = self._kappa(level, msgs, hi.text if hi else None, [a for a, _ in ok],
                                         max(lr.n_sampled, 1))
                    except Exception as e:
                        self._log(t0, f"kappa scoring failed at L{level}: {e!r}"[:200])
                        ke = None
                    lr.kappa = asdict(ke) if ke else None
                    lr.kappa_per_token = ke.kappa_per_token if ke else None
                    # most-likely accepted action under the unaided student (fallback: first)
                    a_best, e_best = ok[0]
                    if self.scorer is not None and len(ok) > 1:
                        try:
                            a_best, e_best = max(ok, key=lambda ae: self.scorer.logprob(msgs, ae[0].assistant)[0])
                        except Exception as e:
                            self._log(t0, f"logprob ranking failed at L{level}: {e!r}"[:200])
                    lr.best_action = a_best.assistant
                    if ke is None:
                        kv = float(level)  # without scorer fall back to level order
                    elif self.selection == "dependence":
                        kv = ke.dependence / max(ke.mean_tokens, 1.0)
                    elif self.selection == "rarity":
                        kv = ke.rarity
                    elif self.selection == "level":
                        kv = float(level)
                    else:
                        kv = ke.kappa_per_token
                    lr.selection_key = kv
                    if self.export_all_levels:
                        self._export_level(res, lr, traj, k, level, a_best, e_best,
                                           chosen.category, kv)
                    if best is None or kv < best[0]:
                        best = (kv, level, a_best, e_best)
                res.levels.append(lr)
            if best is None:
                res.status = "unrealizable"
                return res
            kv, level, a_star, e_star = best
            spliced = first_success(e_star)
            if spliced is None and force and e_star.continuations:
                # No unaided continuation succeeded, but iterative repair needs
                # the furthest continuation to locate the next decisive step.
                spliced = e_star.continuations[0]
            if spliced is None:
                res.status = "unrealizable"
                return res
            if self.kappa_max is not None and kv > self.kappa_max and spliced.success:
                res.status = "unrealizable"
                return res
            lr_chosen = next((x for x in res.levels if x.level == level), None)
            kappa_pt = lr_chosen.kappa_per_token if lr_chosen is not None else None
            # the stored step k carries the help metadata, but its assistant text has no help in it
            spliced.steps[k].help_level = level
            spliced.steps[k].help_text = a_star.help_text
            spliced.steps[k].source = a_star.source
            spliced.meta.update({"msh_k_star": k, "msh_level": level,
                                 "msh_kappa_per_token": kappa_pt,
                                 "msh_selection_key": kv,
                                 "msh_category": chosen.category})
            if spliced.success:
                res.status = "repaired"
            elif force:
                res.status = "partial"
            else:
                res.status = "unrealizable"
                return res
            res.chosen_level, res.spliced = level, spliced.to_json()
            if res.status == "repaired":
                # Gate formal SFT data on an independent replay, not just the
                # environment success of the spliced trajectory.
                res.verify = verify_spliced(Trajectory.from_json(res.spliced),
                                            harness_suffix=self.verify_harness_suffix,
                                            obs_hook=self._verify_hook())
            return res
        finally:
            res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1), "teacher": self._teacher_usage_delta(usage_mark)}

    def repair_iterative(self, traj: Trajectory, max_fix: int = 3) -> RepairResult:
        """Iterative repair for multi-step failures (v0.3.1 §4.7).

        The first attempt uses the normal acceptance rule (Q_hat >= beta). If
        that fails, subsequent attempts force a repair at the earliest candidate
        and follow the student's unaided continuation to the next failure. The
        returned trajectory is the final chain; ``iterations`` records each
        forced step and its kappa.
        """
        t0 = time.perf_counter()
        usage_mark = self._usage_mark()
        current = traj
        iterations: list[dict] = []
        last: RepairResult | None = None
        for i in range(max_fix):
            res = self.repair(current, force=(i > 0))
            last = res
            if res.status == "repaired":
                res.iterations = iterations
                res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                            "teacher": self._teacher_usage_delta(usage_mark)}
                return res
            if res.status not in ("multi_step", "partial"):
                res.iterations = iterations
                res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                            "teacher": self._teacher_usage_delta(usage_mark)}
                return res
            if res.status == "multi_step":
                # No candidate reached beta; force the earliest candidate.
                res = self.repair(current, force=True)
                last = res
            if res.status not in ("repaired", "partial") or res.spliced is None:
                res.iterations = iterations
                res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                            "teacher": self._teacher_usage_delta(usage_mark)}
                return res
            meta = res.spliced.get("meta", {})
            iterations.append({
                "iteration": i,
                "k_star": res.k_star,
                "level": res.chosen_level,
                "category": res.category,
                "kappa_per_token": meta.get("msh_kappa_per_token"),
                "status": res.status,
            })
            if res.status == "repaired":
                res.iterations = iterations
                res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                            "teacher": self._teacher_usage_delta(usage_mark)}
                return res
            current = Trajectory.from_json(res.spliced)
            if current.success:
                res.status = "repaired"
                res.iterations = iterations
                res.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                            "teacher": self._teacher_usage_delta(usage_mark)}
                return res
        if last is not None:
            last.status = "multi_step"
            last.iterations = iterations
            last.cost = {"wall_seconds": round(time.perf_counter() - t0, 1),
                         "teacher": self._teacher_usage_delta(usage_mark)}
        return last if last is not None else RepairResult(task_id=traj.task_id, status="error")
