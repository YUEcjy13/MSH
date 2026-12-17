"""Failure-cluster construction for the help profile.

The method document clusters by (a) error category and (b) help-content
similarity, then merges undersized clusters and splits incoherent ones.  This
module is deliberately deterministic and model-free: it can run on CPU before
any GPU experiment.

The output is a catalog of clusters.  ``to_profile`` fills the storage-first
``HelpProfile`` used by routing, while the catalog keeps the richer evidence
(representative help, trigger pattern, D1–D4 inputs) needed by externalization.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from msh.profile import ClusterStats, HelpProfile

STOPWORDS = {
    "the", "a", "an", "to", "of", "and", "or", "in", "on", "for", "with", "is",
    "are", "be", "this", "that", "it", "as", "at", "by", "from", "should", "must",
    "task", "agent", "step", "code", "use", "using", "user", "you", "your", "not",
    "do", "does", "did", "if", "then", "than", "so", "but", "can", "will", "would",
    "before", "after", "instead", "only", "all", "any", "more", "less", "when",
}


def _tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        w for w in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())
        if len(w) > 2 and w not in STOPWORDS
    }


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class RepairEvidence:
    task_id: str
    category: str
    status: str
    level: int | None = None
    kappa_per_token: float | None = None
    help_text: str = ""
    error: str = ""
    deployable: bool | None = None
    trigger_pattern: str = ""
    failure_signature: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def repaired(self) -> bool:
        return self.status == "repaired" and self.level is not None

    @classmethod
    def from_repair_json(cls, d: dict, task_id: str | None = None) -> "RepairEvidence":
        tid = task_id or str(d.get("task_id", "?"))
        status = str(d.get("status", "error"))
        level = d.get("chosen_level")
        kappa = None
        help_text = ""
        lr = next((x for x in d.get("levels", []) if x.get("level") == level), None)
        if lr:
            help_text = lr.get("help_text") or ""
            if lr.get("kappa"):
                k = lr["kappa"]
                kappa = k.get("kappa_per_token")
                if kappa is None:
                    kappa = float(k.get("kappa", 0.0)) / max(float(k.get("mean_tokens", 1.0)), 1.0)
        meta = dict(d.get("meta") or {})
        return cls(
            task_id=tid,
            category=str(d.get("category") or "unlocated"),
            status=status,
            level=level,
            kappa_per_token=kappa,
            help_text=help_text,
            error=str(d.get("error") or ""),
            deployable=d.get("deployable"),
            trigger_pattern=str(meta.get("trigger_pattern") or d.get("trigger_pattern") or ""),
            failure_signature=str(d.get("failure_signature") or meta.get("failure_signature") or ""),
            meta=meta,
        )


@dataclass
class ClusterRecord:
    id: str
    category: str
    evidence: list[RepairEvidence] = field(default_factory=list)
    merge_events: list[dict] = field(default_factory=list)
    small: bool = False

    @property
    def n_states(self) -> int:
        return len(self.evidence)

    @property
    def repaired(self) -> list[RepairEvidence]:
        return [e for e in self.evidence if e.repaired]

    @property
    def rep(self) -> float:
        return len(self.repaired) / self.n_states if self.n_states else 0.0

    @property
    def kappa_values(self) -> list[float]:
        return [e.kappa_per_token for e in self.repaired if e.kappa_per_token is not None]

    @property
    def kappa_bar(self) -> float | None:
        return mean(self.kappa_values) if self.kappa_values else None

    @property
    def levels(self) -> list[int]:
        return [int(e.level) for e in self.repaired if e.level is not None]

    @property
    def helps(self) -> list[str]:
        return [e.help_text for e in self.repaired if e.help_text]

    def deployable_d1(self) -> bool:
        return bool(self.levels) and all(level == 2 for level in self.levels)

    def signature(self) -> set[str]:
        out: set[str] = set()
        for text in self.helps:
            out |= _tokens(text)
        return out

    def representative_help(self) -> str:
        texts = self.helps
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]
        toks = [_tokens(t) for t in texts]
        best_i, best_s = 0, -1.0
        for i in range(len(texts)):
            s = mean(jaccard(toks[i], toks[j]) for j in range(len(texts)) if j != i)
            if s > best_s:
                best_i, best_s = i, s
        return texts[best_i]

    def trigger_patterns(self) -> list[str]:
        seen = []
        for e in self.evidence:
            p = e.trigger_pattern.strip()
            if p and p not in seen:
                seen.append(p)
        if seen:
            return seen
        inferred = infer_trigger_patterns([e.failure_signature for e in self.evidence if e.failure_signature])
        if inferred:
            return ["|".join(re.escape(t) for t in inferred)]
        return []

    def to_stats(self, kappa_max: float | None = None) -> ClusterStats:
        st = ClusterStats(cluster=self.id)
        st.n_states = self.n_states
        st.n_repaired = len(self.repaired)
        st.kappa_values = list(self.kappa_values)
        st.levels = list(self.levels)
        st.helps = list(self.helps)
        st.deployable = self.deployable_d1()
        return st


@dataclass
class ClusterCatalog:
    clusters: dict[str, ClusterRecord] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    n_min: int = 3
    similarity_threshold: float = 0.55

    def add(self, rec: ClusterRecord) -> None:
        if rec.id in self.clusters:
            raise ValueError(f"duplicate cluster id: {rec.id}")
        self.clusters[rec.id] = rec

    def to_profile(self, kappa_max: float | None = None) -> HelpProfile:
        profile = HelpProfile()
        for cid, rec in self.clusters.items():
            profile.clusters[cid] = rec.to_stats(kappa_max)
        return profile

    def summary(self) -> list[dict]:
        return [
            {
                "cluster": c.id,
                "category": c.category,
                "n_states": c.n_states,
                "rep": round(c.rep, 4),
                "kappa_bar": None if c.kappa_bar is None else round(c.kappa_bar, 6),
                "levels": {str(k): c.levels.count(k) for k in sorted(set(c.levels))},
                "small": c.small,
                "deployable_d1": c.deployable_d1(),
                "trigger_patterns": c.trigger_patterns(),
                "representative_help": c.representative_help()[:300],
            }
            for c in self.clusters.values()
        ]

    def to_dict(self) -> dict:
        return {
            "n_min": self.n_min,
            "similarity_threshold": self.similarity_threshold,
            "events": self.events,
            "clusters": [
                {
                    "id": c.id,
                    "category": c.category,
                    "small": c.small,
                    "merge_events": c.merge_events,
                    "evidence": [asdict(e) for e in c.evidence],
                }
                for c in self.clusters.values()
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ClusterCatalog":
        cat = cls(n_min=int(d.get("n_min", 3)), similarity_threshold=float(d.get("similarity_threshold", 0.55)))
        cat.events = list(d.get("events", []))
        for c in d.get("clusters", []):
            rec = ClusterRecord(id=c["id"], category=c["category"], small=bool(c.get("small", False)))
            rec.merge_events = list(c.get("merge_events", []))
            rec.evidence = [RepairEvidence(**e) for e in c.get("evidence", [])]
            cat.clusters[rec.id] = rec
        return cat

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ClusterCatalog":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _greedy_groups(items: list[RepairEvidence], threshold: float) -> list[list[RepairEvidence]]:
    groups: list[list[RepairEvidence]] = []
    sigs: list[set[str]] = []
    for e in items:
        sig = _tokens(e.help_text)
        best, best_s = None, -1.0
        for i, gs in enumerate(sigs):
            s = jaccard(sig, gs)
            if s > best_s:
                best, best_s = i, s
        if best is not None and best_s >= threshold:
            groups[best].append(e)
            sigs[best] |= sig
        else:
            groups.append([e])
            sigs.append(set(sig))
    return groups


def infer_trigger_patterns(signatures: list[str], min_share: float = 0.6) -> list[str]:
    """Infer a state signature from observations, not from handwritten rules.

    We keep stable alphanumeric/error tokens that appear in a majority of the
    cluster's failure observations.  Task-specific long numbers / ids / emails
    are filtered out; if no stable token remains, no trigger is produced and
    the externalizer refuses the candidate.
    """
    if not signatures:
        return []
    counts: dict[str, int] = {}
    for sig in signatures:
        toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}|\b(?:401|422|403|404|500)\b", sig))
        for t in toks:
            if re.fullmatch(r"\d{6,}", t):
                continue
            counts[t] = counts.get(t, 0) + 1
    need = max(2, int(len(signatures) * min_share + 0.999))
    stable = [t for t, n in counts.items() if n >= need and len(t) >= 3]
    # Prefer HTTP-style status codes / error tokens over ordinary words, but
    # do not hardcode a particular code.
    stable.sort(key=lambda t: (0 if re.search(r"\d{3}", t) else 1, -counts[t], -len(t), t))
    # prefer error-ish tokens, but do not require a hardcoded vocabulary
    return stable[:3]


def build_catalog(
    records: list[RepairEvidence | dict],
    n_min: int = 3,
    similarity_threshold: float = 0.55,
    merge_threshold: float | None = None,
    split_threshold: float | None = None,
) -> ClusterCatalog:
    """Build clusters by category, then help-text similarity.

    - undersized clusters are merged into the most similar cluster with
      ``n >= n_min`` when similarity passes ``merge_threshold``;
    - oversized incoherent clusters are re-split with a stricter threshold.
    """
    ev = [r if isinstance(r, RepairEvidence) else RepairEvidence.from_repair_json(r) for r in records]
    cat = ClusterCatalog(n_min=n_min, similarity_threshold=similarity_threshold)
    by_cat: dict[str, list[RepairEvidence]] = {}
    for r in ev:
        by_cat.setdefault(r.category or "unlocated", []).append(r)

    for category, items in by_cat.items():
        groups = _greedy_groups(items, similarity_threshold)
        for i, g in enumerate(groups):
            cid = category if i == 0 else f"{category}#{i + 1}"
            cat.add(ClusterRecord(id=cid, category=category, evidence=g))

    merge_t = similarity_threshold if merge_threshold is None else merge_threshold
    for rec in list(cat.clusters.values()):
        if rec.n_states >= n_min:
            continue
        candidates = [c for c in cat.clusters.values() if c is not rec and c.n_states >= n_min]
        if not candidates:
            rec.small = True
            continue
        best = max(candidates, key=lambda c: jaccard(rec.signature(), c.signature()))
        sim = jaccard(rec.signature(), best.signature())
        if sim >= merge_t:
            best.evidence.extend(rec.evidence)
            best.merge_events.append({"from": rec.id, "similarity": round(sim, 4), "n_states": rec.n_states})
            cat.events.append({"type": "merge", "from": rec.id, "into": best.id, "similarity": round(sim, 4)})
            del cat.clusters[rec.id]
        else:
            rec.small = True

    split_t = (similarity_threshold * 0.75) if split_threshold is None else split_threshold
    for rec in list(cat.clusters.values()):
        if rec.n_states < 2 * n_min or not rec.helps:
            continue
        sigs = [_tokens(e.help_text) for e in rec.evidence]
        if not sigs:
            continue
        intra = mean(jaccard(sigs[i], sigs[j]) for i in range(len(sigs)) for j in range(i + 1, len(sigs))) if len(sigs) > 1 else 1.0
        if intra >= split_t:
            continue
        groups = _greedy_groups(rec.evidence, split_t)
        if len(groups) <= 1:
            continue
        cat.events.append({"type": "split", "cluster": rec.id, "n_groups": len(groups), "intra": round(intra, 4)})
        del cat.clusters[rec.id]
        for i, g in enumerate(groups):
            cid = f"{rec.category}" if i == 0 else f"{rec.category}#split{i + 1}"
            cat.add(ClusterRecord(id=cid, category=rec.category, evidence=g, merge_events=list(rec.merge_events)))
    return cat
