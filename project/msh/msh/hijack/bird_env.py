"""轨道 A Step-0：BIRD-SQL + 反应式拦截器（weak / strong）。

设计（v3.1 手册 §3.2.1）：
  * 题面给出完整 schema 与 evidence（BIRD 标准输入）；
  * 每轮恰好一个工具调用：run_sql(query) / submit_answer(query)；
  * H0：原生 SQLite 报错，报错消耗调用；
  * H_pre：system prompt 加通用 SQL 规范（不知道具体错误），报错消耗调用；
  * H_post_weak：拦截 SQL 错误，回显原生报错，最多 3 次免费重试；
  * H_post_strong：三层拦截（EXPLAIN 语法/列名 + 空集/全 NULL + 约束规则），
    返回定向诊断，最多 3 次免费重试；第三层可开关。
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path("/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH")
BIRD_DIR = ROOT / "dataset/bird_mini_dev/minidev/MINIDEV"

TOOL_RE = re.compile(r"(run_sql|submit_answer)\s*\((.*)\)\s*$", re.S)


@dataclass
class BirdTask:
    task_id: str
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    db_path: Path
    schema: str
    gold_rows: list = field(default_factory=list)


@dataclass
class Turn:
    turn: int
    tool: str
    arg: str
    intercepted: bool
    layer: str
    observation: str


@dataclass
class Episode:
    task_id: str
    success: bool
    turns: list
    n_intercepts: int
    first_attempt_intercepted: bool
    submitted_sql: str


def _exec(con, sql, max_calls: int = 20):
    """Execute with a VM-step budget so pathological joins cannot hang."""
    state = {"n": 0}

    def _progress():
        state["n"] += 1
        return 1 if state["n"] > max_calls else 0

    con.set_progress_handler(_progress, 100000)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.set_progress_handler(None, 0)


def _norm_rows(rows):
    out = []
    for r in rows:
        row = []
        for v in r:
            if isinstance(v, float):
                row.append(round(v, 3))
            else:
                row.append(v)
        out.append(tuple(row))
    return Counter(out)


def _schema_map() -> dict:
    tabs = json.load(open(BIRD_DIR / "dev_tables.json"))
    out = {}
    for t in tabs:
        lines = []
        cols = t["column_names_original"]
        types = t["column_types"]
        pks = set()
        for pk in t["primary_keys"]:
            if isinstance(pk, list):
                pks.update(pk)
            else:
                pks.add(pk)
        fks = {}
        for a, b in t["foreign_keys"]:
            fks.setdefault(a, b)
        by_table = {}
        for idx, (ti, name) in enumerate(cols):
            if ti < 0:
                continue
            by_table.setdefault(ti, []).append((idx, name, types[idx]))
        for ti, tname in enumerate(t["table_names_original"]):
            parts = []
            for idx, name, typ in by_table.get(ti, []):
                tag = ""
                if idx in pks:
                    tag += " PRIMARY KEY"
                show = name if re.fullmatch(r"\w+", name) else f'"{name}"'
                parts.append(f"{show} {typ}{tag}")
            lines.append(f"CREATE TABLE {tname} ({', '.join(parts)});")
        out[t["db_id"]] = "\n".join(lines)
    return out


_SCHEMAS = _schema_map()


def _db_path(db_id: str) -> Path:
    return BIRD_DIR / "dev_databases" / db_id / f"{db_id}.sqlite"


def load_bird_tasks(n: int = 80, seed: int = 1) -> list[BirdTask]:
    qs = json.load(open(BIRD_DIR / "mini_dev_sqlite.json"))
    by_db = {}
    for q in qs:
        by_db.setdefault(q["db_id"], []).append(q)
    rng = __import__("random").Random(seed)
    for v in by_db.values():
        rng.shuffle(v)
    picked = []
    keys = sorted(by_db)
    i = 0
    while len(picked) < n and any(by_db[k] for k in keys):
        k = keys[i % len(keys)]
        if by_db[k]:
            picked.append(by_db[k].pop())
        i += 1
    tasks = []
    for q in picked:
        db_id = q["db_id"]
        con = sqlite3.connect(_db_path(db_id))
        gold = [tuple(r) for r in _exec(con, q["SQL"], max_calls=200)]
        con.close()
        tasks.append(BirdTask(
            task_id=f"b{q['question_id']:03d}",
            db_id=db_id,
            question=q["question"],
            evidence=q.get("evidence") or "",
            gold_sql=q["SQL"],
            db_path=_db_path(db_id),
            schema=_SCHEMAS[db_id],
            gold_rows=gold,
        ))
    return tasks


def parse_tool(text: str):
    m = re.search(r"```(?:python|sql)?\n(.*?)```", text or "", re.S)
    body = (m.group(1) if m else (text or "")).strip()
    mm = TOOL_RE.search(body)
    if not mm:
        return None, ""
    fn, arg = mm.group(1), mm.group(2).strip()
    for q in ('"""', "'''"):
        if len(arg) >= 6 and arg.startswith(q) and arg.endswith(q):
            arg = arg[3:-3]
            break
    else:
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in ("'", '"'):
            try:
                arg = ast.literal_eval(arg)
            except Exception:
                arg = arg[1:-1]
    return fn, arg


H_PRE_RULES = """
General SQL checklist (apply to every query):
- Use SQLite syntax. Dates are TEXT: use strftime('%Y', col) / substr(col,1,4), not YEAR()/EXTRACT().
- Verify every table and column name against the schema above; quote names containing spaces with double quotes.
- For questions asking highest/lowest/most/least/top/largest/smallest, use ORDER BY with the right direction and LIMIT.
- For average/mean questions use AVG; for distinct/unique use DISTINCT; for how many/number of use COUNT.
- Check filter literal formats (dates, case, units) and NULL handling before submitting.
"""


def _extract_constraints(question: str, evidence: str):
    text = (question + " " + evidence).lower()
    need = []
    if re.search(r"\b(highest|lowest|most|least|top|largest|smallest|maximum|minimum|max|min)\b", text):
        need.append(("ordering", "ORDER BY ... LIMIT"))
    if re.search(r"\b(average|mean)\b", text):
        need.append(("aggregation", "AVG"))
    if re.search(r"\b(distinct|unique)\b", text):
        need.append(("uniqueness", "DISTINCT"))
    return need


def _check_constraints(sql: str, question: str, evidence: str):
    up = sql.upper()
    missing = []
    for kind, marker in _extract_constraints(question, evidence):
        if kind == "ordering":
            has_agg = any(f in up.replace(" ", "") for f in ("MAX(", "MIN("))
            if not has_agg and ("ORDER BY" not in up or "LIMIT" not in up):
                missing.append("an ordering/limit constraint for a highest/lowest/top question")
        elif kind == "aggregation" and "AVG(" not in up.replace(" ", ""):
            missing.append("an aggregation for an average/mean question")
        elif kind == "uniqueness" and "DISTINCT" not in up:
            missing.append("a DISTINCT for a distinct/unique question")
    return missing


def _columns_of(schema: str):
    out = {}
    for line in schema.splitlines():
        m = re.match(r"CREATE TABLE (\w+) \((.*)\);", line)
        if m:
            cols = []
            for part in m.group(2).split(","):
                part = part.strip()
                if part.startswith('"'):
                    cols.append(part[1:part.index('"', 1)])
                else:
                    cols.append(part.split()[0])
            out[m.group(1)] = cols
    return out


def _syntax_detail(msg: str, task: BirdTask, sql: str = "") -> str:
    cols = _columns_of(task.schema)
    if "syntax error" in msg.lower() and sql:
        for t, cs in cols.items():
            for c in cs:
                if not re.fullmatch(r"\w+", c):
                    bare = re.search(r"(?<![\"`\[])" + re.escape(c) + r"(?![\"`\]])", sql)
                    quoted = f'"{c}"' in sql or f"`{c}`" in sql or f"[{c}]" in sql
                    if bare and not quoted:
                        return (f"Syntax check failed: {msg}. The identifier `{c}` contains spaces or "
                                f"special characters; wrap it in double quotes (\"{c}\"). "
                                f"Table {t} columns: {', '.join(cs)}")
    low = msg.lower()
    if "no such column" in low:
        m = re.search(r"no such column:\s*([\w\.\"`]+)", msg)
        col = (m.group(1) if m else "").strip('"`')
        base = col.split(".")[-1]
        cands = {t: c for t, c in cols.items() if base in c}
        if cands:
            detail = "; ".join(f"{t}({', '.join(c)})" for t, c in cands.items())
            return f"Syntax check failed: {msg}. Available columns: {detail}"
        return f"Syntax check failed: {msg}."
    if "no such table" in low:
        return f"Syntax check failed: {msg}. Tables: {', '.join(cols)}"
    return f"Syntax check failed: {msg}"


def _diagnose(sql: str, task: BirdTask, layer3: bool):
    """Return (intercepted, layer, message) for the strong harness."""
    cols = _columns_of(task.schema)
    try:
        con = sqlite3.connect(task.db_path)
        con.execute("EXPLAIN " + sql)
        rows = con.execute(sql).fetchall()
        con.close()
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if "no such column" in low:
            m = re.search(r"no such column:\s*([\w\.\"`]+)", msg)
            col = (m.group(1) if m else "").strip('"`')
            base = col.split(".")[-1]
            cands = {t: c for t, c in cols.items() if base in c}
            if cands:
                detail = "; ".join(f"{t}({', '.join(c)})" for t, c in cands.items())
                return True, "syntax", f"Syntax check failed: {msg}. Available columns: {detail}"
            return True, "syntax", f"Syntax check failed: {msg}."
        if "no such table" in low:
            return True, "syntax", f"Syntax check failed: {msg}. Tables: {', '.join(cols)}"
        return True, "syntax", f"Syntax check failed: {msg}"
    # layer 2: empty / all-NULL
    if not rows or all(all(v is None for v in r) for r in rows):
        return True, "execution", ("Execution check: the query returned no rows / all NULL. "
                                   "Check filter literal formats (date format, case, units), join keys, and NULL handling.")
    # layer 3: explicit constraints
    if layer3:
        missing = _check_constraints(sql, task.question, task.evidence)
        if missing:
            return True, "constraint", ("Constraint check: the question asks for "
                                        + "; ".join(missing) + ". Revise the query to satisfy it.")
    return False, "", ""


def run_bird_episode(task: BirdTask, policy, arm: str, max_calls: int = 6,
                     max_intercepts: int = 3, layer2: bool = True, layer3: bool = True,
                     verbose: bool = False) -> Episode:
    system = ("You are a SQLite expert solving a text-to-SQL task. "
              "Tools: run_sql(query) executes SQL and returns rows; "
              "submit_answer(query) submits your final SQL and ends the task. "
              "Every turn must be exactly one ```python block containing exactly one tool call.")
    if arm == "H_pre":
        system += "\n" + H_PRE_RULES
    user = f"Database schema:\n{task.schema}\n\nQuestion: {task.question}"
    if task.evidence:
        user += f"\nEvidence: {task.evidence}"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    turns, used, n_int = [], 0, 0
    first_int = False
    submitted = ""
    seen_layers = set()
    while used < max_calls and len(turns) < max_calls + max_intercepts + 2:
        text = policy(msgs)
        fn, arg = parse_tool(text)
        if fn is None:
            obs = "No tool call parsed. Use run_sql(query) or submit_answer(query)."
            turns.append(Turn(used, "none", "", False, "", obs))
            used += 1
            msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + obs}]
            continue
        if fn == "submit_answer":
            submitted = arg
            turns.append(Turn(used, fn, arg, False, "", "submitted"))
            break

        intercepted, layer, obs = False, "", ""
        is_first_sql = not any(t.tool == "run_sql" for t in turns)
        try:
            con = sqlite3.connect(task.db_path)
            rows = _exec(con, arg)
            con.close()
            obs = "OK " + repr(rows[:20])
            if arm == "H_post_strong":
                if not rows:
                    obs = "OK [] (empty result; verify filter literals and join keys if this is unexpected)"
                elif layer2 and all(all(v is None for v in r) for r in rows) and "execution" not in seen_layers:
                    intercepted, layer = True, "execution"
                    obs = ("Execution check: the query returned all NULL. "
                           "Check join keys, filter literals (date format, case, units), and NULL handling.")
                elif layer3 and "constraint" not in seen_layers:
                    missing = _check_constraints(arg, task.question, task.evidence)
                    if missing:
                        intercepted, layer = True, "constraint"
                        obs = ("Constraint check: the question asks for "
                               + "; ".join(missing) + ". Revise the query to satisfy it.")
        except Exception as e:
            msg = str(e)
            if arm == "H_post_weak":
                intercepted, layer = True, "native"
                obs = "ERROR: " + msg
            elif arm == "H_post_strong":
                intercepted, layer = True, "syntax"
                obs = _syntax_detail(msg, task, arg)
            else:
                obs = "ERROR: " + msg

        if intercepted and is_first_sql:
            first_int = True
        if intercepted and layer in ("execution", "constraint"):
            seen_layers.add(layer)
        if intercepted and n_int < max_intercepts:
            n_int += 1
            # free retry: does not consume call budget
        else:
            used += 1
        turns.append(Turn(used, fn, arg, intercepted, layer, obs))
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + obs}]
        if verbose:
            print(f"  [{arm}] turn={len(turns)} used={used} int={int(intercepted)} layer={layer} "
                  f"sql={arg[:100]!r} obs={obs[:120]!r}", flush=True)

    ok = False
    if submitted:
        try:
            con = sqlite3.connect(task.db_path)
            pred = [tuple(r) for r in _exec(con, submitted)]
            con.close()
            ok = _norm_rows(pred) == _norm_rows(task.gold_rows)
        except Exception:
            ok = False
    return Episode(task.task_id, ok, turns, n_int, first_int, submitted)
