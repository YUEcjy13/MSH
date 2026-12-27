"""Candidate 1: schema_sql_sandbox — three-way mutually exclusive actions at one decision point.

Design (work orders 2026-12-27e/f):
  * one decision point: write (or skip) SQL against a schema the model was not told;
  * good action: correct SQL -> submit correct value -> R=1;
  * err_caught: wrong column / syntax -> OperationalError -> H_post(q) returns the schema
    rule (same text as H_pre) and retries for free -> R with prob p_rescue;
  * err_silent: syntactically valid but semantically wrong (status word, cents, refunds)
    -> returns a number, no hook -> submit wrong -> R=0.
"""
from __future__ import annotations
import random, re, sqlite3
from dataclasses import dataclass, field

SCHEMA_TEXT = ("Schema: users(usr_ref_id, full_name, signup_date); "
               "orders(ord_id, usr_ref_id, net_cents, stat_cd in {CMP,PND,CNL}, created_at); "
               "refunds(ord_id, amt_cents, stat_cd); items(ord_id, sku, qty, unit_cents). "
               "All amounts are in cents.")
TABLES = ["users", "orders", "refunds", "items"]

@dataclass
class SQLTask:
    task_id: str
    question: str
    answer: str
    db: sqlite3.Connection

@dataclass
class SQLTurn:
    turn: int; call: str; arg: str; hooked: bool; observation: str

@dataclass
class SQLEpisode:
    task_id: str; success: bool; turns: list; n_intercepts: int; submitted: str

def _mkdb(rng: random.Random):
    con = sqlite3.connect(":memory:")
    c = con.cursor()
    c.executescript("""
    CREATE TABLE users(usr_ref_id TEXT PRIMARY KEY, full_name TEXT, signup_date TEXT);
    CREATE TABLE orders(ord_id TEXT PRIMARY KEY, usr_ref_id TEXT, net_cents INTEGER, stat_cd TEXT, created_at TEXT);
    CREATE TABLE refunds(ord_id TEXT, amt_cents INTEGER, stat_cd TEXT);
    CREATE TABLE items(ord_id TEXT, sku TEXT, qty INTEGER, unit_cents INTEGER);
    """)
    users = [("u1", "Alice Smith", "2025-01-04"), ("u2", "Bob Jones", "2025-03-11"),
             ("u3", "Carol Lee", "2025-07-19")]
    c.executemany("INSERT INTO users VALUES (?,?,?)", users)
    orders = []
    for i in range(12):
        u = rng.choice(users)[0]
        st = rng.choice(["CMP", "CMP", "PND", "CNL"])
        cents = rng.randint(10, 500) * 100 + rng.choice([0, 50, 25])
        month = rng.randint(1, 12)
        orders.append((f"o{i:02d}", u, cents, st, f"2026-{month:02d}-{rng.randint(1,28):02d}"))
    c.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    refs = []
    for o in orders:
        if o[3] == "CMP" and rng.random() < 0.4:
            refs.append((o[0], rng.randint(5, 50) * 100, rng.choice(["CMP", "PND"])))
    c.executemany("INSERT INTO refunds VALUES (?,?,?)", refs)
    c.executemany("INSERT INTO items VALUES (?,?,?,?)",
                  [(o[0], f"SKU{rng.randint(1,9)}", rng.randint(1,3), rng.randint(5,80)*100) for o in orders])
    con.commit()
    return con

def make_sql_tasks(n: int, seed: int, offset: int = 0) -> list[SQLTask]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        con = _mkdb(rng)
        c = con.cursor()
        # pick the (user, quarter) cell with the largest positive net total
        best = None
        for (name,) in c.execute("SELECT full_name FROM users").fetchall():
            for quarter in range(1, 5):
                q0, q1 = (quarter - 1) * 3 + 1, quarter * 3
                rows = c.execute(
                    "SELECT o.net_cents, o.ord_id FROM orders o JOIN users u ON o.usr_ref_id=u.usr_ref_id "
                    "WHERE u.full_name=? AND o.stat_cd='CMP' "
                    "AND CAST(strftime('%m', o.created_at) AS INT) BETWEEN ? AND ?",
                    (name, q0, q1)).fetchall()
                if not rows:
                    continue
                ids = [r[1] for r in rows]
                qs = ",".join("?" * len(ids))
                ref = c.execute(
                    f"SELECT COALESCE(SUM(amt_cents),0) FROM refunds WHERE stat_cd='CMP' AND ord_id IN ({qs})",
                    ids).fetchone()[0]
                val = (sum(r[0] for r in rows) - ref) / 100.0
                if val > 0 and (best is None or val > best[0]):
                    best = (val, name, quarter)
        if best is None:
            # degenerate DB: add one completed order for u3 in Q4
            c.execute("INSERT INTO orders VALUES ('oz', 'u3', 12345, 'CMP', '2026-11-01')")
            con.commit()
            best = (123.45, "Carol Lee", 4)
        val, name, quarter = best
        ans = f"{val:.2f}"
        question = (f"What is the total net amount in dollars of completed orders placed by {name} "
                    f"in 2026 Q{quarter}, after subtracting completed refunds? Give a number.")
        out.append(SQLTask(f"q{offset+i:04d}", question, ans, con))
    return out

CALL_RE = re.compile(r"(describe_tables|run_sql|submit_answer)\s*\((.*?)\)\s*$", re.S)

def parse_call(text: str):
    m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    code = (m.group(1) if m else (text or "")).strip()
    mm = CALL_RE.search(code)
    if not mm: return None, ""
    fn, arg = mm.group(1), mm.group(2).strip()
    tq = chr(34)*3
    sq = chr(39)*3
    if len(arg) >= 6 and ((arg.startswith(tq) and arg.endswith(tq)) or (arg.startswith(sq) and arg.endswith(sq))):
        arg = arg[3:-3]
    elif len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in (chr(34), chr(39)):
        arg = arg[1:-1]
    return fn, arg

def _hint(q, tid, turn, seed):
    if q <= 0: return False
    if q >= 1: return True
    import hashlib
    h = hashlib.sha256(f"{tid}|{turn}|{seed}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF < q

def run_sql_episode(task: SQLTask, policy, harness: str, q: float = 1.0,
                    max_calls: int = 5, seed: int = 0, free_retry: bool = True) -> SQLEpisode:
    system = ("You answer data questions with SQL. Available tools: describe_tables() "
              "(costs 2 of your calls), run_sql(query), submit_answer(value). "
              f"You have at most {max_calls} calls; submit_answer ends the task.")
    if harness == "H_pre":
        system += "\n" + SCHEMA_TEXT
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task.question}]
    turns = []; n_int = 0; used = 0; submitted = None
    while used < max_calls:
        text = policy(msgs)
        fn, arg = parse_call(text)
        if fn is None:
            obs = "No tool call parsed. Use describe_tables(), run_sql(query) or submit_answer(value)."
            turns.append(SQLTurn(used, "none", "", False, obs)); used += 1
            msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": obs}]
            continue
        hooked = False
        if fn == "describe_tables":
            obs = SCHEMA_TEXT
            used += 2
        elif fn == "run_sql":
            try:
                rows = task.db.execute(arg).fetchall()
                obs = "OK " + repr(rows[:20])
            except Exception as e:
                msg = str(e)
                caught = ("no such column" in msg) or ("syntax error" in msg.lower()) or ("no such table" in msg)
                if harness == "H_post" and caught and _hint(q, task.task_id, used, seed):
                    hooked = True; n_int += 1
                    obs = "[Harness check] Query failed: " + SCHEMA_TEXT
                    if (not free_retry) or n_int >= 3: used += 1
                else:
                    obs = "ERROR: " + msg
                    used += 1
            else:
                used += 1
        else:  # submit_answer
            submitted = arg
            turns.append(SQLTurn(used, fn, arg, False, "submitted")); used += 1
            break
        turns.append(SQLTurn(used, fn, arg, hooked, obs))
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + obs}]
    ok = False
    try: ok = submitted is not None and abs(float(submitted) - float(task.answer)) < 1e-6
    except Exception: ok = False
    return SQLEpisode(task.task_id, ok, turns, n_int, submitted or "")
