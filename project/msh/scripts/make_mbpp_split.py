"""Fixed MBPP+ split for M1: train 278 / eval 100, seed=20261228."""
import json, random
from msh.hijack.code_env import load_mbpp

tasks = load_mbpp(1000, seed=1)
ids = [t.task_id for t in tasks]
rng = random.Random(20261228)
rng.shuffle(ids)
split = {"seed": 20261228, "train": ids[:278], "eval": ids[278:378]}
assert len(split["train"]) == 278 and len(split["eval"]) == 100, len(ids)
json.dump(split, open("runs/hijack_rl/mbpp_split.json", "w"), indent=1)
print(len(ids), len(split["train"]), len(split["eval"]))
