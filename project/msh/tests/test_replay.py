"""T3: prefix replay must be deterministic.

Re-executing a recorded trajectory from the reset initial state has to
reproduce every step's output and the final evaluation. Uses trajectories in
runs/ produced by earlier rollouts; skipped if none exist.
"""

import glob

import pytest

from msh.agent import ReactCodeAgent
from msh.config import DATA_ROOT
from msh.trace import Trajectory

pytestmark = pytest.mark.skipif(not (DATA_ROOT / "data" / "tasks").exists(), reason="AppWorld data missing")

TRAJS = sorted(glob.glob("runs/*/*.json"))[:5]


@pytest.mark.skipif(not TRAJS, reason="no recorded trajectories yet")
@pytest.mark.parametrize("path", TRAJS)
def test_full_replay_reproduces_outputs_and_result(path):
    tr = Trajectory.load(path)
    agent = ReactCodeAgent()
    re = agent.run_episode(tr.task_id, policy=None, prefix=tr.steps, seed=tr.seed)
    assert re.meta["replay_mismatch"] == []
    assert [s.output for s in re.steps] == [s.output for s in tr.steps]
    assert re.success == tr.success


@pytest.mark.skipif(not TRAJS, reason="no recorded trajectories yet")
def test_partial_replay_twice_is_identical():
    tr = Trajectory.load(TRAJS[0])
    k = max(1, len(tr.steps) // 2)
    agent = ReactCodeAgent()
    a = agent.run_episode(tr.task_id, policy=None, prefix=tr.steps[:k], seed=tr.seed)
    b = agent.run_episode(tr.task_id, policy=None, prefix=tr.steps[:k], seed=tr.seed)
    assert [s.output for s in a.steps] == [s.output for s in b.steps]
