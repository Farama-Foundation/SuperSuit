import numpy as np
import pytest
from gymnasium.spaces import Box, Discrete
from pettingzoo.utils.env import ParallelEnv

from supersuit import concat_vec_envs_v1, pettingzoo_env_to_vec_env_v1


pytest.importorskip("stable_baselines3")

EPISODE_LENGTH = 3


class _EndingParallelEnv(ParallelEnv):
    """Two agents; every episode ends after EPISODE_LENGTH steps by truncation or termination."""

    metadata = {"name": "ending_parallel_env", "is_parallelizable": True}
    render_mode = None

    def __init__(self, terminate):
        self.possible_agents = ["agent_0", "agent_1"]
        self.terminate = terminate

    def observation_space(self, agent):
        return Box(0.0, 1.0, (1,), np.float32)

    def action_space(self, agent):
        return Discrete(2)

    def _obs(self):
        return {a: np.array([self.t / EPISODE_LENGTH], np.float32) for a in self.agents}

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.t = 0
        return self._obs(), {a: {} for a in self.agents}

    def step(self, actions):
        self.t += 1
        end = self.t >= EPISODE_LENGTH
        obs = self._obs()
        rewards = {a: 1.0 for a in self.agents}
        terminations = {a: end and self.terminate for a in self.agents}
        truncations = {a: end and not self.terminate for a in self.agents}
        infos = {a: {} for a in self.agents}
        if end:
            self.agents = []
        return obs, rewards, terminations, truncations, infos


@pytest.mark.parametrize("terminate", [False, True])
def test_sb3_wrapper_reports_time_limit_truncation(terminate):
    env = pettingzoo_env_to_vec_env_v1(_EndingParallelEnv(terminate))
    venv = concat_vec_envs_v1(env, 2, num_cpus=0, base_class="stable_baselines3")
    venv.reset()
    for _ in range(EPISODE_LENGTH):
        _, _, dones, infos = venv.step(np.zeros(venv.num_envs, dtype=np.int64))
    assert dones.all()
    for info in infos:
        # stable-baselines3 bootstraps from "terminal_observation" only when
        # "TimeLimit.truncated" is set, as its own vector envs do
        assert "terminal_observation" in info
        assert info["TimeLimit.truncated"] is (not terminate)
