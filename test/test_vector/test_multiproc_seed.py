import gymnasium
import numpy as np
import pytest
from pettingzoo import ParallelEnv

from supersuit import concat_vec_envs_v1, pettingzoo_env_to_vec_env_v1


class SeedParallelEnv(ParallelEnv):
    """Every agent observes the seed of the last reset."""

    metadata = {"name": "seed_parallel_env", "render_modes": []}

    def __init__(self):
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = list(self.possible_agents)
        self.last_seed = -1
        self.render_mode = None

    def observation_space(self, agent):
        return gymnasium.spaces.Box(-1, 1_000_000, (1,), np.float32)

    def action_space(self, agent):
        return gymnasium.spaces.Discrete(2)

    def _observe(self):
        return {agent: np.array([self.last_seed], np.float32) for agent in self.agents}

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        self.last_seed = -1 if seed is None else seed
        return self._observe(), {agent: {} for agent in self.agents}

    def step(self, actions):
        zeros = {agent: 0.0 for agent in self.agents}
        false = {agent: False for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        return self._observe(), zeros, false, false, infos


def _seeds_of_each_env_copy(venv, seed):
    obs, _ = venv.reset(seed=seed)
    # two agents per env copy, both observe the seed of their copy
    return obs[::2, 0].astype(int).tolist()


@pytest.mark.parametrize("num_cpus", [2, 3])
def test_multiproc_seeds_match_single_process(num_cpus):
    single = concat_vec_envs_v1(
        pettingzoo_env_to_vec_env_v1(SeedParallelEnv()), 4, num_cpus=0
    )
    multi = concat_vec_envs_v1(
        pettingzoo_env_to_vec_env_v1(SeedParallelEnv()), 4, num_cpus=num_cpus
    )
    try:
        assert _seeds_of_each_env_copy(single, 100) == [100, 101, 102, 103]
        assert _seeds_of_each_env_copy(multi, 100) == [100, 101, 102, 103]
    finally:
        single.close()
        multi.close()
