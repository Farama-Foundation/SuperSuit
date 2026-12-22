import pytest
from pettingzoo.classic import rps_v2

from supersuit import sticky_actions_v0


def _modifier_draws(env):
    # sticky_actions_v0 gives each agent a modifier with its own random generator
    return [round(float(mod.np_random.uniform()), 12) for mod in env.modifiers.values()]


@pytest.mark.parametrize("make_env", [rps_v2.env, rps_v2.parallel_env])
def test_each_agent_modifier_gets_a_different_seed(make_env):
    env = sticky_actions_v0(make_env(), 0.25)
    env.reset(seed=42)
    first = _modifier_draws(env)
    assert len(first) == 2
    assert first[0] != first[1], "the modifiers of both agents drew the same number"

    env.reset(seed=42)
    assert _modifier_draws(env) == first, "a reset with the same seed is not repeatable"
    env.close()
