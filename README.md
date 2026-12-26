[![Python](https://img.shields.io/pypi/pyversions/supersuit.svg)](https://badge.fury.io/py/supersuit)
[![PyPI version](https://badge.fury.io/py/supersuit.svg)](https://badge.fury.io/py/supersuit)
[![Tests](https://github.com/Farama-Foundation/SuperSuit/actions/workflows/tests.yml/badge.svg)](https://github.com/Farama-Foundation/SuperSuit/actions/workflows/tests.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
    <img src="https://raw.githubusercontent.com/Farama-Foundation/SuperSuit/main/supersuit-text.png" width="500px"/>
</p>

**SuperSuit is in maintenance mode.** The project is kept working with PettingZoo during the transition. New preprocessing work belongs in PettingZoo and Gymnasium.

## Migrating an existing project

- **PettingZoo** — See the [wrapper and training migration guide](https://github.com/Farama-Foundation/PettingZoo/blob/main/docs/api/wrappers/supersuit_wrappers.md) for AEC and Parallel class names, frame history settings, fixed agent slots and Stable-Baselines3 training. Import preprocessing classes from `pettingzoo.wrappers`. Parallel vector runners live in `pettingzoo.utils.vector` and the optional SB3 adapter lives in `pettingzoo.utils.sb3`.
- **Single-agent Gymnasium** — Start with [Gymnasium wrappers](https://gymnasium.farama.org/api/wrappers/) and [vector environments](https://gymnasium.farama.org/api/vector/). Check observation shapes, padding, action bounds and reset behavior before reusing a trained policy.
- **Reproducing an experiment** — Keep your working environment pinned until you have compared seeded trajectories and the spaces expected by your model. The guide follows PettingZoo's development branch. Check its [released versions](https://github.com/Farama-Foundation/PettingZoo/releases) for the APIs you need. PettingZoo 1.28.0 lacks the public wrapper module and native vector runners.

**Check episode endings when migrating `black_death_v3`.** The SuperSuit 3.11.0 tag can miss an ending when only termination or truncation is true. [The fix on main](https://github.com/Farama-Foundation/SuperSuit/pull/265), exposed as `black_death_v4`, detects either cause but reports a shared flag for both. PettingZoo's `BlackDeathParallelV4` keeps the causes separate. Check time-limit bootstrapping before resuming training.

[Retirement is tracked in PettingZoo #1482](https://github.com/Farama-Foundation/PettingZoo/issues/1482). Archiving this repository is a separate step after the replacements ship.

## Installing SuperSuit for existing projects
To install SuperSuit from PyPI, run

```
python3 -m venv env
source env/bin/activate
pip install --upgrade pip
pip install supersuit
```

Alternatively, to install SuperSuit from source, clone this repo, `cd` to it, and then:

```
python3 -m venv env
source env/bin/activate
pip install --upgrade pip
pip install -e .
```

## Citation

If you use this in your research, please cite:

```
@article{SuperSuit,
  Title = {SuperSuit: Simple Microwrappers for Reinforcement Learning Environments},
  Author = {Terry, J. K and Black, Benjamin and Hari, Ananth},
  journal={arXiv preprint arXiv:2008.08932},
  year={2020}
}
```
