"""MPE2 on Python 3.10 still provides the older Simple Spread environment."""

from mpe2.all_modules import mpe_environments


simple_spread = (
    mpe_environments["mpe/simple_spread_v4"]
    if "mpe/simple_spread_v4" in mpe_environments
    else mpe_environments["mpe/simple_spread_v3"]
)
