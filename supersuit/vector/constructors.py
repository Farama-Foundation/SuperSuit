from .concat_vec_env import ConcatVecEnv
from .multiproc_vec import ProcConcatVec


class call_wrap:
    def __init__(self, fn, data):
        self.fn = fn
        self.data = data

    def __call__(self, *args):
        return self.fn(self.data)


def MakeCPUAsyncConstructor(max_num_cpus):
    if max_num_cpus == 0 or max_num_cpus == 1:
        return ConcatVecEnv
    else:

        def constructor(env_fn_list, obs_space, act_space):
            example_env = env_fn_list[0]()
            envs_per_env = getattr(example_env, "num_envs", 1)

            num_fns = len(env_fn_list)
            envs_per_cpu = (num_fns + max_num_cpus - 1) // max_num_cpus

            env_cpu_div = []
            num_envs_alloced = 0
            while num_envs_alloced < num_fns:
                start_idx = num_envs_alloced
                end_idx = min(num_fns, start_idx + envs_per_cpu)
                env_cpu_div.append(env_fn_list[start_idx:end_idx])
                num_envs_alloced = end_idx

            cat_env_fns = [call_wrap(ConcatVecEnv, env_fns) for env_fns in env_cpu_div]
            # ConcatVecEnv seeds its envs seed, seed + 1, ..., so each worker starts after the envs of the workers
            # before it. This gives every env the same seed as with num_cpus=0.
            seed_offsets = []
            num_fns_before = 0
            for env_fns in env_cpu_div:
                seed_offsets.append(num_fns_before)
                num_fns_before += len(env_fns)
            return ProcConcatVec(
                cat_env_fns,
                obs_space,
                act_space,
                num_fns * envs_per_env,
                example_env.metadata,
                seed_offsets=seed_offsets,
            )

        return constructor
