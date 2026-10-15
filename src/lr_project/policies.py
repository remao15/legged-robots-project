import torch
from typing import Callable, Literal

from mjlab.envs import ManagerBasedRlEnv

Policy = Callable[[torch.Tensor], torch.Tensor] | Literal["zero", "random"]


def make_policy(
    env: ManagerBasedRlEnv, policy: Policy
) -> Callable[[torch.Tensor], torch.Tensor]:
    if type(policy) != str:
        return policy
    if policy == "zero":
        return make_zero_policy(env)
    elif policy == "random":
        return make_random_policy(env)
    else:
        raise ValueError(f"Unknown policy type: {policy!r}")


def make_zero_policy(env: ManagerBasedRlEnv):
    return lambda obs: torch.zeros(env.action_space.shape, device=env.unwrapped.device)


def make_random_policy(env: ManagerBasedRlEnv):
    return (
        lambda obs: 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device)
        - 1
    )
