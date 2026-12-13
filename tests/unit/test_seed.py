import random

import numpy as np
import torch

from cardvision.utils.seed import make_generator, set_seed


def _draw():
    return (
        random.random(),
        np.random.rand(5).tolist(),
        torch.rand(5).tolist(),
    )


def test_same_seed_gives_same_numbers():
    set_seed(42)
    first = _draw()
    set_seed(42)
    second = _draw()
    assert first == second


def test_different_seed_gives_different_numbers():
    set_seed(42)
    first = _draw()
    set_seed(43)
    assert _draw() != first


def test_deterministic_mode_flags():
    set_seed(0, deterministic=True)
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
    assert torch.are_deterministic_algorithms_enabled()
    set_seed(0, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_generator_is_reproducible():
    a = torch.randperm(10, generator=make_generator(7))
    b = torch.randperm(10, generator=make_generator(7))
    assert torch.equal(a, b)
