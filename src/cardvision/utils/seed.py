"""Ustawianie ziarna losowego dla wszystkich używanych bibliotek."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Ustawia ziarno dla random, NumPy i PyTorcha (CPU i CUDA).

    ``deterministic=True`` wymusza deterministyczne algorytmy cuDNN/CUDA. Trening jest
    wtedy wolniejszy, więc włączam to tylko dla przebiegów raportowanych w pracy
    (sekcja 14.2 planu).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # wpływa tylko na procesy potomne, np. workery DataLoadera
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        # wymagane przez cuBLAS, żeby mnożenia macierzy na GPU były powtarzalne
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` dla DataLoadera - każdy worker dostaje ziarno pochodne od głównego."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Generator do DataLoadera, żeby kolejność batchy nie zależała od stanu globalnego."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
