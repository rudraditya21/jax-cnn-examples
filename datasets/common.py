import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loaders(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build the repository's standard train and evaluation data loaders."""
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")
    if len(eval_dataset) == 0:
        raise ValueError("Evaluation dataset is empty.")

    train_generator = torch.Generator().manual_seed(seed)
    eval_generator = torch.Generator().manual_seed(seed + 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=train_generator,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=eval_generator,
    )
    return train_loader, eval_loader
