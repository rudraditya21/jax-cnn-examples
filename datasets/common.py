import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def split_indices(
    num_samples: int,
    eval_split: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return a deterministic, exhaustive, non-overlapping train/eval split."""
    if num_samples < 2:
        raise ValueError("At least two samples are required for a train/eval split.")
    if not 0.0 < eval_split < 1.0:
        raise ValueError("eval_split must be between 0 and 1.")

    eval_size = int(num_samples * eval_split)
    if eval_size == 0 or eval_size == num_samples:
        raise ValueError("eval_split results in an empty train or eval set.")

    indices = torch.randperm(num_samples, generator=torch.Generator().manual_seed(seed)).tolist()
    train_indices = indices[:-eval_size]
    eval_indices = indices[-eval_size:]
    return train_indices, eval_indices


def validate_distinct_split_names(train_split: str, eval_split: str) -> None:
    """Reject an identical named split for training and evaluation."""
    if train_split == eval_split:
        raise ValueError("Training and evaluation split names must be different.")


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
