from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .common import make_loaders, validate_distinct_split_names
from .registry import DatasetRegistry

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def _build_transforms(augment: bool) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs the training and evaluation transforms for SVHN dataset.

    Args:
        augment (bool): If True, data augmentation operations are applied to the training set.

    Returns:
        Tuple[transforms.Compose, transforms.Compose]:
        A tuple containing the training transform and the evaluation transform.
    """
    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize(SVHN_MEAN, SVHN_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(SVHN_MEAN, SVHN_STD),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )

    return train_transform, eval_transform


@DatasetRegistry.register("svhn")
def load_svhn(
    data_dir: str = "./data",
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    augment: bool = True,
    train_split: str = "train",
    eval_split: str = "test",
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, int]:
    """
    Loads the SVHN dataset with standardized transforms and DataLoaders.

    Args:
        data_dir (str, optional): Directory where the dataset is stored or will be downloaded.
            Defaults to "./data".
        batch_size (int, optional): Number of samples per batch. Defaults to 64.
        shuffle (bool, optional): Whether to shuffle the training dataset. Defaults to True.
        num_workers (int, optional): Number of worker subprocesses used by the DataLoader.
            Defaults to 4.
        augment (bool, optional): Whether to apply data augmentation to the training set.
            Defaults to True.
        train_split (str, optional): Dataset split to use for training. Defaults to "train".
        eval_split (str, optional): Dataset split to use for evaluation. Defaults to "test".

    Returns:
        Tuple[DataLoader, DataLoader, int]:
        A tuple containing:
            - The training DataLoader
            - The evaluation DataLoader
            - The number of output classes (10 for SVHN)
    """
    validate_distinct_split_names(train_split, eval_split)
    data_path = Path(data_dir)
    train_transform, eval_transform = _build_transforms(augment)

    train_dataset = datasets.SVHN(
        root=data_path,
        split=train_split,
        download=True,
        transform=train_transform,
    )

    eval_dataset = datasets.SVHN(
        root=data_path,
        split=eval_split,
        download=True,
        transform=eval_transform,
    )

    train_loader, eval_loader = make_loaders(
        train_dataset, eval_dataset, batch_size, shuffle, num_workers, seed
    )

    num_classes = 10

    return train_loader, eval_loader, num_classes
