from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .common import make_loaders
from .registry import DatasetRegistry

INATURALIST_MEAN = (0.485, 0.456, 0.406)
INATURALIST_STD = (0.229, 0.224, 0.225)


def _build_transforms(
    augment: bool,
    image_size: int,
) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs the training and evaluation transforms for INaturalist dataset.

    Args:
        augment (bool): If True, data augmentation operations are applied to the training set.
        image_size (int): Spatial size to resize/crop images to.

    Returns:
        Tuple[transforms.Compose, transforms.Compose]:
        A tuple containing the training transform and the evaluation transform.
    """
    resize_size = image_size + 32
    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(INATURALIST_MEAN, INATURALIST_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(resize_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(INATURALIST_MEAN, INATURALIST_STD),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(INATURALIST_MEAN, INATURALIST_STD),
        ]
    )

    return train_transform, eval_transform


def _to_int_target(target: object) -> int:
    if isinstance(target, tuple):
        if len(target) != 1:
            raise ValueError("INaturalist target tuple must contain exactly one value.")
        target = target[0]
    if isinstance(target, torch.Tensor):
        return int(target.item())
    return int(target)


def _shared_target_transforms(
    train_dataset: object,
    eval_dataset: object,
    target_type: str,
) -> tuple[Callable[[object], int], Callable[[object], int], int]:
    """Align taxonomy targets by category name across dataset versions/splits."""

    def labels_by_id(dataset: object) -> dict[int, str]:
        if target_type == "full":
            categories = getattr(dataset, "all_categories", None)
            if categories is None:
                raise ValueError("Unable to read full category labels for INaturalist.")
            return {index: name for index, name in enumerate(categories)}

        categories_index = getattr(dataset, "categories_index", None)
        if not isinstance(categories_index, dict) or target_type not in categories_index:
            raise ValueError(f"Unable to read '{target_type}' category labels for INaturalist.")
        return {int(index): name for name, index in categories_index[target_type].items()}

    train_labels = labels_by_id(train_dataset)
    eval_labels = labels_by_id(eval_dataset)
    shared_labels = sorted(set(train_labels.values()) | set(eval_labels.values()))
    if not shared_labels:
        raise ValueError("INaturalist has no category labels for the selected target type.")
    label_to_class = {label: index for index, label in enumerate(shared_labels)}

    def make_transform(id_to_label: dict[int, str]) -> Callable[[object], int]:
        def transform(target: object) -> int:
            label_id = _to_int_target(target)
            try:
                return label_to_class[id_to_label[label_id]]
            except KeyError as error:
                raise ValueError(f"Unknown INaturalist target label: {label_id}") from error

        return transform

    return make_transform(train_labels), make_transform(eval_labels), len(shared_labels)


@DatasetRegistry.register("inaturalist")
def load_inaturalist(
    data_dir: str = "./data",
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    augment: bool = True,
    image_size: int = 224,
    train_version: str = "2021_train",
    eval_version: str = "2021_valid",
    target_type: str = "full",
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, int]:
    """
    Loads the INaturalist dataset with standardized transforms and DataLoaders.

    Args:
        data_dir (str, optional): Directory where the dataset is stored or will be downloaded.
            Defaults to "./data".
        batch_size (int, optional): Number of samples per batch. Defaults to 64.
        shuffle (bool, optional): Whether to shuffle the training dataset. Defaults to True.
        num_workers (int, optional): Number of worker subprocesses used by the DataLoader.
            Defaults to 4.
        augment (bool, optional): Whether to apply data augmentation to the training set.
            Defaults to True.
        image_size (int, optional): Spatial size to resize/crop images to. Defaults to 224.
        train_version (str, optional): Dataset version to use for training.
            Defaults to "2021_train".
        eval_version (str, optional): Dataset version to use for evaluation.
            Defaults to "2021_valid".
        target_type (str, optional): Target hierarchy type. Defaults to "full".

    Returns:
        Tuple[DataLoader, DataLoader, int]:
        A tuple containing:
            - The training DataLoader
            - The evaluation DataLoader
            - The number of output classes inferred from the training set
    """
    data_path = Path(data_dir)
    train_transform, eval_transform = _build_transforms(augment, image_size)

    train_dataset = datasets.INaturalist(
        root=data_path,
        version=train_version,
        target_type=target_type,
        download=True,
        transform=train_transform,
        target_transform=None,
    )
    eval_dataset = datasets.INaturalist(
        root=data_path,
        version=eval_version,
        target_type=target_type,
        download=True,
        transform=eval_transform,
        target_transform=None,
    )

    train_target_transform, eval_target_transform, num_classes = _shared_target_transforms(
        train_dataset, eval_dataset, target_type
    )
    train_dataset.target_transform = train_target_transform
    eval_dataset.target_transform = eval_target_transform

    train_loader, eval_loader = make_loaders(
        train_dataset, eval_dataset, batch_size, shuffle, num_workers, seed
    )

    return train_loader, eval_loader, num_classes
