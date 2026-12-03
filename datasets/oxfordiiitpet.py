from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .common import make_loaders, validate_distinct_split_names
from .registry import DatasetRegistry

OXFORDIIITPET_MEAN = (0.485, 0.456, 0.406)
OXFORDIIITPET_STD = (0.229, 0.224, 0.225)


def _build_transforms(
    augment: bool,
    image_size: int,
) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs the training and evaluation transforms for OxfordIIITPet dataset.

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
                transforms.Normalize(OXFORDIIITPET_MEAN, OXFORDIIITPET_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(resize_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(OXFORDIIITPET_MEAN, OXFORDIIITPET_STD),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(OXFORDIIITPET_MEAN, OXFORDIIITPET_STD),
        ]
    )

    return train_transform, eval_transform


@DatasetRegistry.register("oxfordiiitpet")
def load_oxfordiiitpet(
    data_dir: str = "./data",
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    augment: bool = True,
    image_size: int = 224,
    train_split: str = "trainval",
    eval_split: str = "test",
    target_type: str = "category",
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, int]:
    """
    Loads the OxfordIIITPet dataset with standardized transforms and DataLoaders.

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
        train_split (str, optional): Dataset split to use for training. Defaults to "trainval".
        eval_split (str, optional): Dataset split to use for evaluation. Defaults to "test".
        target_type (str, optional): Classification target, either "category" (37 classes)
            or "binary-category" (2 classes). Defaults to "category".

    Returns:
        Tuple[DataLoader, DataLoader, int]:
        A tuple containing:
            - The training DataLoader
            - The evaluation DataLoader
            - The number of output classes for the selected target type
    """
    validate_distinct_split_names(train_split, eval_split)
    class_counts = {"category": 37, "binary-category": 2}
    if target_type not in class_counts:
        raise ValueError("target_type must be 'category' or 'binary-category'.")

    data_path = Path(data_dir)
    train_transform, eval_transform = _build_transforms(augment, image_size)

    train_dataset = datasets.OxfordIIITPet(
        root=data_path,
        split=train_split,
        target_types=target_type,
        download=True,
        transform=train_transform,
    )
    eval_dataset = datasets.OxfordIIITPet(
        root=data_path,
        split=eval_split,
        target_types=target_type,
        download=True,
        transform=eval_transform,
    )

    train_loader, eval_loader = make_loaders(
        train_dataset, eval_dataset, batch_size, shuffle, num_workers, seed
    )

    num_classes = class_counts[target_type]

    return train_loader, eval_loader, num_classes
