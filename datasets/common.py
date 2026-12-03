from torch.utils.data import DataLoader, Dataset


def make_loaders(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    """Build the repository's standard train and evaluation data loaders."""
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")
    if len(eval_dataset) == 0:
        raise ValueError("Evaluation dataset is empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, eval_loader
