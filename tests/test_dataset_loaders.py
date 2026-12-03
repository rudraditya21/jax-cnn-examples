import pytest
import torch
from torch.utils.data import Dataset, RandomSampler, SequentialSampler, TensorDataset

from datasets.common import make_loaders


def test_make_loaders_shuffles_only_training_data_and_pins_memory():
    dataset = TensorDataset(torch.arange(4))
    train_loader, eval_loader = make_loaders(
        dataset,
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
    )

    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(eval_loader.sampler, SequentialSampler)
    assert train_loader.pin_memory
    assert eval_loader.pin_memory


def test_make_loaders_rejects_empty_datasets():
    class EmptyDataset(Dataset):
        def __len__(self):
            return 0

        def __getitem__(self, index):
            raise IndexError

    with pytest.raises(ValueError, match="Training dataset is empty"):
        make_loaders(EmptyDataset(), TensorDataset(torch.arange(1)), 1, True, 0)
