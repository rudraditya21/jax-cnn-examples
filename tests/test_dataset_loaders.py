import pytest
import torch
from torch.utils.data import Dataset, RandomSampler, SequentialSampler, TensorDataset

from datasets.common import make_loaders, validate_distinct_split_names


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


def test_make_loaders_repeats_shuffle_order_for_same_seed():
    dataset = TensorDataset(torch.arange(16))
    first_train, first_eval = make_loaders(dataset, dataset, 4, True, 0, seed=123)
    second_train, second_eval = make_loaders(dataset, dataset, 4, True, 0, seed=123)

    assert list(first_train.sampler) == list(second_train.sampler)
    assert first_train.generator.initial_seed() == 123
    assert first_eval.generator.initial_seed() == 124


def test_make_loaders_rejects_empty_datasets():
    class EmptyDataset(Dataset):
        def __len__(self):
            return 0

        def __getitem__(self, index):
            raise IndexError

    with pytest.raises(ValueError, match="Training dataset is empty"):
        make_loaders(EmptyDataset(), TensorDataset(torch.arange(1)), 1, True, 0)


def test_named_train_and_eval_splits_must_be_distinct():
    with pytest.raises(ValueError, match="split names must be different"):
        validate_distinct_split_names("train", "train")

    validate_distinct_split_names("train", "test")
