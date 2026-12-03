import torch
from torch.utils.data import RandomSampler, SequentialSampler, TensorDataset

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
