import pytest

from datasets.common import split_indices
from datasets.inaturalist import _shared_target_transforms


class FakeINaturalist:
    def __init__(self, categories):
        self.categories_index = {"family": categories}


def test_inaturalist_aligns_taxonomy_ids_and_includes_missing_classes():
    train_dataset = FakeINaturalist({"canidae": 0, "felidae": 1})
    eval_dataset = FakeINaturalist({"felidae": 0, "ursidae": 1})

    train_transform, eval_transform, num_classes = _shared_target_transforms(
        train_dataset, eval_dataset, "family"
    )

    train_labels = [train_transform(label) for label in (0, 1)]
    eval_labels = [eval_transform(label) for label in (0, 1)]
    assert num_classes == 3
    assert train_labels == [0, 1]
    assert eval_labels == [1, 2]
    assert set(train_labels + eval_labels) == set(range(num_classes))


def test_split_indices_are_exhaustive_and_do_not_overlap():
    train_indices, eval_indices = split_indices(num_samples=20, eval_split=0.25, seed=7)

    assert set(train_indices).isdisjoint(eval_indices)
    assert sorted(train_indices + eval_indices) == list(range(20))
    assert split_indices(20, 0.25, 7) == (train_indices, eval_indices)


@pytest.mark.parametrize(
    ("num_samples", "eval_split"),
    [(1, 0.2), (10, 0.0), (10, 1.0), (2, 0.1)],
)
def test_split_indices_reject_empty_or_invalid_partitions(num_samples, eval_split):
    with pytest.raises(ValueError):
        split_indices(num_samples, eval_split, seed=0)
