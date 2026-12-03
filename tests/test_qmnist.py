import pytest

from datasets import qmnist


@pytest.mark.parametrize("split", ["train", "all", "unknown"])
def test_rejects_split_that_can_overlap_training(split):
    with pytest.raises(ValueError, match="split must be 'test' or 'nist'"):
        qmnist.load_qmnist(split=split)


@pytest.mark.parametrize("eval_split", ["test", "nist"])
def test_training_and_evaluation_use_separate_splits(monkeypatch, eval_split):
    requested_splits = []

    class FakeQMNIST:
        def __init__(self, **kwargs):
            requested_splits.append(kwargs["what"])

        def __len__(self):
            return 1

        def __getitem__(self, index):
            raise AssertionError("The dataset should not be read by this test.")

    monkeypatch.setattr(qmnist.datasets, "QMNIST", FakeQMNIST)

    qmnist.load_qmnist(split=eval_split, num_workers=0)

    assert requested_splits == ["train", eval_split]
