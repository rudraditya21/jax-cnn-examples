import pickle

import pytest

from checkpoints import load_checkpoint, save_checkpoint


def test_checkpoint_round_trips_training_state(tmp_path):
    path = tmp_path / "run" / "state.pkl"
    state = {
        "config": {"dataset": "cifar10", "model": "resnet18"},
        "next_epoch": 3,
        "params": {"weight": [1.0, 2.0]},
        "history": [(1, 1.2, 55.0, 50.0)],
    }

    save_checkpoint(path, state)

    loaded = load_checkpoint(path)
    assert loaded["version"] == 1
    assert {key: loaded[key] for key in state} == state


def test_checkpoint_rejects_unsupported_format(tmp_path):
    path = tmp_path / "invalid.pkl"
    path.write_bytes(pickle.dumps({"version": 0}))

    with pytest.raises(ValueError, match="Unsupported or invalid"):
        load_checkpoint(path)
