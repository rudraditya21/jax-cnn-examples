from pathlib import Path

import pytest

from datasets import imagefolder


def test_rejects_different_train_and_eval_class_mappings(monkeypatch, tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()

    class FakeImageFolder:
        def __init__(self, root, transform):
            self.class_to_idx = {"cat": 0} if Path(root).name == "train" else {"dog": 0}

    monkeypatch.setattr(imagefolder.datasets, "ImageFolder", FakeImageFolder)

    with pytest.raises(ValueError, match="class mappings do not match"):
        imagefolder.load_imagefolder(data_dir=str(tmp_path), num_workers=0)
