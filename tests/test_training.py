import pytest

from main import train_model


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 0),
        ("epochs", 0),
        ("learning_rate", 0.0),
        ("num_classes_override", 0),
        ("max_steps", 0),
    ],
)
def test_train_model_rejects_invalid_configuration(field, value):
    config = {
        "dataset": "unused",
        "model_name": "unused",
        "data_dir": "unused",
        "batch_size": 2,
        "num_workers": 0,
        "augment": False,
        "num_classes_override": None,
        "epochs": 1,
        "learning_rate": 0.001,
        "max_steps": 1,
        "resize_to": None,
        "device": "auto",
        "seed": 0,
        "show_table": False,
        "show_graph": False,
        "graph_out": None,
    }
    config[field] = value

    with pytest.raises(ValueError):
        train_model(**config)
