from importlib import import_module

from .registry import DatasetRegistry

_DATASET_MODULES = tuple(dict.fromkeys(DatasetRegistry._modules.values()))

__all__ = ["DatasetRegistry", *_DATASET_MODULES]


def __getattr__(name: str):
    if name in _DATASET_MODULES:
        return import_module(f".{name}", package=__name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
