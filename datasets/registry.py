from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

DatasetFn = Callable[..., tuple[Any, Any, int]]


class DatasetRegistry:
    _registry: dict[str, DatasetFn] = {}
    _modules = {
        "caltech101": "caltech101",
        "caltech256": "caltech256",
        "celeba": "celeba",
        "cifar10": "cifar10",
        "cifar100": "cifar100",
        "country211": "country211",
        "dtd": "dtd",
        "emnist": "emnist",
        "eurosat": "eurosat",
        "fashion_mnist": "fashion_mnist",
        "fer2013": "fer2013",
        "flowers102": "flowers102",
        "food101": "food101",
        "gtsrb": "gtsrb",
        "imagefolder": "imagefolder",
        "imagenet": "imagenet",
        "inaturalist": "inaturalist",
        "kmnist": "kmnist",
        "mnist": "mnist",
        "oxfordiiitpet": "oxfordiiitpet",
        "pcam": "pcam",
        "places365": "places365",
        "qmnist": "qmnist",
        "stl10": "stl10",
        "sun397": "sun397",
        "svhn": "svhn",
    }

    @classmethod
    def register(cls, name: str) -> Callable[[DatasetFn], DatasetFn]:
        def decorator(fn: DatasetFn) -> DatasetFn:
            if name in cls._registry:
                raise ValueError(f"Dataset '{name}' is already registered.")
            cls._registry[name] = fn
            return fn

        return decorator

    @classmethod
    def get(cls, name: str) -> DatasetFn:
        if name in cls._registry:
            return cls._registry[name]
        module_name = cls._modules.get(name)
        if module_name is None:
            raise ValueError(f"Dataset '{name}' is not registered.")
        import_module(f".{module_name}", package="datasets")
        return cls._registry[name]

    @classmethod
    def list_datasets(cls) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*cls._modules, *cls._registry)))
