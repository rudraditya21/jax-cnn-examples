from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

ModelFn = Callable[..., Any]


class ModuleRegistry:
    _registry: dict[str, ModelFn] = {}
    _modules = {
        "alexnet": "alexnet",
        "alexnet-lite": "alexnet",
        "convnext-t": "convnext",
        "convnext-s": "convnext",
        "densenet121": "densenet",
        "densenet169": "densenet",
        "densenet201": "densenet",
        "densenet161": "densenet",
        **{f"efficientnet-b{n}": "efficientnet" for n in range(8)},
        "googlenet": "googlenet",
        "lenet1": "lenet",
        "lenet4": "lenet",
        "lenet5": "lenet",
        **{
            f"mobilenetv1-{width}": "mobilenet"
            for width in ("1.0", "0.75", "0.5", "0.25")
        },
        **{
            f"mobilenetv2-{width}": "mobilenet"
            for width in ("1.0", "0.75", "0.5", "0.35")
        },
        "nfnet-f0": "nfnet",
        "nfnet-f1": "nfnet",
        "regnetx-400mf": "regnet",
        "regnetx-800mf": "regnet",
        "repvgg-a0": "repvgg",
        "repvgg-b1": "repvgg",
        **{f"resnet{depth}": "resnet" for depth in (18, 34, 50, 101, 152)},
        "resnext50-32x4d": "resnext",
        "resnext101-32x4d": "resnext",
        "resnext101-64x4d": "resnext",
        **{
            f"shufflenetv2-{width}": "shufflenet"
            for width in ("0.5", "1.0", "1.5", "2.0")
        },
        "squeezenet1.0": "squeezenet",
        "squeezenet1.1": "squeezenet",
        **{
            name: "vgg"
            for depth in (11, 13, 16, 19)
            for name in (f"vgg{depth}", f"vgg{depth}-bn")
        },
        "wideresnet28-10": "wide_resnet",
        "wideresnet40-2": "wide_resnet",
        "wideresnet16-8": "wide_resnet",
        "zfnet": "zfnet",
    }

    @classmethod
    def register(cls, name: str) -> Callable[[ModelFn], ModelFn]:
        def decorator(fn: ModelFn) -> ModelFn:
            if name in cls._registry:
                raise ValueError(f"Model '{name}' is already registered.")
            cls._registry[name] = fn
            return fn

        return decorator

    @classmethod
    def get(cls, name: str) -> ModelFn:
        if name in cls._registry:
            return cls._registry[name]
        module_name = cls._modules.get(name)
        if module_name is None:
            raise ValueError(f"Model '{name}' is not registered.")
        import_module(f".{module_name}", package="models")
        return cls._registry[name]

    @classmethod
    def list_models(cls) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*cls._modules, *cls._registry)))
