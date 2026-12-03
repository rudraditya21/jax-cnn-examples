from importlib import import_module

from .registry import ModuleRegistry

_MODEL_MODULES = tuple(dict.fromkeys(ModuleRegistry._modules.values()))
_MODEL_ALIASES = {f"vgg{depth}_bn": f"vgg{depth}-bn" for depth in (11, 13, 16, 19)}
__all__ = [
    "ModuleRegistry",
    *_MODEL_MODULES,
    *(name for name in ModuleRegistry.list_models() if name.isidentifier()),
    *_MODEL_ALIASES,
]


def __getattr__(name: str):
    if name in _MODEL_MODULES:
        return import_module(f".{name}", package=__name__)
    model_name = _MODEL_ALIASES.get(name, name)
    if model_name in ModuleRegistry._modules:
        return ModuleRegistry.get(model_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
