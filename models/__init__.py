from importlib import import_module

from .registry import ModuleRegistry

_MODEL_MODULES = tuple(dict.fromkeys(ModuleRegistry._modules.values()))
_MODEL_ALIASES = {
    "alexnet_lite": "alexnet-lite",
    "convnext_t": "convnext-t",
    "convnext_s": "convnext-s",
    "mobilenetv1_1": "mobilenetv1-1.0",
    "mobilenetv1_075": "mobilenetv1-0.75",
    "mobilenetv1_05": "mobilenetv1-0.5",
    "mobilenetv1_025": "mobilenetv1-0.25",
    "mobilenetv2_1": "mobilenetv2-1.0",
    "mobilenetv2_075": "mobilenetv2-0.75",
    "mobilenetv2_05": "mobilenetv2-0.5",
    "mobilenetv2_035": "mobilenetv2-0.35",
    "nfnet_f0": "nfnet-f0",
    "nfnet_f1": "nfnet-f1",
    "regnetx_400mf": "regnetx-400mf",
    "regnetx_800mf": "regnetx-800mf",
    "repvgg_a0": "repvgg-a0",
    "repvgg_b1": "repvgg-b1",
    "resnext50_32x4d": "resnext50-32x4d",
    "resnext101_32x4d": "resnext101-32x4d",
    "resnext101_64x4d": "resnext101-64x4d",
    "shufflenetv2_05": "shufflenetv2-0.5",
    "shufflenetv2_10": "shufflenetv2-1.0",
    "shufflenetv2_15": "shufflenetv2-1.5",
    "shufflenetv2_20": "shufflenetv2-2.0",
    "squeezenet_1_0": "squeezenet1.0",
    "squeezenet_1_1": "squeezenet1.1",
    **{f"vgg{depth}_bn": f"vgg{depth}-bn" for depth in (11, 13, 16, 19)},
    "wideresnet28_10": "wideresnet28-10",
    "wideresnet40_2": "wideresnet40-2",
    "wideresnet16_8": "wideresnet16-8",
}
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
