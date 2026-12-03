# JAX CNN Examples

Minimal JAX CNN model zoo with a quick training sanity check.

## Setup

Use Python 3.11 or newer. Dependencies are declared in `pyproject.toml` and pinned for the
default PyPI environment in `uv.lock`.

```bash
python3 -m pip install uv
uv sync --extra plots
```

The `plots` extra installs Matplotlib for the optional `--graph` output. Accelerator builds can
need platform-specific JAX or PyTorch packages. Follow the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
and [PyTorch install guide](https://pytorch.org/get-started/locally/) for those environments.

Install the test extra and run the focused checks with:

```bash
uv sync --extra plots --extra test
uv run pytest
```

## Usage

List models and datasets:

```bash
python3 main.py list --section all
```

Run a short training sanity check:

```bash
python3 main.py train --dataset cifar10 --model resnet18 --epochs 1 --max-steps 50
```

The reported evaluation accuracy is a deterministic sample from the first evaluation batch.
Training keeps the dataset's output size by default (32x32 for CIFAR-10). Pass
`--image-size H W` to resize inputs, such as `--image-size 224 224` for models designed for
ImageNet-sized images. Some models require larger inputs than small datasets provide.

Save a checkpoint after each completed epoch with `--checkpoint-out`, then resume to a total
epoch count with `--resume`:

```bash
python3 main.py train --dataset cifar10 --model resnet18 --epochs 5 --max-steps 50 \
  --checkpoint-out checkpoints/cifar10-resnet18.pkl
python3 main.py train --dataset cifar10 --model resnet18 --epochs 10 --max-steps 50 \
  --resume checkpoints/cifar10-resnet18.pkl
```

Resuming validates the model, dataset, and training settings before restoring parameters,
progress, and random states. Checkpoints are written at epoch boundaries, so an interruption
mid-epoch resumes from the most recently completed epoch. Only load checkpoint files you trust.

## Implemented Models

| Model | Model | Model | Model |
| --- | --- | --- | --- |
| alexnet | alexnet-lite | convnext-s | convnext-t |
| densenet121 | densenet161 | densenet169 | densenet201 |
| efficientnet-b0 | efficientnet-b1 | efficientnet-b2 | efficientnet-b3 |
| efficientnet-b4 | efficientnet-b5 | efficientnet-b6 | efficientnet-b7 |
| googlenet | lenet1 | lenet4 | lenet5 |
| mobilenetv1-0.25 | mobilenetv1-0.5 | mobilenetv1-0.75 | mobilenetv1-1.0 |
| mobilenetv2-0.35 | mobilenetv2-0.5 | mobilenetv2-0.75 | mobilenetv2-1.0 |
| nfnet-f0 | nfnet-f1 | regnetx-400mf | regnetx-800mf |
| repvgg-a0 | repvgg-b1 | resnet101 | resnet152 |
| resnet18 | resnet34 | resnet50 | resnext101-32x4d |
| resnext101-64x4d | resnext50-32x4d | shufflenetv2-0.5 | shufflenetv2-1.0 |
| shufflenetv2-1.5 | shufflenetv2-2.0 | squeezenet1.0 | squeezenet1.1 |
| vgg11 | vgg11-bn | vgg13 | vgg13-bn |
| vgg16 | vgg16-bn | vgg19 | vgg19-bn |
| wideresnet16-8 | wideresnet28-10 | wideresnet40-2 | zfnet |

## Model Fidelity

These are compact implementations initialized from scratch, not pretrained checkpoints or exact
reference reproductions. Model names identify the architecture family; results should not be
compared directly with published scores.

- **ConvNeXt-T/S:** Uses BatchNorm and ReLU in place of LayerNorm and GELU, and omits LayerScale
  and stochastic depth.
- **EfficientNet-B0–B7:** Uses MBConv blocks with ReLU, but omits squeeze-excitation and stochastic
  depth.
- **NFNet-F0/F1:** These are simplified NFNet-style bottleneck networks and use BatchNorm, so they
  are not normalizer-free implementations.

## Implemented Datasets

| Dataset | Dataset | Dataset |
| --- | --- | --- |
| caltech101 | caltech256 | celeba |
| cifar10 | cifar100 | country211 |
| dtd | emnist | eurosat |
| fashion_mnist | fer2013 | flowers102 |
| food101 | gtsrb | imagefolder |
| imagenet | inaturalist | kmnist |
| mnist | oxfordiiitpet | pcam |
| places365 | qmnist | stl10 |
| sun397 | svhn |  |
