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
uv run python main.py list --section all
```

Run a short training sanity check or check one model's forward shape:

```bash
uv run python main.py train --dataset cifar10 --model resnet18 --epochs 1 --max-steps 50
uv run python main.py check-model --model resnet18 --num-classes 10 --image-size 32 32
```

`check-model --all-models` checks each registered model and may take substantially longer than
checking one model.

### Training options and limits

- `--epochs` sets the total epoch count. `--max-steps` defaults to 50 updates per epoch; use a
  negative value for a full pass through the training loader.
- `--batch-size`, `--learning-rate`, `--num-workers`, `--seed`, `--device`, and `--num-classes`
  control the corresponding training settings. The class override must be at least the dataset's
  class count.
- `--no-augment` disables training augmentation. `--image-size H W` resizes batches before they
  enter the model; without it, the dataset loader's output size is used.
- `--graph` displays training metrics and `--graph-out PATH` selects an output image path.

The CLI converts image batches to JAX's NHWC layout. Loader output sizes vary: MNIST, Fashion-MNIST,
KMNIST, QMNIST, and EMNIST use 28x28; CIFAR-10, CIFAR-100, SVHN, and GTSRB use 32x32; FER2013 uses
48x48; EuroSAT uses 64x64; STL10 and PCAM use 96x96. Most other image loaders resize/crop to
224x224. Digit datasets use one channel and most others use RGB. Models do not all support every
size or channel count; use `--image-size` when needed.

Training reports average loss and accuracy over the training batches it processes. Evaluation
reports deterministic accuracy on only the first evaluation batch, so it is a quick sample metric,
not full-dataset accuracy. The loop uses plain SGD without momentum or a learning-rate scheduler.

### Dataset files and splits

Torchvision adapters generally download their datasets under `--data-dir` (default `./data`) when
their source supports downloading. ImageNet must be present locally. ImageFolder also uses local
files and expects class directories under separate train and validation folders:

```text
data/
  train/
    class_a/
    class_b/
  val/
    class_a/
    class_b/
```

Select this adapter with `--dataset imagefolder`; change the root with `--data-dir`. Both splits
must contain the same class directory names. ImageNet uses the same `train/<class>` and
`val/<class>` layout. Its loader can use torchvision's ImageNet metadata or fall back to
ImageFolder-style class directories.

Caltech101, Caltech256, and EuroSAT do not have a train/evaluation split in these loaders; each is
split deterministically into 80% training and 20% evaluation using `--seed`. QMNIST always trains
on its training split and evaluates on the test split. The other adapters use their documented
Torchvision train/validation or train/test defaults. Large datasets, especially ImageNet and
iNaturalist, require substantial disk space; iNaturalist downloads its 2021 train and validation
archives by default.

CelebA is configured as identity classification, not facial-attribute prediction. Oxford-IIIT
Pet uses 37 breed categories by default; its loader also supports a two-class cat/dog target.

Save a checkpoint after each completed epoch with `--checkpoint-out`, then resume to a total
epoch count with `--resume`:

```bash
uv run python main.py train --dataset cifar10 --model resnet18 --epochs 5 --max-steps 50 \
  --checkpoint-out checkpoints/cifar10-resnet18.pkl
uv run python main.py train --dataset cifar10 --model resnet18 --epochs 10 --max-steps 50 \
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
