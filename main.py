import argparse
import math
import random
import time
from collections.abc import Iterable

from checkpoints import load_checkpoint, save_checkpoint
from datasets.registry import DatasetRegistry
from models.registry import ModuleRegistry


def _console():
    from rich.console import Console

    return Console(highlight=False)


def _print_table(title: str, rows: Iterable[tuple[str, str]]) -> None:
    from rich.table import Table

    table = Table(title=title)
    table.add_column("Option", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")
    for key, value in rows:
        table.add_row(key, value)
    _console().print(table)


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes", "y", "t"):
        return True
    if normalized in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value (true/false).")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected an integer greater than zero.")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a finite number greater than zero.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Expected an integer greater than or equal to zero.")
    return parsed


def _nonzero_int(value: str) -> int:
    parsed = int(value)
    if parsed == 0:
        raise argparse.ArgumentTypeError("Expected a nonzero integer.")
    return parsed


def list_items(section: str) -> None:
    if section in ("models", "all"):
        _print_table(
            "Available Models",
            [(str(idx + 1), name) for idx, name in enumerate(ModuleRegistry.list_models())],
        )
    if section in ("datasets", "all"):
        _print_table(
            "Available Datasets",
            [(str(idx + 1), name) for idx, name in enumerate(DatasetRegistry.list_datasets())],
        )


def _set_device(device: str) -> None:
    """
    Set the JAX platform to target (CPU/GPU/TPU) for Colab/TPU use.
    """
    if device and device != "auto":
        import jax

        jax.config.update("jax_platform_name", device)


def run_model_check(
    model_name: str,
    num_classes: int,
    batch_size: int,
    image_size: tuple[int, int],
    channels: int,
    device: str,
    seed: int,
    echo_config: bool,
) -> None:
    if num_classes <= 0 or batch_size <= 0 or channels <= 0:
        raise ValueError("num_classes, batch_size, and channels must be greater than zero.")
    if any(size <= 0 for size in image_size):
        raise ValueError("image dimensions must be greater than zero.")

    _set_device(device)

    import jax
    import jax.numpy as jnp

    init_fun, apply_fun = ModuleRegistry.get(model_name)(num_classes=num_classes)

    h, w = image_size
    dummy_shape = (batch_size, h, w, channels)
    init_rng, apply_rng = jax.random.split(jax.random.PRNGKey(seed))

    out_shape, params = init_fun(init_rng, dummy_shape)
    dummy = jnp.ones(dummy_shape, jnp.float32)
    output = apply_fun(params, dummy, rng=apply_rng, deterministic=True)

    device_used = jax.devices()[0].platform
    if echo_config:
        _print_table(
            f"Model Check: {model_name}",
            [
                ("num-classes", str(num_classes)),
                ("batch-size", str(batch_size)),
                ("image-size", f"{h}x{w}"),
                ("channels", str(channels)),
                ("device", device_used),
                ("output-shape", str(output.shape)),
            ],
        )
    else:
        _console().print(
            f"[green]Success[/green]: {model_name} ran on {device_used} with output shape {output.shape}"
        )


def _one_hot(labels, num_classes: int):
    import jax.numpy as jnp

    return jnp.eye(num_classes, dtype=jnp.float32)[labels]


def train_model(
    dataset: str,
    model_name: str,
    data_dir: str,
    batch_size: int,
    num_workers: int,
    augment: bool,
    num_classes_override: int | None,
    epochs: int,
    learning_rate: float,
    max_steps: int | None,
    resize_to: tuple[int, int] | None,
    device: str,
    seed: int,
    show_table: bool,
    show_graph: bool,
    graph_out: str | None,
    checkpoint_out: str | None = None,
    resume: str | None = None,
) -> None:
    """
    Minimal JAX training loop to sanity-check model/dataset wiring.
    Keeps things intentionally lightweight (SGD, small steps) for quick verification.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if num_workers < 0:
        raise ValueError("num_workers must be zero or greater.")
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite number greater than zero.")
    if num_classes_override is not None and num_classes_override <= 0:
        raise ValueError("num_classes must be greater than zero.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive or None.")
    if resize_to is not None and any(size <= 0 for size in resize_to):
        raise ValueError("image dimensions must be greater than zero.")
    if resume is not None and checkpoint_out is None:
        checkpoint_out = resume

    _set_device(device)

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from rich.table import Table

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_loader, eval_loader, num_classes_from_ds = DatasetRegistry.get(dataset)(
        data_dir=data_dir,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        augment=augment,
        seed=seed,
    )
    device_used = jax.devices()[0].platform

    if num_classes_from_ds <= 0:
        raise ValueError("The dataset must provide a positive number of classes.")
    if (
        num_classes_override is not None
        and num_classes_override < num_classes_from_ds
    ):
        raise ValueError(
            "num_classes cannot be smaller than the dataset's number of classes."
        )
    num_classes = (
        num_classes_override if num_classes_override is not None else num_classes_from_ds
    )
    init_fun, apply_fun = ModuleRegistry.get(model_name)(num_classes=num_classes)
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)

    # Infer input shape from one batch.
    sample_x, _ = next(iter(train_loader))
    sample_np = sample_x.numpy()
    if sample_np.ndim != 4:
        raise ValueError(f"Expected 4D input (NCHW), got shape {sample_np.shape}")
    if resize_to is not None:
        import torch.nn.functional as F

        sample_tensor = torch.from_numpy(sample_np)
        sample_tensor = F.interpolate(
            sample_tensor,
            size=resize_to,
            mode="bilinear",
            align_corners=False,
        )
        sample_np = sample_tensor.numpy()
    sample_np = np.transpose(sample_np, (0, 2, 3, 1))
    input_shape = sample_np.shape

    out_shape, params = init_fun(init_rng, input_shape)

    checkpoint_config = {
        "dataset": dataset,
        "model": model_name,
        "data_dir": data_dir,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "augment": augment,
        "num_classes": num_classes,
        "learning_rate": learning_rate,
        "max_steps": max_steps,
        "resize_to": resize_to,
        "seed": seed,
        "device": device,
    }
    start_epoch = 0
    history: list[tuple[int, float, float, float]] = []
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        if checkpoint.get("config") != checkpoint_config:
            raise ValueError("Checkpoint configuration does not match this training run.")
        start_epoch = int(checkpoint["next_epoch"])
        if not 0 <= start_epoch <= epochs:
            raise ValueError("Checkpoint progress is outside the requested epoch range.")
        params = jax.tree_util.tree_map(jnp.asarray, checkpoint["params"])
        rng = jnp.asarray(checkpoint["jax_rng"])
        history = list(checkpoint["history"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        train_loader.generator.set_state(checkpoint["train_loader_rng"])
        eval_loader.generator.set_state(checkpoint["eval_loader_rng"])

    if resume is None:
        _console().print(
            f"[cyan]Initialized[/cyan] {model_name} for {dataset} -> "
            f"input {input_shape}, output {out_shape}"
        )
    else:
        progress = (
            f"completed {start_epoch}/{epochs} epochs"
            if start_epoch == epochs
            else f"epoch {start_epoch + 1}/{epochs}"
        )
        _console().print(f"[cyan]Resuming[/cyan] {model_name} for {dataset} at {progress}")

    def _to_array(batch):
        imgs, labels = batch
        x = imgs.numpy()
        if resize_to is not None:
            import torch.nn.functional as F

            # Upsample NCHW to desired spatial size for models expecting larger inputs.
            x_tensor = torch.from_numpy(x)
            x_tensor = F.interpolate(
                x_tensor,
                size=resize_to,
                mode="bilinear",
                align_corners=False,
            )
            x = x_tensor.numpy()
        x = np.transpose(x, (0, 2, 3, 1))  # NCHW -> NHWC
        y = labels.numpy().astype(np.int32)
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise ValueError("Expected one class label per input image.")
        if y.size and (y.min() < 0 or y.max() >= num_classes):
            raise ValueError(f"Labels must be in the range [0, {num_classes}).")
        return x, y

    @jax.jit
    def loss_and_grads(p, rng_key, x_np, y_np):
        x = jnp.asarray(x_np)
        y = jnp.asarray(y_np)
        onehot = _one_hot(y, num_classes)

        def forward(params):
            logits = apply_fun(params, x, rng=rng_key, deterministic=False)
            log_probs = logits - jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
            loss = -jnp.mean(jnp.sum(onehot * log_probs, axis=-1))
            preds = jnp.argmax(logits, axis=-1)
            acc = jnp.mean(preds == y)
            return loss, acc

        (loss, acc), grads = jax.value_and_grad(forward, has_aux=True)(p)
        return loss, acc, grads

    @jax.jit
    def sgd_update(p, g):
        return jax.tree_util.tree_map(lambda param, grad: param - learning_rate * grad, p, g)

    start_time = time.perf_counter()

    for epoch in range(start_epoch, epochs):
        train_loss = 0.0
        train_acc = 0.0
        steps = 0
        for step, batch in enumerate(train_loader):
            if max_steps is not None and step >= max_steps:
                break
            rng, step_rng = jax.random.split(rng)
            x_np, y_np = _to_array(batch)
            loss, acc, grads = loss_and_grads(params, step_rng, x_np, y_np)
            params = sgd_update(params, grads)
            train_loss += float(loss)
            train_acc += float(acc)
            steps += 1

        train_loss /= max(1, steps)
        train_acc = (train_acc / max(1, steps)) * 100.0

        # Keep evaluation lightweight and make its sampled nature clear in the output.
        eval_batch = next(iter(eval_loader))
        x_np, y_np = _to_array(eval_batch)
        logits = apply_fun(params, jnp.asarray(x_np), deterministic=True)
        preds = jnp.argmax(logits, axis=-1)
        eval_acc = float(jnp.mean(preds == jnp.asarray(y_np)) * 100.0)

        _console().print(
            f"[magenta]Epoch {epoch+1}/{epochs}[/magenta] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% "
            f"eval_acc(sample)={eval_acc:.2f}%"
        )
        history.append((epoch + 1, train_loss, train_acc, eval_acc))
        if checkpoint_out is not None:
            save_checkpoint(
                checkpoint_out,
                {
                    "config": checkpoint_config,
                    "next_epoch": epoch + 1,
                    "params": jax.device_get(params),
                    "jax_rng": jax.device_get(rng),
                    "history": history,
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "train_loader_rng": train_loader.generator.get_state(),
                    "eval_loader_rng": eval_loader.generator.get_state(),
                },
            )
            _console().print(f"[cyan]Saved checkpoint[/cyan]: {checkpoint_out}")

    elapsed = time.perf_counter() - start_time

    if show_table:
        table = Table(title="Training Metrics")
        table.add_column("Epoch", justify="right", style="cyan")
        table.add_column("Train Loss", justify="right")
        table.add_column("Train Acc (%)", justify="right")
        table.add_column("Eval Acc (sample %)", justify="right")
        for epoch, train_loss, train_acc, eval_acc in history:
            table.add_row(
                str(epoch),
                f"{train_loss:.4f}",
                f"{train_acc:.2f}",
                f"{eval_acc:.2f}",
            )
        _console().print(table)

    if show_graph:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            _console().print(
                "[yellow]Warning[/yellow]: matplotlib is not installed; cannot show graph."
            )
            return

        epochs_axis = [entry[0] for entry in history]
        train_losses = [entry[1] for entry in history]
        train_accs = [entry[2] for entry in history]
        eval_accs = [entry[3] for entry in history]

        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
        ax_loss.plot(epochs_axis, train_losses, marker="o", label="train_loss")
        ax_loss.set_title("Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.2)

        ax_acc.plot(epochs_axis, train_accs, marker="o", label="train_acc")
        ax_acc.plot(epochs_axis, eval_accs, marker="o", label="eval_acc(sample)")
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, alpha=0.2)
        ax_acc.legend()

        fig.tight_layout()
        if graph_out:
            fig.savefig(graph_out, dpi=150)
            _console().print(f"[cyan]Saved graph[/cyan]: {graph_out}")
        plt.show()
        plt.close(fig)

    _print_table(
        "Training Config",
        [
            ("dataset", dataset),
            ("model", model_name),
            ("image-size", f"{resize_to[0]}x{resize_to[1]}" if resize_to else "native"),
            ("batch-size", str(batch_size)),
            ("epochs", str(epochs)),
            ("max-steps/epoch", str(max_steps) if max_steps is not None else "full"),
            ("device", device_used),
            ("augment", "on" if augment else "off"),
            ("num-classes", str(num_classes)),
            ("elapsed", f"{elapsed:.2f}s"),
        ],
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Model management utilities (list, sanity-check) for JAX CNN examples"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List registered models and datasets")
    list_parser.add_argument(
        "--section",
        choices=("models", "datasets", "all"),
        default="all",
        help="What to list",
    )

    check_parser = subparsers.add_parser("check-model", help="Run a dummy forward pass")
    check_parser.add_argument(
        "--model",
        type=str.lower,
        choices=ModuleRegistry.list_models(),
        help="Model name registered in ModuleRegistry",
    )
    check_parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run the check on every registered model (ignores --model)",
    )
    check_parser.add_argument(
        "--num-classes",
        type=_positive_int,
        default=1000,
        help="Number of output classes to configure the model with",
    )
    check_parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=2,
        help="Batch size used for the dummy input",
    )
    check_parser.add_argument(
        "--image-size",
        type=_positive_int,
        nargs=2,
        metavar=("H", "W"),
        default=(224, 224),
        help="Spatial size (H W) for the dummy input",
    )
    check_parser.add_argument(
        "--channels",
        type=_positive_int,
        default=3,
        help="Channel count for the dummy input (3 for RGB, 1 for grayscale)",
    )
    check_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu", "tpu"),
        default="auto",
        help="Preferred device; set to tpu in Colab TPU runtimes",
    )
    check_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for parameter init and dropout RNG",
    )
    check_parser.add_argument(
        "--echo-config",
        action="store_true",
        help="Print a configuration table instead of a one-line success message",
    )

    train_parser = subparsers.add_parser("train", help="Run a minimal training sanity-check")
    train_parser.add_argument(
        "--dataset",
        type=str.lower,
        choices=DatasetRegistry.list_datasets(),
        required=True,
        help="Dataset name registered in DatasetRegistry",
    )
    train_parser.add_argument(
        "--model",
        type=str.lower,
        choices=ModuleRegistry.list_models(),
        required=True,
        help="Model name registered in ModuleRegistry",
    )
    train_parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory to download/load datasets",
    )
    train_parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=64,
        help="Batch size",
    )
    train_parser.add_argument(
        "--num-workers",
        type=_non_negative_int,
        default=4,
        help="Dataloader worker processes",
    )
    train_parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable data augmentation for training",
    )
    train_parser.add_argument(
        "--num-classes",
        type=_positive_int,
        default=None,
        help="Override number of output classes (defaults to dataset value)",
    )
    train_parser.add_argument(
        "--epochs",
        type=_positive_int,
        default=1,
        help="Number of training epochs",
    )
    train_parser.add_argument(
        "--learning-rate",
        type=_positive_float,
        default=1e-3,
        help="Learning rate for SGD",
    )
    train_parser.add_argument(
        "--max-steps",
        type=_nonzero_int,
        default=50,
        help="Limit training steps per epoch (use a negative value for a full pass)",
    )
    train_parser.add_argument(
        "--image-size",
        type=_positive_int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="Resize input images to H W (default: keep the dataset's output size)",
    )
    train_parser.add_argument(
        "--table",
        type=_parse_bool,
        nargs="?",
        const="true",
        default=False,
        help="Show epoch metrics in a table (true/false)",
    )
    train_parser.add_argument(
        "--graph",
        type=_parse_bool,
        nargs="?",
        const="true",
        default=False,
        help="Plot loss/accuracy graphs (true/false)",
    )
    train_parser.add_argument(
        "--graph-out",
        type=str,
        default="training_metrics.png",
        help="Path to save the graph when --graph is true",
    )
    train_parser.add_argument(
        "--checkpoint-out",
        type=str,
        default=None,
        help="Save a resumable checkpoint after each completed epoch",
    )
    train_parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Resume from a checkpoint; --epochs is the total target epoch count",
    )
    train_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu", "tpu"),
        default="auto",
        help="Preferred device; set to tpu in Colab TPU runtimes",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for initialization and dropout RNG",
    )

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "list":
        list_items(args.section)
        return

    if args.command == "check-model":
        if not args.all_models and not args.model:
            parser.error("No model specified. Provide --model or use --all-models.")

        target_models = ModuleRegistry.list_models() if args.all_models else [args.model]

        for name in target_models:
            run_model_check(
                model_name=name,
                num_classes=args.num_classes,
                batch_size=args.batch_size,
                image_size=tuple(args.image_size),
                channels=args.channels,
                device=args.device,
                seed=args.seed,
                echo_config=args.echo_config,
            )

    if args.command == "train":
        max_steps = args.max_steps if args.max_steps >= 0 else None
        train_model(
            dataset=args.dataset,
            model_name=args.model,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            augment=not args.no_augment,
            num_classes_override=args.num_classes,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_steps=max_steps,
            resize_to=tuple(args.image_size) if args.image_size else None,
            device=args.device,
            seed=args.seed,
            show_table=args.table,
            show_graph=args.graph,
            graph_out=args.graph_out if args.graph else None,
            checkpoint_out=args.checkpoint_out,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
