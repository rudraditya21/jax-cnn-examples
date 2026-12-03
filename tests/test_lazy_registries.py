import subprocess
import sys


def test_listing_registries_does_not_import_ml_frameworks():
    script = """
import sys
import main
from datasets.registry import DatasetRegistry
from models.registry import ModuleRegistry

assert ModuleRegistry.list_models()
assert DatasetRegistry.list_datasets()
assert not any(
    name == package or name.startswith(package + ".")
    for name in sys.modules
    for package in ("jax", "torch", "torchvision")
)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
