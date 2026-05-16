"""Data subpackage: synthetic dataset generation and dataset loaders."""

from advpriv.data.loaders import load_dataset
from advpriv.data.synthetic import generate_dataset

__all__ = ["load_dataset", "generate_dataset"]
