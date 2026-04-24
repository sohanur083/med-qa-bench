"""med-qa-bench — unified benchmark suite for medical LLMs."""
from .core import Benchmark, BenchmarkResult, load_dataset, register_dataset
from . import metrics

__version__ = "0.1.0"
__all__ = ["Benchmark", "BenchmarkResult", "load_dataset", "register_dataset", "metrics"]
