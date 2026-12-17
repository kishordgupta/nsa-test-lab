"""Shared helpers: geometry, optimisation, data generation and evaluation."""

from .data import evaluate, generate_data
from .space import SelfSpace, estimate_coverage

__all__ = ["SelfSpace", "estimate_coverage", "evaluate", "generate_data"]
