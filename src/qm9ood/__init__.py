"""QM9 out-of-distribution benchmark: splits, RDKit baselines, metrics."""

# PyG QM9 target columns (after PyG's reordering and unit conversion; all in eV).
TARGETS = {"homo": 2, "lumo": 3, "gap": 4}

__version__ = "0.1.0"
