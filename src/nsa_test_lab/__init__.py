"""Negative selection algorithms for anomaly detection, with a PyOD-style API.

>>> from nsa_test_lab import VDetector
>>> from nsa_test_lab.utils import generate_data
>>> X_train, X_test, y_test = generate_data(random_state=0)
>>> model = VDetector(random_state=0).fit(X_train)
>>> scores = model.decision_function(X_test)
"""

from .factory import build_model, model_info, model_names
from .models import (
    AINSA,
    ANSA,
    BIORVNSA,
    CBNSA,
    CNSA,
    DENSA,
    FBNSA,
    GANSA,
    GBRNSA,
    GFRNSA,
    HCRNSA,
    HNSAIDSA,
    IORNSA,
    IVRNSA,
    MNSA,
    NSADE,
    NSAII,
    NSAPSO,
    NSNAD,
    NSSAC,
    OALFBNSA,
    ODNSA,
    ORNSA,
    PRR2NSA,
    RENNSA,
    RNSA,
    RRNSA,
    VORNSA,
    AntigenNSA,
    BaseDetector,
    BinaryNSA,
    BoundaryVDetector,
    ChaoticNSA,
    ClonalNSA,
    EvoSeedRNSA,
    FtNSA,
    FuzzyNSA,
    GridNSA,
    MatrixNSA,
    MultiShapeNSA,
    OALIDetector,
    OptimizedNSA,
    RChunkNSA,
    VDetector,
)
from .version import __version__

__all__ = [
    "BaseDetector",
    "AINSA",
    "ANSA",
    "AntigenNSA",
    "BIORVNSA",
    "BinaryNSA",
    "BoundaryVDetector",
    "CBNSA",
    "CNSA",
    "ChaoticNSA",
    "ClonalNSA",
    "DENSA",
    "EvoSeedRNSA",
    "FBNSA",
    "FtNSA",
    "FuzzyNSA",
    "GANSA",
    "GBRNSA",
    "GFRNSA",
    "GridNSA",
    "HCRNSA",
    "HNSAIDSA",
    "IORNSA",
    "IVRNSA",
    "MNSA",
    "MatrixNSA",
    "MultiShapeNSA",
    "NSADE",
    "NSAII",
    "NSAPSO",
    "NSNAD",
    "NSSAC",
    "OALFBNSA",
    "OALIDetector",
    "ODNSA",
    "ORNSA",
    "OptimizedNSA",
    "PRR2NSA",
    "RChunkNSA",
    "RENNSA",
    "RNSA",
    "RRNSA",
    "VDetector",
    "VORNSA",
    "__version__",
    "build_model",
    "model_info",
    "model_names",
]


def __getattr__(name):
    # Names from 0.x that no longer exist as such.
    if name == "DENSElectionNSA":
        import warnings

        warnings.warn("DENSElectionNSA was renamed to DENSA and will be "
                      "removed in 2.0", FutureWarning, stacklevel=2)
        return DENSA
    if name == "NegativeSelection":
        raise AttributeError(
            "NegativeSelection(variant=...) was removed in 1.0. Import the "
            "detector class, or use nsa_test_lab.build_model(name, ...)")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
