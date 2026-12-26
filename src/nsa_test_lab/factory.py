"""Registry of every detector, with its family and source.

``fidelity`` states how each class relates to its source:

``core``
    The central published mechanism is implemented from the paper. Stopping
    rules, budgets and scoring are adapted to a common estimator interface,
    and the class docstring lists what differs.
``interpretation``
    Only an abstract or a secondary description was used, or the class has
    not been brought in line with the full paper. The class implements the
    idea, and the details are ours.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from . import models as _models
from .models.base import BaseDetector

__all__ = ["MODEL_CLASSES", "MODEL_INFO", "ModelInfo", "build_model",
           "model_info", "model_names", "parameter_names"]


@dataclass(frozen=True)
class ModelInfo:
    """Description of one detector class."""

    name: str
    family: str
    summary: str
    doi: str
    fidelity: str
    semi_supervised: bool = False
    online: bool = False

    @property
    def model_class(self) -> type[BaseDetector]:
        return getattr(_models, self.name)


_CORE, _IDEA = "core", "interpretation"

_REGISTRY = [
    # name, family, summary, doi, fidelity
    ("BinaryNSA", "binary", "Random strings censored by Hamming, r-contiguous or r-chunk matching", "10.1109/RISP.1994.296580", _CORE),
    ("RChunkNSA", "binary", "Complete r-chunk detector set with feature permutations", "", _CORE),
    ("RNSA", "real-valued", "Equal-radius detectors that migrate and age", "10.1023/A:1026195112518", _CORE),
    ("RRNSA", "real-valued", "Monte Carlo detector count, then simulated annealing", "10.1007/978-3-540-45192-1_25", _CORE),
    ("MatrixNSA", "real-valued", "Detectors that test a ring of matching values", "10.1109/CEC.2008.4630915", _CORE),
    ("VDetector", "variable-radius", "Variable radii with a statistical coverage test", "10.1016/j.ins.2008.12.015", _CORE),
    ("BoundaryVDetector", "variable-radius", "V-detector that treats edge self samples collectively", "", _IDEA),
    ("IVRNSA", "variable-radius", "Skips tolerance checks for covered candidates", "", _IDEA),
    ("BIORVNSA", "variable-radius", "Self-edge inhibition and detector self-inhibition", "10.1016/j.asoc.2015.03.031", _IDEA),
    ("RENNSA", "variable-radius", "Limits pairwise detector overlap", "10.1109/TIM.2020.3031166", _IDEA),
    ("GridNSA", "grid", "Empty grid cells as detectors", "10.1109/TAI.2021.3114661", _CORE),
    ("GFRNSA", "grid", "Grid file: candidates shared out over adaptive cells", "10.1016/j.knosys.2013.10.018", _IDEA),
    ("GBRNSA", "grid", "Ordered candidate filtering and removal of contained detectors", "10.1155/2013/268639", _CORE),
    ("NSSAC", "grid", "Boxes from repeated splitting, sized by the data", "10.1109/INISTA.2011.5946064", _CORE),
    ("FBNSA", "boundary", "Closed layer of cells around self, constant or variable size", "10.1016/j.asoc.2015.08.011", _CORE),
    ("VORNSA", "boundary", "Detectors at Voronoi vertices of the self set", "10.1155/2017/3956415", _CORE),
    ("ANSA", "adaptive", "Self radii and detectors that follow confirmed samples", "10.1016/j.pnsc.2008.06.008", _CORE),
    ("AINSA", "adaptive", "Antigens regulate the self radius and the cloning of detectors", "10.1109/ICCIA49625.2020.00041", _CORE),
    ("ORNSA", "robust", "Splits off self outliers and adds suppressor detectors", "10.4304/jcp.5.9.1348-1355", _CORE),
    ("FtNSA", "robust", "Further training adds self detectors", "10.1016/j.knosys.2012.01.004", _CORE),
    ("CBNSA", "clustering", "Tolerance against hierarchical self clusters", "", _CORE),
    ("HCRNSA", "clustering", "Coarse-to-fine sampling around self clusters", "10.2991/ijcis.2011.4.4.1", _CORE),
    ("PRR2NSA", "clustering", "Dual selection: APC envelopes plus T-cell detectors", "10.4304/jcp.8.8.1951-1959", _CORE),
    ("CNSA", "clustering", "Self clusters with fruit fly optimisation", "10.1007/s12652-017-0621-2", _IDEA),
    ("DENSA", "density", "Gaussian-mixture self region, dynamic detector count", "10.1016/j.engappai.2016.08.014", _IDEA),
    ("AntigenNSA", "density", "Detectors inside populated subspaces, suppressed by angle", "10.1016/j.asoc.2017.09.005", _CORE),
    ("OptimizedNSA", "optimization", "Re-heating simulated annealing", "10.1016/j.proeng.2011.11.2496", _CORE),
    ("EvoSeedRNSA", "optimization", "Evolves the random seeds of the detector set", "10.1016/j.asoc.2014.01.025", _CORE),
    ("NSADE", "optimization", "Differential evolution with a LOF objective", "10.1016/j.engappai.2013.12.001", _IDEA),
    ("NSAPSO", "optimization", "Particle swarm with ring neighbourhoods", "10.1016/j.asoc.2014.05.002", _IDEA),
    ("GANSA", "optimization", "Genetic algorithm over detector positions", "10.1109/SMCALS.2006.250704", _IDEA),
    ("ClonalNSA", "optimization", "Clonal selection with receptor editing", "10.1109/ICSMC.2006.385120", _IDEA),
    ("IORNSA", "optimization", "Immune optimisation in layers from far to near", "10.1007/s10489-014-0599-9", _IDEA),
    ("ODNSA", "optimization", "Self radii from affinity density, contained self samples removed", "10.1109/ICSPIS48872.2019.9066040", _CORE),
    ("ChaoticNSA", "optimization", "Chaotic candidate generation and local search", "10.1016/j.eswa.2010.01.011", _IDEA),
    ("HNSAIDSA", "hybrid", "Detectors from self and from known attacks", "10.4018/IJISP.2014100101", _IDEA),
    ("NSAII", "hybrid", "Equal-radius self and non-self detectors that vote", "10.1109/TAI.2021.3114661", _IDEA),
    ("NSNAD", "hybrid", "V-detector on a relevant feature subset", "10.1007/s00521-019-04396-2", _IDEA),
    ("OALFBNSA", "online", "Boundary-fixed NSA with online learning", "10.1016/j.engappai.2015.12.014", _IDEA),
    ("OALIDetector", "online", "Boundary self samples with position information", "10.1016/j.neucom.2014.08.022", _CORE),
    ("MNSA", "ensemble", "Negative set confirmed by a silent positive set", "10.1109/IDAACS.2017.8095140", _CORE),
    ("MultiShapeNSA", "shape", "Spheres, boxes and ellipsoids", "10.1109/FOCI.2007.371503", _IDEA),
    ("FuzzyNSA", "shape", "Readable fuzzy rules", "10.1109/FUZZ.2003.1206605", _IDEA),
]

#: Metadata for every detector, keyed by class name.
MODEL_INFO: dict[str, ModelInfo] = {
    row[0]: ModelInfo(
        *row,
        semi_supervised=getattr(_models, row[0])._uses_labels,
        online=hasattr(getattr(_models, row[0]), "partial_fit"),
    )
    for row in _REGISTRY
}

#: Detector classes keyed by class name.
MODEL_CLASSES: dict[str, type[BaseDetector]] = {
    name: info.model_class for name, info in MODEL_INFO.items()
}


def model_names() -> list[str]:
    """Return the names of all detectors."""
    return list(MODEL_INFO)


def model_info(name: str) -> ModelInfo:
    """Return the description of one detector."""
    try:
        return MODEL_INFO[name]
    except KeyError:
        raise ValueError(f"Unknown NSA model: {name!r}. Available: "
                         f"{', '.join(MODEL_INFO)}") from None


def parameter_names(name: str) -> list[str]:
    """Return the constructor parameters of a detector."""
    signature = inspect.signature(model_info(name).model_class.__init__)
    return [p for p in signature.parameters if p != "self"]


def build_model(name: str, **params: Any) -> BaseDetector:
    """Create a detector by name.

    Parameters that other detectors accept but this one does not are ignored,
    so one settings dictionary can be reused across detectors. A parameter no
    detector accepts raises ``TypeError``, which catches typos.
    """
    accepted = set(parameter_names(name))
    known = {p for other in MODEL_INFO for p in parameter_names(other)}
    unknown = set(params) - known
    if unknown:
        raise TypeError("No NSA detector accepts: "
                        + ", ".join(sorted(unknown)))
    return model_info(name).model_class(
        **{k: v for k, v in params.items() if k in accepted})
