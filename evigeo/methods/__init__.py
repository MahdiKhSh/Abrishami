from evigeo.methods.evidential_reliability import (
    EADRReliabilityModule,
    compute_dirichlet_evidential_loss,
    compute_dual_stream_jsd_agreement,
)
from evigeo.methods.feature_distillation import HighResFeatureDistillation
from evigeo.methods.geometric_consistency import PatchGeometricConsistency
from evigeo.methods.grad_harmonizer import TerminalHeadGradHarmonizer
from evigeo.methods.prototype_reliability import (
    DualSpacePrototypeReliability,
    compute_morphological_boundary,
)
from evigeo.methods.structure_mix import StructureGroundedMix
from evigeo.methods.temporal_anchor import SlowEMATemporalAnchor

__all__ = [
    "EADRReliabilityModule",
    "compute_dirichlet_evidential_loss",
    "compute_dual_stream_jsd_agreement",
    "PatchGeometricConsistency",
    "TerminalHeadGradHarmonizer",
    "SlowEMATemporalAnchor",
    "DualSpacePrototypeReliability",
    "compute_morphological_boundary",
    "StructureGroundedMix",
    "HighResFeatureDistillation",
]
