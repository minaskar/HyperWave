"""Inference helpers for HyperWave."""

from .._pending import _Pending
from .convergence import WaveletConvergenceStopping
from .priors import calibration_node_priors
from .sampling import DataInference, LVKinference

# Optional submodules — re-exported only if their source files are present.
# (wavelet_proposals, fastjumps, flow_proposals, wavelet_priors are pending upload.)
try:
    from .wavelet_proposals import (
        DataInformedMarginal,
        MatchedFilterBirth,
        WaveletFisherMove,
        WaveletHalfCycleMove,
        WaveletSkyRingMove,
        build_flow_proposal,
        build_guided_birth,
        build_mf_birth,
        guided_initial_wavelets,
    )
except ImportError:
    _wp_hint = "inference.wavelet_proposals is not shipped in this build"
    DataInformedMarginal = _Pending("DataInformedMarginal", _wp_hint)
    MatchedFilterBirth = _Pending("MatchedFilterBirth", _wp_hint)
    WaveletFisherMove = _Pending("WaveletFisherMove", _wp_hint)
    WaveletHalfCycleMove = _Pending("WaveletHalfCycleMove", _wp_hint)
    WaveletSkyRingMove = _Pending("WaveletSkyRingMove", _wp_hint)
    build_flow_proposal = _Pending("build_flow_proposal", _wp_hint)
    build_guided_birth = _Pending("build_guided_birth", _wp_hint)
    build_mf_birth = _Pending("build_mf_birth", _wp_hint)
    guided_initial_wavelets = _Pending("guided_initial_wavelets", _wp_hint)

try:
    from .fastjumps import FastJumpInference, FastJumpModel, FastJumpResult, PocoFastJumps
except ImportError:
    _fj_hint = "inference.fastjumps is not shipped in this build"
    FastJumpInference = _Pending("FastJumpInference", _fj_hint)
    FastJumpModel = _Pending("FastJumpModel", _fj_hint)
    FastJumpResult = _Pending("FastJumpResult", _fj_hint)
    PocoFastJumps = _Pending("PocoFastJumps", _fj_hint)

try:
    from .flow_proposals import (
        AdaptiveFlowProposal,
        ContextAwareBirthRJMove,
        FlowFitReport,
        FlowTrainingCallback,
        flow_backend_available,
        make_flow_distribution_move,
        make_flow_rj_move,
    )
except ImportError:
    _fl_hint = "inference.flow_proposals is not shipped in this build"
    AdaptiveFlowProposal = _Pending("AdaptiveFlowProposal", _fl_hint)
    ContextAwareBirthRJMove = _Pending("ContextAwareBirthRJMove", _fl_hint)
    FlowFitReport = _Pending("FlowFitReport", _fl_hint)
    FlowTrainingCallback = _Pending("FlowTrainingCallback", _fl_hint)
    make_flow_distribution_move = _Pending("make_flow_distribution_move", _fl_hint)
    make_flow_rj_move = _Pending("make_flow_rj_move", _fl_hint)

    def flow_backend_available():
        return False


try:
    from .wavelet_priors import CosinePrior, SNRPrior, build_wavelet_priors
except ImportError:
    _wpri_hint = "inference.wavelet_priors is not shipped in this build"
    CosinePrior = _Pending("CosinePrior", _wpri_hint)
    SNRPrior = _Pending("SNRPrior", _wpri_hint)
    build_wavelet_priors = _Pending("build_wavelet_priors", _wpri_hint)

InferenceRunner = LVKinference

__all__ = [
    "LVKinference",
    "InferenceRunner",
    "DataInference",
    "calibration_node_priors",
    "FastJumpInference",
    "FastJumpModel",
    "FastJumpResult",
    "PocoFastJumps",
    "AdaptiveFlowProposal",
    "ContextAwareBirthRJMove",
    "FlowFitReport",
    "FlowTrainingCallback",
    "flow_backend_available",
    "make_flow_distribution_move",
    "make_flow_rj_move",
    # wavelet reconstruction
    "build_wavelet_priors",
    "SNRPrior",
    "CosinePrior",
    "WaveletConvergenceStopping",
    "build_guided_birth",
    "build_mf_birth",
    "WaveletFisherMove",
    "WaveletHalfCycleMove",
    "WaveletSkyRingMove",
    "build_flow_proposal",
    "guided_initial_wavelets",
    "DataInformedMarginal",
    "MatchedFilterBirth",
]
