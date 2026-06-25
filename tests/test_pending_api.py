"""Pending public-API symbols raise a clear ImportError on use.

Several HyperWave APIs (wavelet reconstruction, normalising-flow proposals, fast
jumps) ship in some builds and not others. Their names stay importable, but when
the backing source is absent each must be a ``hyperwave._pending._Pending``
sentinel that raises ``ImportError`` when actually used -- not ``None``, which
would surface as a confusing ``TypeError: 'NoneType' object is not callable``.

Each case is skipped when its backing module *is* shipped, so the suite stays
green in a full build where the symbols are real.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

import hyperwave
from hyperwave._pending import _Pending


def _shipped(module_name):
    """True if an optional backing module is present (symbol is the real thing)."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


# (module exposing the attr, attribute, backing module that ships it)
PENDING = [
    # wavelet reconstruction (waveforms)
    ("hyperwave.detectors.waveforms", "WaveletTemplate", "hyperwave.detectors.waveforms.wavelets"),
    (
        "hyperwave.detectors.waveforms",
        "WAVELET_PARAMETERS",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    (
        "hyperwave.detectors.waveforms",
        "EXTRINSIC_PARAMETERS",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    ("hyperwave.detectors.waveforms", "morlet_gabor_fd", "hyperwave.detectors.waveforms.wavelets"),
    (
        "hyperwave.detectors.waveforms",
        "amplitude_from_snr",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    (
        "hyperwave.detectors.waveforms",
        "snr_from_amplitude",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    (
        "hyperwave.detectors.waveforms",
        "ellipticity_from_ecc",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    (
        "hyperwave.detectors.waveforms",
        "network_optimal_snr",
        "hyperwave.detectors.waveforms.wavelets",
    ),
    # inference: wavelet proposals
    ("hyperwave.inference", "DataInformedMarginal", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "MatchedFilterBirth", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "WaveletFisherMove", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "WaveletHalfCycleMove", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "WaveletSkyRingMove", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "build_flow_proposal", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "build_guided_birth", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "build_mf_birth", "hyperwave.inference.wavelet_proposals"),
    ("hyperwave.inference", "guided_initial_wavelets", "hyperwave.inference.wavelet_proposals"),
    # inference: fast jumps
    ("hyperwave.inference", "FastJumpInference", "hyperwave.inference.fastjumps"),
    ("hyperwave.inference", "FastJumpModel", "hyperwave.inference.fastjumps"),
    ("hyperwave.inference", "FastJumpResult", "hyperwave.inference.fastjumps"),
    ("hyperwave.inference", "PocoFastJumps", "hyperwave.inference.fastjumps"),
    # inference: flow proposals
    ("hyperwave.inference", "AdaptiveFlowProposal", "hyperwave.inference.flow_proposals"),
    ("hyperwave.inference", "ContextAwareBirthRJMove", "hyperwave.inference.flow_proposals"),
    ("hyperwave.inference", "FlowFitReport", "hyperwave.inference.flow_proposals"),
    ("hyperwave.inference", "FlowTrainingCallback", "hyperwave.inference.flow_proposals"),
    ("hyperwave.inference", "make_flow_distribution_move", "hyperwave.inference.flow_proposals"),
    ("hyperwave.inference", "make_flow_rj_move", "hyperwave.inference.flow_proposals"),
    # inference: wavelet priors
    ("hyperwave.inference", "CosinePrior", "hyperwave.inference.wavelet_priors"),
    ("hyperwave.inference", "SNRPrior", "hyperwave.inference.wavelet_priors"),
    ("hyperwave.inference", "build_wavelet_priors", "hyperwave.inference.wavelet_priors"),
    # plots
    ("hyperwave.plots", "wavelet_reconstruction", "hyperwave.plots.wavelet_reconstruction"),
]


@pytest.mark.parametrize("module_name, attr, backing", PENDING)
def test_pending_symbol(module_name, attr, backing):
    if _shipped(backing):
        pytest.skip(f"{backing} is shipped; {attr} is the real symbol, not pending")
    mod = importlib.import_module(module_name)
    obj = getattr(mod, attr)
    assert isinstance(obj, _Pending), f"{module_name}.{attr} is {obj!r}, expected _Pending"
    assert obj is not None
    assert bool(obj) is False
    with pytest.raises(ImportError, match="not available in this build"):
        obj()
    if attr in hyperwave.__all__:
        assert getattr(hyperwave, attr) is obj, f"{attr} not re-exported at top level"


def test_pending_constant_is_not_iterable():
    if _shipped("hyperwave.detectors.waveforms.wavelets"):
        pytest.skip("wavelets shipped")
    from hyperwave.detectors.waveforms import WAVELET_PARAMETERS

    with pytest.raises(ImportError, match="not available in this build"):
        list(WAVELET_PARAMETERS)


def test_pending_module_attribute_access_raises():
    if _shipped("hyperwave.plots.wavelet_reconstruction"):
        pytest.skip("wavelet_reconstruction shipped")
    import hyperwave.plots as plots

    wr = plots.wavelet_reconstruction
    assert isinstance(wr, _Pending)
    with pytest.raises(ImportError, match="not available in this build"):
        wr.plot_wavelet()


def test_flow_backend_probe_returns_false_when_unshipped():
    # flow_backend_available is a graceful probe, not a pending feature.
    if _shipped("hyperwave.inference.flow_proposals"):
        pytest.skip("flow_proposals shipped")
    assert callable(hyperwave.flow_backend_available)
    assert hyperwave.flow_backend_available() is False


def test_pending_repr_names_symbol():
    if _shipped("hyperwave.detectors.waveforms.wavelets"):
        pytest.skip("wavelets shipped")
    assert "WaveletTemplate" in repr(hyperwave.WaveletTemplate)
