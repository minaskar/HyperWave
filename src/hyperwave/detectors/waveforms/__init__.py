"""Batched frequency-domain CBC waveform generation.

* :class:`Template` - CBC parameter adapter + detector projection (talk to this).
* :class:`WaveformBackend` - backend interface.
* :class:`LALWaveform` - default, direct-lalsimulation, bit-exact vs bilby.
* :class:`ML4GWWaveform` - optional Torch/ml4gw batched backend (experimental).
* :class:`WaveletTemplate` - Morlet-Gabor wavelet signal model (waveform-agnostic).
"""

from __future__ import annotations

from ..._pending import _Pending
from .base import WaveformBackend, normalize_intrinsic_batch
from .lal_backend import LALWaveform
from .template import DEFAULT_BBH_PARAMETERS, Template, component_masses

try:
    from .wavelets import (
        EXTRINSIC_PARAMETERS,
        WAVELET_PARAMETERS,
        WaveletTemplate,
        amplitude_from_snr,
        ellipticity_from_ecc,
        morlet_gabor_fd,
        network_optimal_snr,
        snr_from_amplitude,
    )
except ImportError:
    _wavelet_hint = "the 'wavelets' submodule is not shipped in this build"
    EXTRINSIC_PARAMETERS = _Pending("EXTRINSIC_PARAMETERS", _wavelet_hint)
    WAVELET_PARAMETERS = _Pending("WAVELET_PARAMETERS", _wavelet_hint)
    WaveletTemplate = _Pending("WaveletTemplate", _wavelet_hint)
    amplitude_from_snr = _Pending("amplitude_from_snr", _wavelet_hint)
    ellipticity_from_ecc = _Pending("ellipticity_from_ecc", _wavelet_hint)
    morlet_gabor_fd = _Pending("morlet_gabor_fd", _wavelet_hint)
    network_optimal_snr = _Pending("network_optimal_snr", _wavelet_hint)
    snr_from_amplitude = _Pending("snr_from_amplitude", _wavelet_hint)

__all__ = [
    "Template",
    "WaveformBackend",
    "LALWaveform",
    "DEFAULT_BBH_PARAMETERS",
    "component_masses",
    "normalize_intrinsic_batch",
    "ML4GWWaveform",
    # wavelets
    "WaveletTemplate",
    "morlet_gabor_fd",
    "amplitude_from_snr",
    "snr_from_amplitude",
    "ellipticity_from_ecc",
    "network_optimal_snr",
    "WAVELET_PARAMETERS",
    "EXTRINSIC_PARAMETERS",
]


def __getattr__(name):
    # Lazy import so the optional ml4gw/torch deps are only needed on use.
    if name == "ML4GWWaveform":
        from .ml4gw_backend import ML4GWWaveform

        return ML4GWWaveform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
