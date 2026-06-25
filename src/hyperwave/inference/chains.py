"""Pure-NumPy chain cleaning for Eryn / pocoMC runs.

Kept separate from :mod:`hyperwave.inference.sampling` (which imports the heavy
``eryn`` / ``bilby`` / ``pocomc`` stack) so the cleaning helper -- and its
tests -- depend only on NumPy.
"""

from __future__ import annotations

import numpy as np

__all__ = ["clean_eryn_chain"]


def clean_eryn_chain(coords, ndim, temp=0):
    """Flatten an Eryn chain and drop rows that contain any ``NaN``.

    Eryn writes whole-walker ``NaN`` rows (rejected / initial padding) across
    *every* parameter, but the cleaning must not rely on that. An earlier
    version sized the output from column 0 and then filled each column with
    ``givenparam[~isnan(givenparam)]`` -- a per-column mask. When NaNs are
    uneven across parameters the columns end up with different lengths and
    either raise ``ValueError`` on assignment or, worse, silently misalign
    samples across parameters.

    A single shared valid-row mask (``any`` NaN across the parameter axis) is
    applied to every dimension, so the returned columns are guaranteed to share
    one length and to be free of ``NaN``.

    Parameters
    ----------
    coords : array_like
        Eryn chain as returned by ``backend.get_chain(...)["model_0"]``, shaped
        ``(nsteps, ntemps, nwalkers, nmodels, ndim)``.
    ndim : int
        Number of sampled parameters per walker.
    temp : int, default 0
        Temperature index to extract.

    Returns
    -------
    numpy.ndarray, shape (n_valid, ndim)
        The flattened, NaN-free chain. Row order is C-contiguous over
        ``(nsteps, nwalkers, nmodels)``; column ``d`` matches
        ``coords[:, temp, :, :, d].flatten()``.
    """
    flat = np.asarray(coords)[:, temp, :, :, :].reshape(-1, ndim)
    valid = ~np.isnan(flat).any(axis=1)
    return flat[valid]
