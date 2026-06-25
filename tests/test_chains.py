"""Regression tests for Eryn chain NaN-cleaning (``get_clean_chain``).

The old per-column NaN mask sized ``samples_in`` from column 0 and then filled
each column with ``givenparam[~isnan(givenparam)]`` -- a per-column mask. When
NaNs were uneven across parameters the columns had different lengths and either
raised ``ValueError`` or silently misaligned samples. The fix uses one shared
valid-row mask across all dimensions (see :func:`clean_eryn_chain`).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

try:
    from hyperwave.inference.chains import clean_eryn_chain
except ImportError:
    # The package __init__ pulls the heavy GW stack (lal/gwpy/eryn/bilby); load
    # the pure-NumPy helper directly so this regression test runs anywhere.
    _path = Path(__file__).resolve().parents[1] / "src" / "hyperwave" / "inference" / "chains.py"
    _spec = importlib.util.spec_from_file_location("_hw_chains", _path)
    assert _spec is not None
    _mod = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_mod)
    clean_eryn_chain = _mod.clean_eryn_chain


def _chain(nsteps, ntemps, nwalkers, nmodels, ndim, rng):
    return rng.standard_normal((nsteps, ntemps, nwalkers, nmodels, ndim))


def test_no_nans_returns_all_rows_unchanged():
    rng = np.random.default_rng(0)
    coords = _chain(10, 1, 4, 1, 3, rng)
    out = clean_eryn_chain(coords, ndim=3)
    assert out.shape == (40, 3)
    np.testing.assert_array_equal(out, coords[:, 0, :, :, :].reshape(-1, 3))


def test_whole_walker_nans_dropped():
    rng = np.random.default_rng(1)
    coords = _chain(10, 1, 4, 1, 3, rng)
    flat = coords[:, 0, :, :, :].reshape(-1, 3)
    flat[[2, 7, 33]] = np.nan
    coords = flat.reshape(10, 1, 4, 1, 3)
    out = clean_eryn_chain(coords, ndim=3)
    assert out.shape == (37, 3)
    assert not np.isnan(out).any()
    expected = flat[~np.isnan(flat).any(axis=1)]
    np.testing.assert_array_equal(out, expected)


def test_per_dimension_nans_do_not_misalign():
    # The bug case: NaN in only one dimension for some rows. The old code would
    # produce columns of unequal length (ValueError on assignment) or misalign.
    rng = np.random.default_rng(2)
    coords = _chain(8, 1, 3, 1, 4, rng)
    flat = coords[:, 0, :, :, :].reshape(-1, 4)
    flat[1, 0] = np.nan
    flat[5, 2] = np.nan
    flat[9, 3] = np.nan
    coords = flat.reshape(8, 1, 3, 1, 4)
    out = clean_eryn_chain(coords, ndim=4)
    assert out.shape == (21, 4)
    assert not np.isnan(out).any()
    expected = flat[~np.isnan(flat).any(axis=1)]
    np.testing.assert_array_equal(out, expected)


def test_old_per_column_mask_would_misalign():
    """Document the regression: a per-column mask yields unequal column lengths."""
    flat = np.array(
        [
            [1.0, 1.0, 1.0],
            [np.nan, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ]
    )
    per_col = [flat[~np.isnan(flat[:, d]), d] for d in range(flat.shape[1])]
    assert [len(c) for c in per_col] == [2, 3, 3]  # col 0 shorter -> mismatch
    out = flat[~np.isnan(flat).any(axis=1)]
    assert out.shape == (2, 3) and not np.isnan(out).any()


def test_temperature_selection():
    rng = np.random.default_rng(3)
    coords = rng.standard_normal((6, 3, 2, 1, 2))
    np.testing.assert_array_equal(
        clean_eryn_chain(coords, ndim=2, temp=0), coords[:, 0, :, :, :].reshape(-1, 2)
    )
    np.testing.assert_array_equal(
        clean_eryn_chain(coords, ndim=2, temp=2), coords[:, 2, :, :, :].reshape(-1, 2)
    )


def test_get_clean_chain_method_delegates():
    # The shared mixin method must delegate to clean_eryn_chain. Importing it
    # needs the full GW stack, so skip when hyperwave cannot be imported.
    pytest.importorskip("hyperwave")
    from hyperwave.inference.sampling import _ErynSamplesMixin

    rng = np.random.default_rng(5)
    coords = rng.standard_normal((6, 1, 2, 1, 3))
    coords[1, 0, 0, 0, 0] = np.nan
    out = _ErynSamplesMixin().get_clean_chain(coords, ndim=3)
    assert out.shape == (11, 3)
    assert not np.isnan(out).any()
