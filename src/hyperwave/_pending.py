"""Sentinel for public names whose backing source is not yet shipped.

HyperWave advertises several APIs (wavelet reconstruction, normalising-flow
proposals, fast jumps, ...) whose implementation modules are not part of every
build. Rather than exporting them as ``None`` -- which surfaces as a confusing
``TypeError: 'NoneType' object is not callable`` the first time a user tries to
use one -- the package ``__init__`` files substitute a :class:`_Pending`
instance. ``import hyperwave`` keeps succeeding; actually *using* the name --
calling it, iterating it, indexing it, or reading an attribute off it -- raises
a clear :class:`ImportError` pointing at the missing module.

``bool(_Pending(...))`` is ``False`` so existing truthiness guards (``if x:``)
behave as if the name were absent. ``is None`` checks deliberately do *not*
match: the name is present in the namespace, just unimplemented.
"""

from __future__ import annotations


class _Pending:
    """Placeholder for a not-yet-shipped public symbol.

    Instances are callable, iterable, indexable, and attribute-accessible only
    in the sense that each of those operations raises :class:`ImportError` with
    an explanatory message. Introspection (``repr``, ``bool``, ``dir``,
    pickling protocol probes) keeps working via the default ``object`` hooks.
    """

    def __init__(self, name, hint=""):
        self._name = name
        self._hint = hint

    def _raise(self):
        hint = f" — {self._hint}" if self._hint else ""
        raise ImportError(
            f"{self._name!r} is not available in this build of hyperwave{hint}; "
            f"its backing source has not been shipped yet."
        )

    # -- use sites: surface a clear ImportError --------------------------
    def __call__(self, *args, **kwargs):
        self._raise()

    def __getattr__(self, item):
        # Only invoked for attributes not found through normal lookup. Let
        # dunder probes (pickle/copy/repr protocol discovery) fall through to
        # AttributeError so introspection keeps working; anything else is a
        # real use site and gets the explanatory ImportError.
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        self._raise()

    def __iter__(self):
        self._raise()

    def __len__(self):
        self._raise()

    def __getitem__(self, item):
        self._raise()

    def __contains__(self, item):
        self._raise()

    # -- introspection / truthiness --------------------------------------
    def __bool__(self):
        return False

    def __repr__(self):
        return f"<pending {self._name!r}>"


__all__ = ["_Pending"]
