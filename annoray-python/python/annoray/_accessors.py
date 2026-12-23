"""Custom namespaces (``da.myaccessor.method()``), registered as in xarray.

The decorators are ``register_dataarray_accessor`` and ``register_dataset_accessor``.
An accessor is created on first access and cached for the lifetime of the object.
A name that is already an attribute of the class is registered with a warning, and the
built-in attribute keeps precedence.
On a Dataset, a registered accessor takes precedence over a variable of the same name in
attribute access."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Callable
from typing import Any

_REGISTRY: dict[str, dict[str, type]] = {"DataArray": {}, "Dataset": {}}
_CACHE: dict[int, dict[str, Any]] = {}


class AccessorRegistrationWarning(Warning):
    """A warning that a registered accessor name is already an attribute of the class."""


def _register(kind: str, cls: type, name: str) -> Callable[[type], type]:
    def decorator(accessor: type) -> type:
        if hasattr(cls, name):
            warnings.warn(
                f"registration of accessor {accessor!r} under name {name!r} for type {cls!r} "
                "is overriding a preexisting attribute with the same name.",
                AccessorRegistrationWarning,
                stacklevel=2,
            )
        _REGISTRY[kind][name] = accessor
        return accessor

    return decorator


def register_dataarray_accessor(name: str) -> Callable[[type], type]:
    """Register a custom accessor on DataArray objects.

    After ``@register_dataarray_accessor("geo")``, ``da.geo`` returns an instance of the
    decorated class, created with the array."""
    from annoray._annoray import DataArray

    return _register("DataArray", DataArray, name)


def register_dataset_accessor(name: str) -> Callable[[type], type]:
    """Register a custom accessor on Dataset objects, as ``register_dataarray_accessor`` does."""
    from annoray._annoray import Dataset

    return _register("Dataset", Dataset, name)


def lookup(obj: Any, kind: str, name: str) -> Any:
    """Return the accessor ``name`` of ``obj``, created once per object, or ``None``."""
    accessor = _REGISTRY[kind].get(name)
    if accessor is None:
        return None
    key = id(obj)
    cached = _CACHE.get(key)
    if cached is None:
        cached = _CACHE[key] = {}
        weakref.finalize(obj, _CACHE.pop, key, None)
    if name not in cached:
        try:
            cached[name] = accessor(obj)
        except AttributeError as e:
            # As xarray: an AttributeError inside __init__ would be read as a missing attribute.
            raise RuntimeError(f"error initializing {name!r} accessor.") from e
    return cached[name]
