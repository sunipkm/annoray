"""Times at the boundary with Python.

Values with a time zone become ``datetime64[ns]`` values in UTC, exactly, in whole
nanoseconds without floats, together with the zone they share.
These values are ``whenever`` instants and zoned or offset date-times, timezone-aware
``datetime.datetime`` values and pandas timestamps, and the timezone-aware arrays of pandas.
NumPy is never asked to convert them, because it warns, or reads the zoned date-times of
whenever as dates.
``whenever.PlainDateTime`` has no zone and is rejected, because the caller chooses the zone
(``.assume_utc()``, ``.assume_tz(...)``).
"""

from __future__ import annotations

import datetime as _dt
import functools
from typing import Any

import numpy as np

_NAT = np.iinfo(np.int64).min
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.UTC)
_MICRO = _dt.timedelta(microseconds=1)


def _offset_name(seconds: int) -> str:
    sign = "-" if seconds < 0 else "+"
    h, rest = divmod(abs(seconds), 3600)
    m, s = divmod(rest, 60)
    return f"{sign}{h:02}:{m:02}" + (f":{s:02}" if s else "")


def _seconds(delta: Any) -> int:
    """Return the whole seconds of a ``datetime.timedelta`` or ``whenever.TimeDelta``."""
    if isinstance(delta, _dt.timedelta):
        return int(delta.total_seconds())
    return int(delta.total("seconds"))


def zone_name(tz: Any) -> str | None:
    """Return the name that annoray gives a zone.

    The zone is ``None``, a name, a ``zoneinfo.ZoneInfo``, a pytz zone, or a
    ``datetime.timezone`` (UTC or a fixed offset)."""
    if tz is None or isinstance(tz, str):
        return tz
    for attr in ("key", "zone"):  # zoneinfo, pytz
        key = getattr(tz, attr, None)
        if isinstance(key, str):
            return key
    if isinstance(tz, _dt.timezone):
        offset = tz.utcoffset(None)
        return "UTC" if not offset else _offset_name(_seconds(offset))
    if isinstance(tz, _dt.tzinfo) and tz.utcoffset(None) is not None:
        offset = tz.utcoffset(None)
        return "UTC" if not offset else _offset_name(_seconds(offset))
    raise TypeError(
        f"cannot tell the time zone of {tz!r}: give a name such as 'America/New_York', "
        "'UTC' or '+05:30', or a zoneinfo.ZoneInfo"
    )


def _is_whenever(x: Any) -> bool:
    return type(x).__module__.split(".")[0] == "whenever"


@functools.cache
def _check_whenever() -> None:
    """Require whenever 0.11 or later, for `timestamp(unit=...)` and `tz_id`.

    An earlier version raises ``ImportError``."""
    import whenever

    major, minor = (int(p) for p in whenever.__version__.split(".")[:2])
    if (major, minor) < (0, 11):
        raise ImportError(f"annoray needs whenever 0.11 or later, not {whenever.__version__}")


def _nanos(x: Any) -> int:
    """Return the nanoseconds since the epoch of a whenever instant or exact date-time."""
    _check_whenever()
    return x.timestamp(unit="nanosecond")


def _from_nanos(n: int) -> Any:
    import whenever

    _check_whenever()
    return whenever.Instant.from_timestamp(n, unit="nanosecond")


def _is_missing(x: Any) -> bool:
    """Return whether ``x`` is ``None``, NaN, the NaT of NumPy or the ``NaT`` of pandas."""
    if x is None:
        return True
    if isinstance(x, float | np.floating):
        return bool(np.isnan(x))
    if isinstance(x, np.datetime64 | np.timedelta64):
        return bool(np.isnat(x))
    return type(x).__name__ == "NaTType"


def _one(x: Any) -> tuple[int, str | None, bool] | None:
    """Return ``(ns, zone, has_zone)`` for a time with a zone, or ``None`` otherwise."""
    if _is_whenever(x):
        kind = type(x).__name__
        if kind == "PlainDateTime":
            raise TypeError(
                "a whenever.PlainDateTime has no time zone; choose one first "
                "(.assume_utc(), .assume_tz('Europe/Paris'), .assume_fixed_offset(...))"
            )
        if kind == "Instant":
            return _nanos(x), None, True
        if kind == "ZonedDateTime":
            return _nanos(x), x.tz_id, True
        if kind == "OffsetDateTime":
            return _nanos(x), _offset_name(_seconds(x.offset)), True
        return None
    if isinstance(x, _dt.datetime) and x.tzinfo is not None and x.utcoffset() is not None:
        zone = zone_name(getattr(x, "tz", None) or x.tzinfo)
        value = getattr(x, "value", None)  # pandas: nanoseconds since the epoch
        if isinstance(value, (int, np.integer)) and type(x).__name__ == "Timestamp":
            return int(value), zone, True
        return (x - _EPOCH) // _MICRO * 1000, zone, True
    return None


def _pandas_aware(obj: Any) -> tuple[np.ndarray, str | None] | None:
    """Return the UTC values and zone of a timezone-aware pandas array, or ``None``.

    The values are taken without a copy through Python objects."""
    tz = getattr(getattr(obj, "dtype", None), "tz", None)
    if tz is None or type(obj).__module__.split(".")[0] != "pandas":
        return None
    import pandas as pd

    idx = pd.DatetimeIndex(obj).tz_convert(None)
    as_unit = getattr(idx, "as_unit", None)
    values = np.asarray(as_unit("ns") if as_unit is not None else idx).astype("datetime64[ns]")
    return values, zone_name(tz)


def coerce(obj: Any) -> tuple[Any, str | None]:
    """Return ``(values, zone)``.

    Times with a zone become ``datetime64[ns]`` in UTC, with the zone they share; the zone
    is ``None`` for UTC, for ``whenever.Instant``\\ s, or for zones that differ.
    Any other input is returned as ``numpy.asarray`` gives it, without a zone."""
    if isinstance(obj, np.ndarray) and obj.dtype.kind != "O":
        return obj, None
    aware = _pandas_aware(obj)
    if aware is not None:
        return aware
    single = _one(obj)
    if single is not None:
        ns, zone, _ = single
        return np.array(ns, dtype="int64").view("datetime64[ns]"), zone
    arr = np.asarray(obj)
    if arr.dtype.kind != "O" or arr.size == 0:
        return arr, None
    flat = arr.ravel()
    first = next((x for x in flat if not _is_missing(x)), None)
    if first is None or _one(first) is None:
        return arr, None
    ns = np.empty(flat.size, dtype="int64")
    zones: set[str | None] = set()
    for i, x in enumerate(flat):
        if _is_missing(x):
            ns[i] = _NAT
            continue
        one = _one(x)
        if one is None:
            raise TypeError(
                f"{x!r} has no time zone, but other times here do; give every time a zone (or none)"
            )
        ns[i], zone, _ = one
        zones.add(zone)
    zone = zones.pop() if len(zones) == 1 else None
    return ns.view("datetime64[ns]").reshape(arr.shape), zone


def to_whenever(values: np.ndarray, zone: str | None) -> np.ndarray:
    """Return ``datetime64[ns]`` values in UTC as whenever objects.

    The objects are ``ZonedDateTime`` in an IANA zone, ``OffsetDateTime`` at a fixed offset,
    and ``Instant`` without a zone; NaT becomes ``None``."""
    import whenever

    ns = np.asarray(values).astype("datetime64[ns]").view("int64")
    out = np.empty(ns.shape, dtype=object)
    offset = None
    if zone is not None and zone != "UTC" and zone[:1] in "+-":
        sign = -1 if zone[0] == "-" else 1
        parts = [int(p) for p in zone[1:].split(":")]
        parts += [0] * (3 - len(parts))
        offset = whenever.TimeDelta(seconds=sign * (parts[0] * 3600 + parts[1] * 60 + parts[2]))
    for i, n in np.ndenumerate(ns):
        if n == _NAT:
            out[i] = None
            continue
        t = _from_nanos(int(n))
        if offset is not None:
            out[i] = t.to_fixed_offset(offset)
        elif zone is not None and zone != "UTC":
            out[i] = t.to_tz(zone)
        else:
            out[i] = t
    return out
