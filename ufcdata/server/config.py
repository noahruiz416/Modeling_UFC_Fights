"""Configuration shared by the command line and the ASGI server."""
from math import isfinite
from threading import TIMEOUT_MAX


def update_hours(value: str) -> float:
    """Nonpositive values disable updates. Positive intervals must fit Event.wait()."""
    hours = float(value)
    if not isfinite(hours) or hours * 3600 > TIMEOUT_MAX:
        raise ValueError(f"update hours must be finite and at most {TIMEOUT_MAX / 3600:g}")
    return max(0.0, hours)
