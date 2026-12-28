"""Configuration shared by the command line and the ASGI server."""
from threading import TIMEOUT_MAX


def update_hours(value: str) -> float:
    """Zero disables updates. Positive intervals must fit Event.wait()."""
    hours = float(value)
    if not 0 <= hours * 3600 <= TIMEOUT_MAX:
        raise ValueError(f"update hours must be between 0 and {TIMEOUT_MAX / 3600:g}")
    return hours
