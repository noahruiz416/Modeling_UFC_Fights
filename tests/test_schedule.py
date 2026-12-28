import os
import sys
from unittest.mock import Mock

import pytest

from ufcdata import __main__ as cli
from ufcdata.server.config import update_hours


@pytest.mark.parametrize("args, expected", [
    ([], "24"),
    (["--update-hours", "0"], "0.0"),
    (["--update-hours", "-1"], "0.0"),
    (["--update-hours", "0.5"], "0.5"),
])
def test_schedule_override(monkeypatch, args, expected):
    monkeypatch.setenv("UFC_UPDATE_HOURS", "24")
    monkeypatch.setattr(sys, "argv", ["ufcdata", "serve", *args])
    run = Mock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    cli.main()
    run.assert_called_once()
    assert os.environ["UFC_UPDATE_HOURS"] == expected


@pytest.mark.parametrize("value", ["nan", "inf", "1e30", "daily"])
def test_invalid_interval(value):
    with pytest.raises(ValueError):
        update_hours(value)
