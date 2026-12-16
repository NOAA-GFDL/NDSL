import os

import pytest

from ndsl.debug.config import get_debugger


def _restore_previous_state(old_value: str | None) -> None:
    if old_value is None:
        del os.environ["NDSL_DEBUG_CONFIG"]
    else:
        os.environ["NDSL_DEBUG_CONFIG"] = old_value
    get_debugger(force_reload=True)


def test_no_debugger_if_not_set() -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")

    os.environ["NDSL_DEBUG_CONFIG"] = ""
    assert get_debugger(force_reload=True) is None

    _restore_previous_state(old_value)


def test_warning_if_config_path_does_not_exist() -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")

    with pytest.warns(
        RuntimeWarning, match="NDSL_DEBUG_CONFIG set but path .* does not exist."
    ):
        os.environ["NDSL_DEBUG_CONFIG"] = "/inexistent/path/to/config"
        assert get_debugger(force_reload=True) is None

    _restore_previous_state(old_value)
