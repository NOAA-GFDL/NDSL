import os

from ndsl.debug.config import get_debugger


def restore_debugger(old_value: str | None) -> None:
    if old_value is None:
        if os.getenv("NDSL_DEBUG_CONFIG", None) is not None:
            del os.environ["NDSL_DEBUG_CONFIG"]
    else:
        os.environ["NDSL_DEBUG_CONFIG"] = old_value
    get_debugger(force_reload=True)
