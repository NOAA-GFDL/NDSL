import os
from pathlib import Path
from typing import Any

import yaml

from ndsl.config import NDSL_CONFIG
from ndsl.debug.config import get_debugger
from ndsl.internal.config_helpers import CONFIG_ENV_VAR


def write_debug_config(config_path: Path, section: dict[str, Any]) -> None:
    """Write `section` as the `debug` section of a central yaml file at `config_path`."""
    config_path.write_text(yaml.dump({"debug": section}))


def restore_debugger(old_value: str | None) -> None:
    """Restore the `NDSL_CONFIG` env var, then re-resolve the config and debugger."""
    if old_value is None:
        os.environ.pop(CONFIG_ENV_VAR, None)
    else:
        os.environ[CONFIG_ENV_VAR] = old_value
    NDSL_CONFIG.reload()
    get_debugger(force_reload=True)
