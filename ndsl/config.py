"""
Centralized configuration for NDSL.

Everything is resolved once, at load time, into the global `NDSL_CONFIG` instance
of `Config`.

Scalar configuration entries can have an environment variable associated to them that will
override the file. Section entries (`ConfigSection`) have no environment variable: the yaml
file is the single source of truth for them.

Resolution order, highest precedence first:
1. The environment variable itself.
2. A YAML configuration file, located by:
    - the `NDSL_CONFIG` environment variable pointing to a file, or
    - a `ndsl_config.yaml` file in the current working directory.
3. The default declared in the option's `ReadOnlyOption`.


The YAML file holds scalar options as a flat mapping of environment variable names to
values, plus one key per section option (named after the internal option) whose value
is a nested mapping kept in its native yaml types, e.g.:

```yaml
NDSL_LOGLEVEL: debug
NDSL_LITERAL_PRECISION: "64"
ORCHESTRATION_BUILD_MODE: BuildAndRun
NDSL_VERBOSE_ORCHESTRATION: true
OPTIMIZATION:
  stree:
    enabled: true
    kernelize: true
DEBUG:
  save: {dir_name: ./debug_out, save_all: true}
  catch: {nan: true, inf: true}
```

Section options (`ConfigSection`, e.g. `OPTIMIZATION`, `DEBUG`) have no environment
variable: the yaml file is the single source of truth for them.

Call `NDSL_CONFIG.reload()` to re-resolve everything, e.g. after changing
`NDSL_CONFIG` or an option environment variable at runtime.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, TypeVar, overload

import yaml

CONFIG_ENV_VAR = "NDSL_CONFIG"
"""Environment variable pointing to the yaml configuration file."""

DEFAULT_CONFIG_FILENAME = "ndsl_config.yaml"
"""Name of the yaml configuration file searched for in the current working directory."""

T = TypeVar("T")


class ReadOnlyOption[T]:
    """Definition of a single, read-only configuration option.

    As a class attribute of `Config` it stores the value type, the default value
    and the external name (`env_var`, used for the environment variable and the
    yaml key). On a `Config` instance, reading the attribute returns the resolved
    runtime value; writing to it raises `AttributeError`.
    """

    def __init__(self, option_type: type[T], *, default: T, env_var: str) -> None:
        if type(default) is not option_type:
            raise TypeError(
                f"ReadOnlyOption '{env_var}': default {default!r} does not match "
                f"declared type {option_type.__name__}."
            )
        self.type: type[T] = option_type
        self.default: T = default
        self.env_var: str = env_var
        self.name: str = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type) -> ReadOnlyOption[T]: ...
    @overload
    def __get__(self, instance: Config, owner: type) -> T: ...

    def __get__(self, instance: Config | None, owner: type) -> ReadOnlyOption[T] | T:
        if instance is None:
            return self
        return instance.__dict__.get("_resolved", {}).get(self.name, self.default)

    def __set__(self, instance: Config, value: T) -> None:
        if self.env_var:
            hint = (
                f" (env var '{self.env_var}'). Set the environment variable or "
                f"the yaml file, then call reload()."
            )
        else:
            hint = " (yaml section). Set it in the yaml file, then call reload()."
        raise AttributeError(f"'{self.name}' is a read-only configuration option{hint}")


class ConfigSection(ReadOnlyOption[dict | None]):
    """Definition of a mapping-valued configuration option (a yaml "section").

    Declared like a `ReadOnlyOption` of type `dict`, but its yaml key is the
    internal option name (e.g. `OPTIMIZATION:`) and its value a nested mapping,
    kept in its native yaml types (no string coercion). Sections have no
    environment variable: the yaml file is the single source of truth for them.
    A `default` of `None` means "unset" (used to switch a feature off unless
    configured), an empty dict means "on, with the consumer's defaults".
    """

    def __init__(self, *, default: dict | None) -> None:
        if default is not None and not isinstance(default, dict):
            raise TypeError(
                f"ConfigSection: default {default!r} must be a dict or None."
            )
        self.type: type = dict
        self.default: dict | None = default
        self.env_var: str = ""
        self.name: str = ""


def _find_config_file() -> Path | None:
    env_path = os.environ.get(CONFIG_ENV_VAR, "")
    if env_path:
        path = Path(env_path)
        if path.is_file():
            return path
        warnings.warn(
            f"{CONFIG_ENV_VAR} is set but '{env_path}' is not a file, ignoring it.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    cwd_path = Path.cwd() / DEFAULT_CONFIG_FILENAME
    if cwd_path.is_file():
        return cwd_path
    return None


def _load_yaml(
    known_env_vars: set[str], known_sections: set[str]
) -> tuple[Path | None, dict[str, str], dict[str, dict]]:
    """Load the yaml file.

    Returns the file path, the scalar options keyed by environment variable name
    (values stringified), and the section options keyed by internal name (values
    kept as raw mappings).
    """
    path = _find_config_file()
    if path is None:
        return None, {}, {}
    with path.open("r") as f:
        data = yaml.safe_load(f)
    if data is None:
        return path, {}, {}
    if not isinstance(data, dict):
        raise TypeError(
            f"Invalid NDSL configuration file '{path}': expected a mapping "
            f"of option names to values, got {type(data).__name__}."
        )
    known = known_env_vars | known_sections
    unknown = sorted(str(k) for k in data if k not in known)
    if unknown:
        # warnings.warn, not ndsl_log: this module loads before ndsl.logging
        warnings.warn(
            f"Unknown option(s) {unknown} in NDSL configuration file '{path}', "
            f"valid options are: {sorted(known)}.",
            RuntimeWarning,
            stacklevel=3,
        )
    scalars: dict[str, str] = {}
    sections: dict[str, dict] = {}
    for k, v in data.items():
        if k in known_env_vars:
            if v is not None:
                scalars[str(k)] = str(v)
        elif k in known_sections:
            if v is None:
                continue
            if not isinstance(v, dict):
                raise TypeError(
                    f"Invalid NDSL configuration file '{path}': section '{k}' "
                    f"must be a mapping, got {type(v).__name__}."
                )
            sections[str(k)] = v
    return path, scalars, sections


def _convert(hint: type, raw: str) -> Any:
    """Convert a raw string (env var / yaml value) to the option's declared type."""
    if hint is bool:
        return raw.lower() == "true"
    if hint is int:
        return int(raw)
    return raw


class Config:
    """Load-time-resolved NDSL configuration, see the module docstring.

    Class attributes are `ReadOnlyOption`s declaring the value type, the default and
    the environment variable name; on an instance, the same attribute returns
    the resolved runtime value.
    """

    LITERAL_PRECISION = ReadOnlyOption(
        str, default="64", env_var="NDSL_LITERAL_PRECISION"
    )
    """Default precision for literal and generic Float/Int types"""
    COMPILER_SILENCE = ReadOnlyOption(
        bool, default=False, env_var="NDSL_COMPILER_SILENCE"
    )
    """Silence all generic compiler warnings, e.g. -w"""

    LOGLEVEL = ReadOnlyOption(str, default="info", env_var="NDSL_LOGLEVEL")
    """Log level for the output. Choose between debug, info, warning, error, critical."""

    LOG_ALL = ReadOnlyOption(bool, default=False, env_var="NDSL_LOG_ALL")
    """Always log on all ranks in case of a multi-rank execution"""

    CONSTANTS = ReadOnlyOption(str, default="UFS", env_var="NDSL_CONSTANTS")
    """Common physical constants. Values are GFDL, UFS and GEOS"""

    DEBUG = ConfigSection(default=None)
    """Debugger settings (nested mapping), interpreted by `ndsl.debug`. `None` (the
    default) means no debugger; the yaml file is the only source for this section."""

    OPTIMIZATION = ConfigSection(default={})
    """Full-program optimization settings (nested mapping), interpreted by
    `OptimizationConfig`. The yaml file is the only source for this section."""

    STREE_OPT = ReadOnlyOption(bool, default=False, env_var="NDSL_STREE_OPT")
    """Enable experimental schedule tree optimization pipeline"""

    UNSAFE_MODE = ReadOnlyOption(bool, default=False, env_var="NDSL_UNSAFE_MODE")
    """Cache buffer incoming to runtime code and never check for their validity again.
    This is faster but will silently fail if input buffers are swapped between calls"""

    RECORD_ORCHESTRATION = ReadOnlyOption(
        bool, default=False, env_var="NDSL_RECORD_ORCHESTRATION"
    )
    """Record execution (inputs, outputs) if the backend used is `orch:X`"""

    DACE_FORCE_SYNC_GPU = ReadOnlyOption(
        bool, default=False, env_var="NDSL_DACE_FORCE_SYNC_GPU"
    )
    """Force a GPU-wide sync after each kernels. Good to debug race conditions and/or GPU failures"""

    ORCHESTRATION_BUILD_MODE = ReadOnlyOption(
        str, default="BuildAndRun", env_var="ORCHESTRATION_BUILD_MODE"
    )
    """Build mode for the orch:X backend. Options are Build, BuildAndRun and Run"""

    VERBOSE_ORCHESTRATION = ReadOnlyOption(
        bool, default=False, env_var="NDSL_VERBOSE_ORCHESTRATION"
    )
    """Verbose the optimization pipeline applied on orch:X backends"""

    VERBOSE_SCHEDULE_TREE_OPTIMIZATIONS = ReadOnlyOption(
        bool, default=False, env_var="NDSL_VERBOSE_SCHEDULE_TREE_OPTIMIZATIONS"
    )
    """Verbose the schedule tree optimizations applied on orch:X backends"""

    TEST_N_THRESHOLD_SAMPLES = ReadOnlyOption(
        int, default=0, env_var="NDSL_TEST_N_THRESHOLD_SAMPLES"
    )
    """When a translate test fails, re-run the test with N noise-variation inputs for further debugging"""

    GT_CACHE_DIR_NAME = ReadOnlyOption(str, default="", env_var="GT_CACHE_DIR_NAME")
    """GT4Py cache directory"""

    config_file: Path | None
    """Path of the loaded yaml file, `None` if only defaults/environment are used."""

    def __init__(self) -> None:
        self._resolved: dict[str, Any] = {}
        self.reload()

    @classmethod
    def options(cls) -> dict[str, ReadOnlyOption]:
        """All declared options as internal name -> `ReadOnlyOption`."""
        return {k: v for k, v in vars(cls).items() if isinstance(v, ReadOnlyOption)}

    @classmethod
    def sections(cls) -> dict[str, ConfigSection]:
        """All declared section options as internal name -> `ConfigSection`."""
        return {k: v for k, v in vars(cls).items() if isinstance(v, ConfigSection)}

    def reload(self) -> None:
        """Re-resolve all options: apply all defaults, then the yaml file, then
        the environment variables that exist (scalars only; sections come from
        the yaml file alone)."""
        options = type(self).options()
        sections = type(self).sections()
        scalars = {k: v for k, v in options.items() if k not in sections}
        by_env_var = {opt.env_var: name for name, opt in scalars.items()}
        path, yaml_scalars, yaml_sections = _load_yaml(set(by_env_var), set(sections))
        resolved: dict[str, Any] = {
            name: str(opt.default) for name, opt in scalars.items()
        }
        for env_var, raw in yaml_scalars.items():
            resolved[by_env_var[env_var]] = raw
        for env_var, name in by_env_var.items():
            if env_var in os.environ:
                resolved[name] = os.environ[env_var]
        for name, opt in sections.items():
            resolved[name] = yaml_sections.get(name, opt.default)
        self.config_file = path
        self._resolved = {
            name: (raw if name in sections else _convert(scalars[name].type, raw))
            for name, raw in resolved.items()
        }


NDSL_CONFIG = Config()
"""Global NDSL configuration, resolved once at import. Call `.reload()` to re-resolve."""
