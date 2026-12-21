"""
Machinery behind `ndsl.config`: option descriptors, section bases, and the
yaml / environment resolution.

This module is internal: the actual configuration is declared in `ndsl/config.py`,
which stays a plain list of options readable from the top. Everything here is
generic and knows nothing about the specific NDSL options.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, overload

import yaml

CONFIG_ENV_VAR = "NDSL_CONFIG"
"""Environment variable pointing to the yaml configuration file."""

DEFAULT_CONFIG_FILENAME = "ndsl_config.yaml"
"""Name of the yaml configuration file searched for in the current working directory."""


class ReadOnlyOption[T]:
    """Definition of a single, read-only configuration option.

    As a class attribute of an option group (`BaseConfig` or a `Section`) it stores
    the value type, the default value and the external name (`env_var`, used for the
    environment variable). On an instance, reading the attribute returns the resolved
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
    def __get__(self, instance: OptionGroup, owner: type) -> T: ...

    def __get__(
        self, instance: OptionGroup | None, owner: type
    ) -> ReadOnlyOption[T] | T:
        if instance is None:
            return self
        return instance.__dict__.get("_resolved", {}).get(self.name, self.default)

    def __set__(self, instance: OptionGroup, value: T) -> None:
        if self.env_var:
            hint = (
                f" (env var '{self.env_var}'). Set the environment variable or "
                f"the yaml file, then call reload()."
            )
        else:
            hint = " (yaml section). Set it in the yaml file, then call reload()."
        raise AttributeError(f"'{self.name}' is a read-only configuration option{hint}")


class ConfigSection(ReadOnlyOption[dict | None]):
    """Definition of a free-form, mapping-valued configuration option (a yaml "section").

    Its yaml key is the internal option name (e.g. `optimization:`) and its value a
    nested mapping, kept in its native yaml types (no string coercion) and interpreted
    by the consumer. It has no environment variable: the yaml file is the single
    source of truth for it. A `default` of `None` means "unset" (used to switch a
    feature off unless configured), an empty dict means "on, with the consumer's
    defaults".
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


class OptionGroup:
    """Base class for groups of options: the configuration itself and sections.

    Class attributes are `ReadOnlyOption`s; on an instance the same attributes return
    the resolved runtime values.
    """

    @classmethod
    def options(cls) -> dict[str, ReadOnlyOption]:
        """All declared options as internal name -> `ReadOnlyOption`."""
        return {k: v for k, v in vars(cls).items() if isinstance(v, ReadOnlyOption)}


class Section(OptionGroup):
    """A structured section of the yaml file: a group of options under one key.

    The yaml key is the internal section name (e.g. `logging:`) and each leaf key is
    the internal option name (e.g. `level:`).
    """

    def __init__(self) -> None:
        self._resolved: dict[str, Any] = {}


class SectionOption[S: Section]:
    """Descriptor declaring a structured `Section` as an attribute of the config.

    Generic over the section class so that tooling resolves the true type at the
    access site: `NDSL_CONFIG.build` is typed as `BuildSection`, hence
    `NDSL_CONFIG.build.literal_precision` as `str` (same descriptor pattern as
    `ReadOnlyOption[T]` for the leaves). On the config class the attribute is
    the descriptor itself; on the instance it resolves to the `Section` instance
    holding the resolved leaf values.
    """

    def __init__(self, section_cls: type[S]) -> None:
        self.section_cls: type[S] = section_cls
        self.name: str = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type) -> SectionOption[S]: ...
    @overload
    def __get__(self, instance: BaseConfig, owner: type) -> S: ...

    def __get__(self, instance: BaseConfig | None, owner: type) -> SectionOption[S] | S:
        if instance is None:
            return self
        resolved = instance.__dict__.get("_resolved", {})
        if self.name in resolved:
            return resolved[self.name]
        # not resolved yet: a defaults-only instance
        section = self.section_cls()
        section._resolved = {
            leaf: opt.default for leaf, opt in self.section_cls.options().items()
        }
        return section

    def __set__(self, instance: BaseConfig, value: S) -> None:
        raise AttributeError(
            f"'{self.name}' is a read-only configuration section. Set it in the "
            f"yaml file, then call reload()."
        )


def find_config_file() -> Path | None:
    """Locate the yaml configuration file: `NDSL_CONFIG` env var, else CWD."""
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


def load_yaml(
    known_scalar_names: set[str], known_sections: set[str]
) -> tuple[Path | None, dict[str, str], dict[str, dict]]:
    """Load the yaml configuration file.

    Returns the file path, the scalar options keyed by internal name (values
    stringified), and the sections keyed by internal name (values kept as raw
    mappings).
    """
    path = find_config_file()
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
    known = known_scalar_names | known_sections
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
        if k in known_scalar_names:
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


def convert_value(hint: type, raw: str) -> Any:
    """Convert a raw string (env var / yaml value) to the option's declared type."""
    if hint is bool:
        return raw.lower() == "true"
    if hint is int:
        return int(raw)
    return raw


def resolve_group(sec_opt: SectionOption[Any], data: dict | None) -> Section:
    """Resolve one structured section: per leaf, default -> yaml -> env var."""
    leaves = sec_opt.section_cls.options()
    if data is None:
        data = {}
    known_keys = set(leaves)
    unknown = sorted(str(k) for k in data if k not in known_keys)
    if unknown:
        warnings.warn(
            f"Unknown option(s) {unknown} in section '{sec_opt.name}' of the "
            f"NDSL configuration file, valid options are: {sorted(known_keys)}.",
            RuntimeWarning,
            stacklevel=3,
        )
    section = sec_opt.section_cls()
    for leaf, opt in leaves.items():
        raw = str(opt.default)
        if leaf in data and data[leaf] is not None:
            raw = str(data[leaf])
        if opt.env_var in os.environ:
            raw = os.environ[opt.env_var]
        section._resolved[leaf] = convert_value(opt.type, raw)
    return section


class BaseConfig(OptionGroup):
    """Generic load-time-resolved configuration.

    Subclasses declare the options as class attributes (`ReadOnlyOption`,
    `ConfigSection`, `SectionOption`); this base implements the resolution:
    defaults, then the yaml file, then the environment variables that exist
    (for scalar options and section leaves; free-form sections come from the
    yaml file alone). See `ndsl/config.py` for the NDSL configuration itself.
    """

    config_file: Path | None
    """Path of the loaded yaml file, `None` if only defaults/environment are used."""

    def __init__(self) -> None:
        self._resolved: dict[str, Any] = {}
        self.reload()

    @classmethod
    def sections(cls) -> dict[str, ConfigSection | SectionOption[Any]]:
        """All declared yaml sections as internal name -> descriptor."""
        return {
            k: v
            for k, v in vars(cls).items()
            if isinstance(v, (ConfigSection, SectionOption))
        }

    def reload(self) -> None:
        """Re-resolve all options from the defaults, yaml file and environment."""
        all_options = type(self).options()
        raw_sections = {
            k: v for k, v in all_options.items() if isinstance(v, ConfigSection)
        }
        scalars = {k: v for k, v in all_options.items() if k not in raw_sections}
        groups = {
            k: v for k, v in vars(type(self)).items() if isinstance(v, SectionOption)
        }
        by_env_var = {opt.env_var: name for name, opt in scalars.items()}
        path, yaml_scalars, yaml_sections = load_yaml(
            set(scalars), set(raw_sections) | set(groups)
        )
        resolved: dict[str, Any] = {
            name: str(opt.default) for name, opt in scalars.items()
        }
        for name, raw in yaml_scalars.items():
            resolved[name] = raw
        for env_var, name in by_env_var.items():
            if env_var in os.environ:
                resolved[name] = os.environ[env_var]
        for name, opt in raw_sections.items():
            resolved[name] = yaml_sections.get(name, opt.default)
        for name, sec_opt in groups.items():
            resolved[name] = resolve_group(sec_opt, yaml_sections.get(name))
        self.config_file = path
        self._resolved = {
            name: (convert_value(scalars[name].type, raw) if name in scalars else raw)
            for name, raw in resolved.items()
        }

    def save(self, path: str | Path | None = None) -> Path:
        """Write the in-memory (resolved) configuration to a yaml file.

        Args:
            path: destination file. Defaults to the loaded configuration file,
                or `ndsl_config.yaml` in the current working directory if none
                was loaded.

        Returns:
            The path the configuration was written to.
        """
        if path is None:
            path = self.config_file or (Path.cwd() / DEFAULT_CONFIG_FILENAME)
        path = Path(path)
        data: dict[str, Any] = {}
        for name, attr in vars(type(self)).items():
            if isinstance(attr, SectionOption):
                section = getattr(self, name)
                data[name] = {
                    leaf: getattr(section, leaf) for leaf in attr.section_cls.options()
                }
            elif isinstance(attr, ReadOnlyOption):
                data[name] = getattr(self, name)
        with path.open("w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        return path
