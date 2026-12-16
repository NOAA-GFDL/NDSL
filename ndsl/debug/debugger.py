import dataclasses
import importlib
import inspect
import numbers
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pandas as pd
import xarray as xr

from ndsl import ndsl_log
from ndsl.quantity import Quantity


@dataclasses.dataclass
class DebuggerStartFrom:
    """The StartFrom configuration aims at delaying the debugger recording until a certain NDSLRuntime
    is called N times. After that, recording is allowed."""

    # Configuration
    ndslruntime_name: str = ""
    """Name of NDSLRuntime derived class that is used to track"""
    start_from_call: int = -1
    """Number of calls before debugger starts recording"""

    # Runtime data
    call_count: int = -1

    def record(self, savename: str) -> None:
        if self.start_from_call < 1:
            return

        if savename == self.ndslruntime_name:
            self.call_count += 1

    def can_run(self) -> bool:
        return self.start_from_call < 0 or self.call_count >= self.start_from_call


def _check_arity(check: Callable[..., Any]) -> int:
    """Number of positional parameters the check callable expects.

    Used to tell apart per-field checks (`check(field)`) from strict
    combination checks (`check(field_a, field_b)`). Defaults to 1 when the
    signature cannot be introspected.
    """
    try:
        sig = inspect.signature(check)
    except (TypeError, ValueError):
        return 1
    return sum(
        1
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


@dataclasses.dataclass
class CheckerConfig:
    """Sub-configuration for the value checks run after each stencil call.

    Example YAML::

        checker:
            nan: true
            inf: true
            field_checks:
            - fields: [delp]
              check: my_module.check_delp
            - fields: [delp, u]
              check: my_module.check_delp_or_u
            - fields: [delp, u]
              check: my_module.check_delp_and_u
    """

    nan: bool = False
    """Check for any NaN in field"""

    inf: bool = True
    """Check for any INF in field"""

    field_checks: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    """Custom field checks, e.g. `[{"fields": ["delp"], "check": "my_mod.check_delp"}]`.
    Each `check` is an import path to a callable whose behavior depends on its
    number of positional parameters:

    - one parameter, `check(field) -> bool`: run on each field listed in `fields`
      independently (OR semantics, e.g. `delp` or `u`);
    - two parameters, `check(field_a, field_b) -> bool`: run once on the strict
      combination of the listed fields (AND semantics, e.g. `delp` and `u`),
      requiring all of them to be present in the same call.

    When a check returns True, the data is dumped and a RuntimeError is raised."""

    # Runtime data
    _resolved_field_checks: list[tuple[list[str], Callable[..., bool], int]] = (
        dataclasses.field(default_factory=list)
    )

    def __post_init__(self) -> None:
        for entry in self.field_checks:
            fields = list(entry.get("fields", []))
            check_path = entry.get("check", "")
            try:
                module_path, func_name = check_path.rsplit(".", 1)
                check_func = getattr(importlib.import_module(module_path), func_name)
            except (ValueError, ImportError, AttributeError) as e:
                ndsl_log.error(
                    f"[Debugger] Cannot load field check '{check_path}': {e}"
                )
                continue
            arity = _check_arity(check_func)
            if arity < 1 or (arity > 1 and len(fields) != arity) or not fields:
                ndsl_log.error(
                    f"[Debugger] Field check '{check_path}' expects {arity} "
                    f"argument(s) but {len(fields)} field(s) were given: {fields}"
                )
                continue
            self._resolved_field_checks.append((fields, check_func, arity))


@dataclasses.dataclass
class SaveConfig:
    """Sub-configuration for the data-saving behavior of the debugger.

    Example YAML::

        save:
            stencils_or_class: [StencilA]
            track_parameter_by_name: [alpha]
            save_all: False
    """

    stencils_or_class: list[str] = dataclasses.field(default_factory=list)
    """Save inputs and outputs of stencil or NDSLRuntime derived class"""

    track_parameter_by_name: list[str] = dataclasses.field(default_factory=list)
    """Save stencil or NDSLRuntime derived class that have a parameter that match the list"""

    save_all: bool = False
    """Save all stencils/classes inputs and outputs"""

    dir_name: str = "./"
    """Saved all data in given directory"""


@dataclasses.dataclass
class ControlConfig:
    """Sub-configuration for controlling when and where the debugger runs.

    Example YAML::

        control:
            compute_domain_only: False
            execute_only_on_rank: -1
            save_from: {ndslruntime_name: StencilA, start_from_call: 2}
    """

    execute_only_on_rank: int = -1
    """Apply the debugger on only the configured rank (if the given rank is non-negative). Defaults to -1, which runs on all ranks"""

    compute_domain_only: bool = False
    """Apply to compute domain only"""

    save_from: DebuggerStartFrom = dataclasses.field(default_factory=DebuggerStartFrom)
    """Starts the debugger after a class was called N times"""

    def __post_init__(self) -> None:
        if isinstance(self.save_from, dict):
            self.save_from = DebuggerStartFrom(**self.save_from)

    def can_run(self, rank: int) -> bool:
        """Whether the debugger may run on the given rank: the rank restriction
        must pass and the `save_from` threshold must have been reached."""
        if self.execute_only_on_rank >= 0 and self.execute_only_on_rank != rank:
            return False
        return self.save_from.can_run()


@dataclasses.dataclass
class Debugger:
    """Debugger relying on `ndsl.debug.config` for setup capable of:
    - Automatic data save (`st:X` backends only)
    - Track field by name
    - Check for NaN, INF or custom field check (`st:X` backend only except NaN check)
    - Restrict application to rank, compute domain only, delay
    """

    # Configuration
    control: ControlConfig = dataclasses.field(default_factory=ControlConfig)
    """Options for controlling when and where the debugger runs"""

    save: SaveConfig = dataclasses.field(default_factory=SaveConfig)
    """Options for saving data"""

    check: CheckerConfig = dataclasses.field(default_factory=CheckerConfig)
    """Options for checking outputs"""

    # Runtime data
    rank: int = -1
    step: int = 0
    calls_count: dict[str, int] = dataclasses.field(default_factory=dict)
    track_parameter_count: dict[str, int] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.control, dict):
            self.control = ControlConfig(**self.control)
        if isinstance(self.save, dict):
            self.save = SaveConfig(**self.save)
        if isinstance(self.check, dict):
            self.check = CheckerConfig(**self.check)

    def _to_xarray(self, data: Any, name: str | None) -> xr.DataArray:
        if isinstance(data, Quantity):
            if self.control.compute_domain_only:
                mem = data.field
                shp = data.field.shape
            else:
                mem = data[:]
                shp = data.shape
        elif hasattr(data, "shape"):
            mem = data
            shp = data.shape
        elif (
            pd.api.types.is_numeric_dtype(data)
            or pd.api.types.is_string_dtype(data)
            or isinstance(data, numbers.Number)
        ):
            return xr.DataArray(data, name=name)
        else:
            ndsl_log.error(f"[Debugger] Cannot save data of type {type(data)}")
            return xr.DataArray([0])
        return xr.DataArray(mem, dims=[f"dim_{i}_{s}" for i, s in enumerate(shp)])

    def _save_on_disk(
        self,
        data_as_dict: dict,
        savename: str,
        call_count: int,
        is_in: bool,
        prefix: str,
        step: int,
    ) -> None:
        """Save data on disk as NetCDF"""
        data_arrays = {}
        for name, data in data_as_dict.items():
            if data is None:
                continue
            if dataclasses.is_dataclass(data):
                for field in dataclasses.fields(data):
                    data_arrays[f"{name}.{field.name}"] = self._to_xarray(
                        getattr(data, field.name), field.name
                    )
            else:
                data_arrays[name] = self._to_xarray(data, name)

        path = pathlib.Path(f"{self.save.dir_name}/debug/savepoints/R{self.rank}/")
        os.makedirs(path, exist_ok=True)
        path = pathlib.Path(
            f"{path}/{prefix}{step:06d}_{savename}-Call{call_count}-{'In' if is_in else 'Out'}.nc4"
        )
        try:
            xr.Dataset(data_arrays).to_netcdf(path)
        except ValueError as e:
            ndsl_log.error(f"[DebugInfo] Failure to save {savename}: {e}")

    def track_data(self, data_as_dict: dict, source_as_name: str, is_in: bool) -> None:
        if not self.control.can_run(self.rank):
            return

        for name in data_as_dict:
            if name not in self.save.track_parameter_by_name:
                continue

            if name not in self.track_parameter_count:
                self.track_parameter_count[name] = 0
            count = self.track_parameter_count[name]

            self._save_on_disk(data_as_dict, source_as_name, count, is_in, "T", count)

            self.track_parameter_count[name] += 1

    def save_as_dataset(self, data_as_dict: dict, savename: str, is_in: bool) -> None:
        """Save dictionary of data to NetCDF

        Note: Unknown types in the dictionary won't be saved.
        """
        if is_in:
            self.control.save_from.record(savename)

        if not self.control.can_run(self.rank):
            return

        self.track_data(data_as_dict, savename, is_in)

        if savename not in self.save.stencils_or_class and not self.save.save_all:
            return

        call_count = self.calls_count.setdefault(savename, 0)
        if not is_in:
            self.calls_count[savename] += 1

        self._save_on_disk(data_as_dict, savename, call_count, is_in, "S", self.step)

        self.step += 1

    def check_nan_and_inf(self, data_as_dict: dict, savename: str) -> None:
        """Check all fields of a stencil call for NaN and Inf values.

        If any are found, save the data on disk and raise.
        Controlled by the `checker.nan` / `checker.inf` options.
        """
        if not (self.check.nan or self.check.inf):
            return

        for name, data in data_as_dict.items():
            if isinstance(data, Quantity):
                arr = data.field if self.control.compute_domain_only else data[:]
            elif hasattr(data, "shape") and hasattr(data, "dtype"):
                arr = data
            else:
                continue
            if arr.dtype.kind != "f":
                continue
            if self.check.nan and bool((arr != arr).any()):
                self._save_on_disk(
                    data_as_dict, f"NaN_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] NaN detected in field '{name}' in '{savename}'\n"
                )
            if self.check.inf and bool(
                ((arr == float("inf")) | (arr == float("-inf"))).any()
            ):
                self._save_on_disk(
                    data_as_dict, f"Inf_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] Inf detected in field '{name}' in '{savename}'\n"
                )

    def run_checks(self, data_as_dict: dict, savename: str) -> None:
        """Run all enabled checks (NaN/Inf and custom field checks)."""
        if not self.control.can_run(self.rank):
            return
        self.check_nan_and_inf(data_as_dict, savename)
        self.check_fields(data_as_dict, savename)

    def check_fields(self, data_as_dict: dict, savename: str) -> None:
        """Apply user-configured check functions to the matching fields.

        Each `checker.field_checks` entry binds a list of field names to a
        callable (given as an import path in the config). The callable's arity
        selects the semantics:

        - one parameter, `check(field) -> bool`: run on each listed field
          independently (OR semantics, e.g. `delp` or `u`);
        - two parameters, `check(field_a, field_b) -> bool`: run once on the
          strict combination of the listed fields (AND semantics, e.g. `delp`
          and `u`), requiring all of them to be present in the same call.

        When a check returns True, the data is dumped and a RuntimeError is
        raised.
        """
        for fields, check, arity in self.check._resolved_field_checks:
            if arity > 1:
                # Strict combination: every listed field must be present.
                if any(data_as_dict.get(name) is None for name in fields):
                    continue
                args = [data_as_dict[name] for name in fields]
                if check(*args):
                    self._save_on_disk(
                        data_as_dict, f"Check_{savename}", 0, False, "F", self.step
                    )
                    raise RuntimeError(
                        f"[Debugger] Check failed for fields {fields} "
                        f"in '{savename}'\n"
                    )
            else:
                # Per-field check: run independently on each matching field.
                for name, data in data_as_dict.items():
                    if name not in fields or data is None:
                        continue
                    if check(data):
                        self._save_on_disk(
                            data_as_dict,
                            f"Check_{savename}",
                            0,
                            False,
                            "F",
                            self.step,
                        )
                        raise RuntimeError(
                            f"[Debugger] Check failed for field '{name}' "
                            f"in '{savename}'\n"
                        )
