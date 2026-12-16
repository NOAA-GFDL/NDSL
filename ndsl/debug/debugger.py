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
    """Number of calls before debugger starts recording. Negative numbers record always."""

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
class CatcherConfig:
    """Sub-configuration for catching NaNs, Inf or custom conditions after each write.

    Example YAML:

        catcher:
            nan: False
            inf: True
            custom:
                # One-argument catcher: catch bad values in `delp`
                - fields: [delp]
                  catch: my_module.bad_value
                # One-argument catcher: catch bad values in `delp`, then catch bad values in `u`
                - fields: [delp, u]
                  catch: my_module.bad_value
                # Two-argument catcher: catch bad values in the strict combination of `delp` and `u`
                - fields: [delp, u]
                  catch: my_module.catch_bad_delp_and_u_combination
    """

    nan: bool = False
    """Catch NaN values in any field."""

    inf: bool = True
    """Catch Inf values in any field."""

    custom: list[dict] = dataclasses.field(default_factory=list)
    """
    Custom field catcher, e.g. `[{"fields": ["delp"], "catch": "my_mod.negative_value"}]`.

    Each `catch` is an import path to a callable whose behavior depends on its
    number of positional parameters:

    - one parameter, `catch(field) -> bool`: run on each field listed in `fields`
      independently (OR semantics, e.g. `delp` or `u`);
    - two parameters, `catch(field_a, field_b) -> bool`: run once on the strict
      combination of the listed fields (AND semantics, e.g. `delp` and `u`),
      requiring all of them to be present in the same call.

    When a catch returns True, the data is dumped and a RuntimeError is raised."""

    # Runtime data
    _resolved_custom_catchers: list[tuple[list[str], Callable[..., bool], int]] = (
        dataclasses.field(default_factory=list)
    )

    def __post_init__(self) -> None:
        for catcher in self.custom:
            fields = list(catcher.get("fields", []))
            catch_path = catcher.get("catch", "")
            try:
                module_path, func_name = catch_path.rsplit(".", 1)
                catch_func = getattr(importlib.import_module(module_path), func_name)
            except (ValueError, ImportError, AttributeError) as e:
                ndsl_log.error(
                    f"[Debugger] Cannot load custom catcher '{catch_path}': {e}"
                )
                continue
            arity = _check_arity(catch_func)
            if arity < 1 or (arity > 1 and len(fields) != arity) or not fields:
                ndsl_log.error(
                    f"[Debugger] Custom catcher '{catch_path}' expects {arity} "
                    f"argument(s) but {len(fields)} field(s) were given: {fields}"
                )
                continue
            self._resolved_custom_catchers.append((fields, catch_func, arity))


@dataclasses.dataclass
class SaveConfig:
    """Sub-configuration for the data-saving behavior of the debugger.

    Example YAML:

        save:
            stencils_or_class: [StencilA]
            track_parameter_by_name: [alpha]
            save_all: False
            dir_name: ./my/local/path
    """

    stencils_or_class: list[str] = dataclasses.field(default_factory=list)
    """Save inputs and outputs of stencil or NDSLRuntime derived class."""

    track_parameter_by_name: list[str] = dataclasses.field(default_factory=list)
    """Save stencil or NDSLRuntime derived class that have a parameter that match the list."""

    save_all: bool = False
    """Save all stencils/classes inputs and outputs."""

    dir_name: str = "./"
    """Saved all data in given directory."""


@dataclasses.dataclass
class ControlConfig:
    """Sub-configuration for controlling when and where the debugger runs.

    Example YAML:

        control:
            execute_only_on_rank: -1
            compute_domain_only: False
            save_from: {ndslruntime_name: StencilA, start_from_call: 2}
    """

    execute_only_on_rank: int = -1
    """Apply the debugger on only the configured rank (if the given rank is non-negative). Defaults to -1, which runs on all ranks."""

    compute_domain_only: bool = False
    """Apply to compute domain only."""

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
    """
    Debugger relying on `ndsl.debug.config` for setup capable of:

    - Automatic data save (`st:X` backends only)
    - Track field(s) by name
    - Catch NaN, Inf or run custom value catcher (`st:X` backend only except NaN check)
    - Restrict application to rank, compute domain only, or delay saving until a call threshold has been reached.
    """

    # Configuration
    control: ControlConfig = dataclasses.field(default_factory=ControlConfig)
    """Options for controlling when and where the debugger runs."""

    save: SaveConfig = dataclasses.field(default_factory=SaveConfig)
    """Options for saving data."""

    catcher: CatcherConfig = dataclasses.field(default_factory=CatcherConfig)
    """Options for catching NaNs, Inf or configure custom value catcher."""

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
        if isinstance(self.catcher, dict):
            self.catcher = CatcherConfig(**self.catcher)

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
        """
        Save data on disk as NetCDF

        Args:
            data_as_dict: data dictionary
            savename: save name
            call_count: call count
            is_in: True for inputs, False for outputs
            prefix: prefix for the netCDF to be saved
            step: step number
        """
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

        path = (
            pathlib.Path(f"{self.save.dir_name}")
            / "debug"
            / "savepoints"
            / f"R{self.rank}/"
        )
        os.makedirs(path, exist_ok=True)
        path = (
            path
            / f"{prefix}{step:06d}_{savename}-Call{call_count}-{'In' if is_in else 'Out'}.nc4"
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

    def catch_nan_and_inf(self, data_as_dict: dict, savename: str) -> None:
        """
        Catch NaN and Inf values in all fields of a stencil call.

        If any are found, save the data on disk and raise a RuntimeError.
        Controlled by the `catcher.nan` / `catcher.inf` options.
        """
        if not (self.catcher.nan or self.catcher.inf):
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
            if self.catcher.nan and bool((arr != arr).any()):
                self._save_on_disk(
                    data_as_dict, f"NaN_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] NaN detected in field '{name}' in '{savename}'\n"
                )
            if self.catcher.inf and bool(
                ((arr == float("inf")) | (arr == float("-inf"))).any()
            ):
                self._save_on_disk(
                    data_as_dict, f"Inf_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] Inf detected in field '{name}' in '{savename}'\n"
                )

    def run_catcher(self, data_as_dict: dict, savename: str) -> None:
        """Run all enabled catcher (NaN/Inf and custom value catcher)."""
        if not self.control.can_run(self.rank):
            return
        self.catch_nan_and_inf(data_as_dict, savename)
        self.custom_catcher(data_as_dict, savename)

    def custom_catcher(self, data_as_dict: dict, savename: str) -> None:
        """Apply user-configured catch functions to the matching fields.

        Each `catcher.custom` entry binds a list of field names to a
        callable (given as an import path in the config). The callable's arity
        selects the semantics:

        - one parameter, `catch(field) -> bool`: run on each listed field
          independently (OR semantics, e.g. `delp` or `u`);
        - two parameters, `catch(field_a, field_b) -> bool`: run once on the
          strict combination of the listed fields (AND semantics, e.g. `delp`
          and `u`), requiring all of them to be present in the same call.

        When a catcher returns True, the data is dumped and a RuntimeError is
        raised.
        """
        for fields, catch, arity in self.catcher._resolved_custom_catchers:
            if arity > 1:
                # Strict combination: every listed field must be present.
                if any(data_as_dict.get(name) is None for name in fields):
                    continue
                args = [data_as_dict[name] for name in fields]
                if catch(*args):
                    self._save_on_disk(
                        data_as_dict, f"Catcher_{savename}", 0, False, "F", self.step
                    )
                    raise RuntimeError(
                        f"[Debugger] Custom catcher failed for fields {fields} "
                        f"in '{savename}'\n"
                    )
                continue

            # Per-field check: run independently on each matching field.
            for name, data in data_as_dict.items():
                if name not in fields or data is None:
                    continue
                if catch(data):
                    self._save_on_disk(
                        data_as_dict, f"Catcher_{savename}", 0, False, "F", self.step
                    )
                    raise RuntimeError(
                        f"[Debugger] Custom catcher failed for field '{name}' in '{savename}'\n"
                    )
