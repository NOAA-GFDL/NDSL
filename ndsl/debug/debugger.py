import dataclasses
import numbers
import os
import pathlib
from typing import Any

import pandas as pd
import xarray as xr

from ndsl import ndsl_log
from ndsl.debug.config import (
    CatchConfig,
    ControlConfig,
    SaveConfig,
)
from ndsl.quantity import Quantity


@dataclasses.dataclass
class Debugger:
    """
    Debugger relying on `ndsl.debug.config` for setup capable of:

    - Automatic data save (`st:X` backends only)
    - Track field(s) by name
    - Catch NaN, Inf or run custom value catch (`st:X` backend only except NaN check)
    - Restrict application to rank, compute domain only, or delay saving until a call threshold has been reached.
    """

    # Configuration
    control: ControlConfig = dataclasses.field(default_factory=ControlConfig)
    """Options for controlling when and where the debugger runs."""

    save: SaveConfig = dataclasses.field(default_factory=SaveConfig)
    """Options for saving data."""

    catch: CatchConfig = dataclasses.field(default_factory=CatchConfig)
    """Options for catching NaNs, Inf or configure custom value catch."""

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
        if isinstance(self.catch, dict):
            self.catch = CatchConfig(**self.catch)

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
        Controlled by the `catch.nan` / `catch.inf` options.
        """
        if not (self.catch.nan or self.catch.inf):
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
            if self.catch.nan and bool((arr != arr).any()):
                self._save_on_disk(
                    data_as_dict, f"NaN_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] NaN detected in field '{name}' in '{savename}'\n"
                )
            if self.catch.inf and bool(
                ((arr == float("inf")) | (arr == float("-inf"))).any()
            ):
                self._save_on_disk(
                    data_as_dict, f"Inf_{savename}", 0, False, "C", self.step
                )
                raise RuntimeError(
                    f"[Debugger] Inf detected in field '{name}' in '{savename}'\n"
                )

    def run_catch(self, data_as_dict: dict, savename: str) -> None:
        """Run all enabled catch (NaN/Inf and custom value catch)."""
        if not self.control.can_run(self.rank):
            return
        self.catch_nan_and_inf(data_as_dict, savename)
        self.custom_catch(data_as_dict, savename)

    def custom_catch(self, data_as_dict: dict, savename: str) -> None:
        """Apply user-configured catch functions to the matching fields.

        Each `catch.custom` entry binds a list of field names to a
        callable (given as an import path in the config). The callable's arity
        selects the semantics:

        - one parameter, `catch(field) -> bool`: run on each listed field
          independently (OR semantics, e.g. `delp` or `u`);
        - two parameters, `catch(field_a, field_b) -> bool`: run once on the
          strict combination of the listed fields (AND semantics, e.g. `delp`
          and `u`), requiring all of them to be present in the same call.

        When a catch returns True, the data is dumped and a RuntimeError is
        raised.
        """
        for fields, catch, arity in self.catch._resolved_custom_catches:
            if arity > 1:
                # Strict combination: every listed field must be present.
                if any(data_as_dict.get(name) is None for name in fields):
                    continue
                args = [data_as_dict[name] for name in fields]
                if catch(*args):
                    self._save_on_disk(
                        data_as_dict, f"Catch_{savename}", 0, False, "F", self.step
                    )
                    raise RuntimeError(
                        f"[Debugger] Custom catch failed for fields {fields} "
                        f"in '{savename}'\n"
                    )
                continue

            # Per-field check: run independently on each matching field.
            for name, data in data_as_dict.items():
                if name not in fields or data is None:
                    continue
                if catch(data):
                    self._save_on_disk(
                        data_as_dict, f"Catch_{savename}", 0, False, "F", self.step
                    )
                    raise RuntimeError(
                        f"[Debugger] Custom catch failed for field '{name}' in '{savename}'\n"
                    )
