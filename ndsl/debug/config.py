"""
Configuration for the global debugger, exposed via `get_debugger`.

The debugger is configured through the central `ndsl.config`, as the `DEBUG` section
of the main yaml file (the single source of truth; there is no dedicated env var).
The section is a mapping of the shape

```yaml
DEBUG:
    control:
        compute_domain_only: False
        execute_only_on_rank: -1
        save_from: {ndslruntime_name: StencilA, start_from_call: 2}
    save:
        dir_name: ./my/local/path
        stencils_or_class:
            - stencil_name
            - ClassName.orchestrated_method
            - ClassName.__call__
        track_parameter_by_name:
            - name_of_variable
        save_all: False
    catch:
        nan: False
        inf: True
        custom:
            # One-argument catch: catch bad values in `delp`
            - fields: [delp]
              catch: my_module.bad_value
            # One-argument catch: catch bad values in `delp`, then catch bad values in `u`
            - fields: [delp, u]
              catch: my_module.bad_value
            # Two-argument catch: catch bad values in the strict combination of `delp` and `u`
            - fields: [delp, u]
              catch: my_module.catch_bad_delp_and_u_combination
```

If no `DEBUG` section is configured, the debugger is off (`get_debugger()` returns
`None`).

This module also defines the dataclasses describing that section (`ControlConfig`,
`SaveConfig`, `CatchConfig` and `DebuggerStartFrom`), from which the runtime
`ndsl.debug.debugger.Debugger` is built.
"""

import dataclasses
import importlib
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ndsl import ndsl_log
from ndsl.comm.mpi import MPIComm
from ndsl.config import NDSL_CONFIG

if TYPE_CHECKING:
    from ndsl.debug.debugger import Debugger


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
class CatchConfig:
    """Sub-configuration for catching NaNs, Inf or custom conditions after each write.

    Example YAML:

        catch:
            nan: False
            inf: True
            custom:
                # One-argument catch: catch bad values in `delp`
                - fields: [delp]
                  catch: my_module.bad_value
                # One-argument catch: catch bad values in `delp`, then catch bad values in `u`
                - fields: [delp, u]
                  catch: my_module.bad_value
                # Two-argument catch: catch bad values in the strict combination of `delp` and `u`
                - fields: [delp, u]
                  catch: my_module.catch_bad_delp_and_u_combination
    """

    nan: bool = False
    """Catch NaN values in any field."""

    inf: bool = True
    """Catch Inf values in any field."""

    custom: list[dict] = dataclasses.field(default_factory=list)
    """
    Custom field catch, e.g. `[{"fields": ["delp"], "catch": "my_mod.negative_value"}]`.

    Each `catch` is an import path to a callable whose behavior depends on its
    number of positional parameters:

    - one parameter, `catch(field) -> bool`: run on each field listed in `fields`
      independently (OR semantics, e.g. `delp` or `u`);
    - two parameters, `catch(field_a, field_b) -> bool`: run once on the strict
      combination of the listed fields (AND semantics, e.g. `delp` and `u`),
      requiring all of them to be present in the same call.

    When a catch returns True, the data is dumped and a RuntimeError is raised."""

    # Runtime data
    _resolved_custom_catches: list[tuple[list[str], Callable[..., bool], int]] = (
        dataclasses.field(default_factory=list)
    )

    def __post_init__(self) -> None:
        for custom_catch in self.custom:
            fields = list(custom_catch.get("fields", []))
            catch_path = custom_catch.get("catch", "")
            try:
                module_path, func_name = catch_path.rsplit(".", 1)
                catch_func = getattr(importlib.import_module(module_path), func_name)
            except (ValueError, ImportError, AttributeError) as e:
                ndsl_log.error(
                    f"[Debugger] Cannot load custom catch '{catch_path}': {e}"
                )
                continue
            arity = _check_arity(catch_func)
            if arity < 1 or (arity > 1 and len(fields) != arity) or not fields:
                ndsl_log.error(
                    f"[Debugger] Custom catch '{catch_path}' expects {arity} "
                    f"argument(s) but {len(fields)} field(s) were given: {fields}"
                )
                continue
            self._resolved_custom_catches.append((fields, catch_func, arity))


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


def _set_debugger_from_config() -> "Debugger | None":
    # lazy import: ndsl.debug.debugger imports the config dataclasses from this module
    from ndsl.debug.debugger import Debugger

    section = NDSL_CONFIG.DEBUG
    if section is None:
        return None

    debugger = Debugger(rank=MPIComm().Get_rank(), **section)
    ndsl_log.info("[NDSL Debugger] On")
    ndsl_log.info(f"[NDSL Debugger] Config:\n{section}")
    return debugger


_ndsl_debugger = _set_debugger_from_config()
"""Global NDSL debugger, set to None if no DEBUG section is configured"""


def get_debugger(*, force_reload: bool = False) -> "Debugger | None":
    """
    Retrieve the global debugger throughout the middleware.

    Configured via the `DEBUG` section of the central config and defaults to `None`
    if there is no configuration.

    Args:
        force_reload: Force reload the debugger from the current configuration.
    """
    if force_reload:
        global _ndsl_debugger
        NDSL_CONFIG.reload()
        _ndsl_debugger = _set_debugger_from_config()
    return _ndsl_debugger
