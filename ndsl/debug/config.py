"""
This module provides configuration for the global debugger via `get_debugger`.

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
"""

from ndsl import ndsl_log
from ndsl.comm.mpi import MPIComm
from ndsl.config import NDSL_CONFIG
from ndsl.debug.debugger import Debugger


def _set_debugger_from_config() -> Debugger | None:
    section = NDSL_CONFIG.DEBUG
    if section is None:
        return None

    debugger = Debugger(rank=MPIComm().Get_rank(), **section)
    ndsl_log.info("[NDSL Debugger] On")
    ndsl_log.info(f"[NDSL Debugger] Config:\n{section}")
    return debugger


_ndsl_debugger = _set_debugger_from_config()
"""Global NDSL debugger, set to None if no DEBUG section is configured"""


def get_debugger(*, force_reload: bool = False) -> Debugger | None:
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
