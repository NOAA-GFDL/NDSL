"""
This module provides configuration for the global debugger via `get_debugger`.

When loading, the path to the configuration file is resolved through `ndsl.config`.
The configuration file is a yaml file of the shape

```yaml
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
"""

import os
import warnings

import yaml

from ndsl import ndsl_log
from ndsl.comm.mpi import MPIComm
from ndsl.config import NDSL_CONFIG
from ndsl.debug.debugger import Debugger


def _set_debugger_from_config() -> Debugger | None:
    config_path = NDSL_CONFIG.DEBUG_CONFIG
    if not os.path.exists(config_path):
        if config_path != "":
            warnings.warn(
                f"NDSL_DEBUG_CONFIG set but path {config_path} does not exists",
                RuntimeWarning,
                stacklevel=2,
            )
        return None

    with open(config_path) as file:
        config_dict = yaml.load(file.read(), Loader=yaml.SafeLoader)

    debugger = Debugger(rank=MPIComm().Get_rank(), **config_dict)
    ndsl_log.info("[NDSL Debugger] On")
    ndsl_log.info(f"[NDSL Debugger] Config:\n{config_dict}")
    return debugger


_ndsl_debugger = _set_debugger_from_config()
"""Global NDSL debugger, set to None if NDSL_DEBUG_CONFIG is unset"""


def get_debugger(*, force_reload: bool = False) -> Debugger | None:
    """
    Retrieve the global debugger throughout the middleware.

    Configured via `NDSL_DEBUG_CONFIG` and defaults to `None` if there is no configuration.

    Args:
        force_reload: Force reload the debugger from the current configuration.
    """
    if force_reload:
        global _ndsl_debugger
        NDSL_CONFIG.reload()
        _ndsl_debugger = _set_debugger_from_config()
    return _ndsl_debugger
