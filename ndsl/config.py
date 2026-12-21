"""
Centralized configuration for NDSL.

Everything is resolved once, at load time, into the global `NDSL_CONFIG` instance
of `Config`. The machinery (descriptors, section bases, yaml/environment
resolution) lives in `ndsl/internal/config_helpers.py`; this module only declares
the options, readable from the top.

The YAML file is looked up at the path given by the `NDSL_CONFIG` environment
variable, or as `ndsl_config.yaml` in the current working directory. Every yaml key
is the lowercase internal name of the option or section (e.g. `logging:`), while
environment variables keep their external names (e.g. `NDSL_LOGLEVEL`). The file
holds:

- scalar options as a flat mapping of option names to values,
- sections under their option name, either:
    - structured sections (`logging`, `runtime`, `build`): a mapping of leaf names to
        values; each leaf is a declared option with its own type, default and env var,
    - free-form sections (`optimization`, `debug`): a nested mapping in native yaml
        types, interpreted by the consumer (no env var: the yaml file is their single
        source of truth).

```yaml
version: 2027.01.00
test_n_threshold_samples: 0
logging:
    level: debug
    all: true
runtime:
    unsafe_mode: false
build:
    orchestration_build_mode: BuildAndRun
    literal_precision: "64"
optimization:
    stree: {enabled: true, kernelize: true}
debug:
    save: {dir_name: ./debug_out, save_all: true}
```

A JSON schema for this file is available at `ndsl_config.schema.json` (repository
root) for editor/CI validation.

The top-level `version` key stamps the configuration format: it always exists in
the resolved configuration (defaulted to `CONFIG_VERSION` when absent from the
yaml file) and is checked against `CONFIG_VERSION` at load/reload time — a
mismatch raises a `ValueError`.

Resolution order for each scalar option / section leaf, highest precedence first:
1. The environment variable itself.
2. The YAML configuration file.
3. The default declared in the option's `ReadOnlyOption`.

Call `NDSL_CONFIG.reload()` to re-resolve everything, e.g. after changing
`NDSL_CONFIG` or an option environment variable at runtime.

Call `NDSL_CONFIG.save()` to write the in-memory (resolved) configuration back to a
yaml file (the loaded file, or `ndsl_config.yaml` in the current working
directory).

The `ndsl-save-config` tool (`ndsl/save_config.py`) is a thin wrapper around `NDSL_CONFIG.save()`.
"""

from ndsl.internal.config_helpers import (
    BaseConfig,
    ConfigSection,
    ReadOnlyOption,
    Section,
    SectionOption,
)

CONFIG_VERSION = "2027.01.00"
"""Current version of the NDSL configuration format."""


class LoggingSection(Section):
    """Logging options, yaml section `logging`."""

    level = ReadOnlyOption(str, default="info", env_var="NDSL_LOGLEVEL")
    """Log level for the output. Choose between debug, info, warning, error, critical."""

    all = ReadOnlyOption(bool, default=False, env_var="NDSL_LOG_ALL")
    """Always log on all ranks in case of a multi-rank execution"""


class RuntimeSection(Section):
    """Runtime behavior options, yaml section `runtime`."""

    unsafe_mode = ReadOnlyOption(bool, default=False, env_var="NDSL_UNSAFE_MODE")
    """Cache buffer incoming to runtime code and never check for their validity again.
    This is faster but will silently fail if input buffers are swapped between calls"""

    record_orchestration = ReadOnlyOption(
        bool, default=False, env_var="NDSL_RECORD_ORCHESTRATION"
    )
    """Record execution (inputs, outputs) if the backend used is `orch:X`"""


class BuildSection(Section):
    """Build and orchestration options, yaml section `build`."""

    literal_precision = ReadOnlyOption(
        str, default="64", env_var="NDSL_LITERAL_PRECISION"
    )
    """Default precision for literal and generic Float/Int types"""

    compiler_silence = ReadOnlyOption(
        bool, default=False, env_var="NDSL_COMPILER_SILENCE"
    )
    """Silence all generic compiler warnings, e.g. -w"""

    constants = ReadOnlyOption(str, default="UFS", env_var="NDSL_CONSTANTS")
    """Common physical constants. Values are GFDL, UFS and GEOS"""

    stree_opt = ReadOnlyOption(bool, default=False, env_var="NDSL_STREE_OPT")
    """Enable experimental schedule tree optimization pipeline"""

    dace_force_sync_gpu = ReadOnlyOption(
        bool, default=False, env_var="NDSL_DACE_FORCE_SYNC_GPU"
    )
    """Force a GPU-wide sync after each kernels. Good to debug race conditions and/or GPU failures"""

    orchestration_build_mode = ReadOnlyOption(
        str, default="BuildAndRun", env_var="ORCHESTRATION_BUILD_MODE"
    )
    """Build mode for the orch:X backend. Options are Build, BuildAndRun and Run"""

    verbose_orchestration = ReadOnlyOption(
        bool, default=False, env_var="NDSL_VERBOSE_ORCHESTRATION"
    )
    """Verbose the optimization pipeline applied on orch:X backends"""

    verbose_schedule_tree_optimizations = ReadOnlyOption(
        bool, default=False, env_var="NDSL_VERBOSE_SCHEDULE_TREE_OPTIMIZATIONS"
    )
    """Verbose the schedule tree optimizations applied on orch:X backends"""

    gt_cache_dir_name = ReadOnlyOption(str, default="", env_var="GT_CACHE_DIR_NAME")
    """GT4Py cache directory"""


class Config(BaseConfig):
    """The NDSL configuration, see the module docstring.

    Class attributes declare the options; on the `NDSL_CONFIG` instance the same
    attributes return the resolved runtime values.
    """

    version = ReadOnlyOption(str, default=CONFIG_VERSION, env_var="")
    """Version of the configuration format, checked against `CONFIG_VERSION` at
    load/reload time (mismatch raises `ValueError`). Always resolved (defaults to
    `CONFIG_VERSION`); yaml file only, no environment variable."""

    logging: SectionOption[LoggingSection] = SectionOption(LoggingSection)
    """Logging options, e.g. `NDSL_CONFIG.logging.level`"""

    build: SectionOption[BuildSection] = SectionOption(BuildSection)
    """Build and orchestration options, e.g. `NDSL_CONFIG.build.orchestration_build_mode`"""

    runtime: SectionOption[RuntimeSection] = SectionOption(RuntimeSection)
    """Runtime behavior options, e.g. `NDSL_CONFIG.runtime.unsafe_mode`"""

    debug = ConfigSection(default=None)
    """Debugger settings (nested mapping), interpreted by `ndsl.debug`. `None` (the
    default) means no debugger; the yaml file is the only source for this section."""

    optimization = ConfigSection(default={})
    """Full-program optimization settings (nested mapping), interpreted by
    `OptimizationConfig`. The yaml file is the only source for this section."""

    test_n_threshold_samples = ReadOnlyOption(
        int, default=0, env_var="NDSL_TEST_N_THRESHOLD_SAMPLES"
    )
    """When a translate test fails, re-run the test with N noise-variation inputs for further debugging"""

    def reload(self) -> None:
        """Re-resolve all options, then check the version stamp.

        Raises:
            ValueError: if the resolved `version` does not match `CONFIG_VERSION`.
        """
        super().reload()
        if self.version != CONFIG_VERSION:
            raise ValueError(
                f"NDSL configuration version mismatch: '{self.config_file}' "
                f"declares version '{self.version}' but this NDSL version expects "
                f"'{CONFIG_VERSION}'. Update the 'version' key of the "
                f"configuration file."
            )


NDSL_CONFIG = Config()
"""Global NDSL configuration, resolved once at import. Call `.reload()` to re-resolve."""
