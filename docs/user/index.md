# Usage documentation

This part of the documentation is geared towards users of NDSL.

## Up and running

See our [quickstart guide](../install_ndsl.md) on how to get up and running.

## Configuration

NDSL tries to have sensible defaults. In cases you want tweak something, here are some pointers:

### Configuration file

All NDSL options can be set through environment variables, or centralized in a yaml file.
The yaml file is looked up at the path given by the `NDSL_CONFIG` environment variable, or as
`ndsl_config.yaml` in the current working directory. Everything is resolved once at load time
into `ndsl.config.NDSL_CONFIG`; environment variables take precedence over the yaml file,
which takes precedence over the built-in defaults. Call `NDSL_CONFIG.reload()` to re-resolve
after changing the environment at runtime. Options are read-only on `NDSL_CONFIG`: to change
a value, set the environment variable or edit the yaml file, then reload. Unknown keys in the
yaml file trigger a warning and are ignored.

Every yaml key is the lowercase internal name of the option or section, read back as the same
attribute path on `NDSL_CONFIG`; environment variables keep their external (uppercase) names.
Three kinds of entries exist:

- **Scalar options** sit at the top level of the yaml file:

  ```yaml
  # ndsl_config.yaml
  test_n_threshold_samples: 0
  ```

- **Structured sections** (`logging`, `runtime`, `build`) group related options under one key,
  each leaf keeping its own environment variable, which overrides the yaml value. They are
  read as attributes of the section, e.g. `NDSL_CONFIG.logging.level`:

  ```yaml
  # ndsl_config.yaml
  logging:
    level: debug
    all: true
  runtime:
    unsafe_mode: false
  build:
    orchestration_build_mode: BuildAndRun
    literal_precision: "64"
  ```

- **Free-form sections** (`optimization`, `debug`) hold a nested mapping in native yaml types,
  interpreted by their consumer (`OptimizationConfig` and `ndsl.debug` respectively). They have
  no environment variable — the yaml file is the single source of truth for them. The mere
  presence of a `debug` section enables the debugger:

  ```yaml
  # ndsl_config.yaml
  optimization:
    stree:
      enabled: true
      kernelize: true
  debug:
    save: {dir_name: ./debug_out, save_all: true}
    catch: {nan: true, inf: true}
  ```

### Options overview

The machine-readable source of truth is `ndsl_config.schema.json` (see below); here is the
summary. Leaf keys are nested under their section, e.g. `logging.level`.

| yaml key | environment variable | default | meaning |
|---|---|---|---|
| `version` | — (yaml only) | `2027.01.00` | configuration format version, checked at load/reload time (mismatch raises `ValueError`) |
| `test_n_threshold_samples` | `NDSL_TEST_N_THRESHOLD_SAMPLES` | `0` | re-run a failing translate test with N noise-variation inputs |
| `logging.level` | `NDSL_LOGLEVEL` | `info` | log level: debug, info, warning, error, critical |
| `logging.all` | `NDSL_LOG_ALL` | `false` | log on all MPI ranks instead of rank 0 only |
| `runtime.unsafe_mode` | `NDSL_UNSAFE_MODE` | `false` | skip the argument hash check in the orchestrated cache |
| `runtime.record_orchestration` | `NDSL_RECORD_ORCHESTRATION` | `false` | record orchestrated calls (inputs/outputs) for blind replay |
| `build.literal_precision` | `NDSL_LITERAL_PRECISION` | `"64"` | default precision for literals, also forwarded to GT4Py (`32` or `64`) |
| `build.compiler_silence` | `NDSL_COMPILER_SILENCE` | `false` | silence generic compiler warnings (e.g. `-w`) |
| `build.constants` | `NDSL_CONSTANTS` | `UFS` | physical constants version: `GFDL`, `UFS` or `GEOS` |
| `build.stree_opt` | `NDSL_STREE_OPT` | `false` | enable the experimental schedule tree optimization pipeline |
| `build.dace_force_sync_gpu` | `NDSL_DACE_FORCE_SYNC_GPU` | `false` | force a GPU-wide sync after each kernel (debugging) |
| `build.orchestration_build_mode` | `ORCHESTRATION_BUILD_MODE` | `BuildAndRun` | orch:X build mode: `BuildAndRun`, `Build` or `Run` |
| `build.verbose_orchestration` | `NDSL_VERBOSE_ORCHESTRATION` | `false` | verbose the orch:X optimization pipeline |
| `build.verbose_schedule_tree_optimizations` | `NDSL_VERBOSE_SCHEDULE_TREE_OPTIMIZATIONS` | `false` | verbose the schedule tree optimizations |
| `build.gt_cache_dir_name` | `GT_CACHE_DIR_NAME` | `""` | GT4Py cache directory (empty means `.gt_cache_{rank:06d}`) |
| `optimization` | — (yaml only) | `{}` | free-form full-program optimization settings, see `OptimizationConfig` |
| `debug` | — (yaml only) | `unset` | free-form debugger settings; presence enables the debugger, see `ndsl.debug` |

### Configuration version and saving

The top-level `version` key stamps the configuration format. It always exists in the
resolved configuration — when absent from the yaml file it defaults to the current version
(`ndsl.config.CONFIG_VERSION`, currently `2027.01.00`) — and is checked against it at load
and reload time: a file declaring a different version raises a `ValueError`, as it may have
been written for another NDSL release.

`NDSL_CONFIG.save()` writes the in-memory (resolved) configuration back to a yaml file,
including the version stamp. Without arguments it overwrites the loaded configuration file,
or creates `ndsl_config.yaml` in the current working directory if none was loaded; pass a path
to write elsewhere. This is useful to materialize the effective configuration (defaults plus
environment overrides) for inspection or reproduction:

```python
from ndsl.config import NDSL_CONFIG

NDSL_CONFIG.save("effective_config.yaml")
```

The `ndsl-save-config` tool is a thin wrapper around `NDSL_CONFIG.save()`: it writes the
current in-memory configuration (defaults plus the ambient yaml file plus environment
overrides) to a yaml file. Run it from a neutral directory to obtain the pure defaults.
It writes `./ndsl_config.yaml` by default, accepts a path to write elsewhere, and
`--force` to overwrite an existing file:

```bash
ndsl-save-config [path] [--force]
```

### Validating your configuration file

`ndsl_config.schema.json` at the repository root is a JSON schema (draft 2020-12) describing
every key, type, enum value and default of the configuration file. Use it to get completion
and validation in your editor, or in CI:

- **Editor (yaml-language-server, e.g. VS Code with the YAML extension):** put the modeline
  at the top of your config file:

  ```yaml
  # yaml-language-server: schema=ndsl_config.schema.json
  logging:
    level: debug
  ```

  or associate the schema globally in your settings:

  ```json
  "yaml.schemas": {
    "./ndsl_config.schema.json": ["ndsl_config.yaml"]
  }
  ```

- **CI / scripts:** validate with the `jsonschema` python package:

  ```python
  import json

  import jsonschema
  import yaml

  schema = json.load(open("ndsl_config.schema.json"))
  config = yaml.safe_load(open("ndsl_config.yaml"))
  jsonschema.validate(config, schema)
  ```

### Literal precision (float/int)

Unspecified integer and floating point literals (e.g. `42` and `3.1415`) default to 64-bit precision. This can be changed with the `build.literal_precision` yaml key or the `NDSL_LITERAL_PRECISION` environment variable (see above).

For mixed precision code, you can specify the "hard coded" precision with type hints and casts, e.g.

```python
with computation(PARALLEL), interval(...):
    # Either 32-bit or 64-bit depending on `NDSL_LITERAL_PRECISION`
    my_int = 42
    my_float = 3.1415

    # Always 32-bit
    my_int32: int32 = 42
    my_float32: float32 = 3.1415

    # Explicit 64-bit cast within otherwise unspecified calculation
    factor = 0.5 * float64(3.1415 + 2.71828)
```

### Full program optimizer

The behavior of the full program optimizer is controlled by the `build.orchestration_build_mode`
yaml key or the `ORCHESTRATION_BUILD_MODE` environment variable. Valid values are:

`Python`

:   The default. Disables full program optimization and only accelerates stencil code.

`Build`

:   Build the program, then exit. This mode is only available for backends `dace:gpu` and `dace:cpu`.

`BuildAndRun`

:   Build the program, then run it immediately. This mode is only available for backends `dace:gpu` and `dace:cpu`.

`Run`

:   Load a pre-compiled program and run it. Fails if the pre-compiled program can not be found. This mode is only available for backends `dace:gpu` and `dace:cpu`.

The detailed optimization passes are configured through the free-form `optimization` section
(see `OptimizationConfig` in `ndsl/dsl/optimization_config.py` for the available keys).
