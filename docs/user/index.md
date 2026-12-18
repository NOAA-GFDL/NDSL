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
after changing the environment at runtime. Every yaml key is the lowercase internal name of
the option, e.g. `test_n_threshold_samples`, read as `NDSL_CONFIG.test_n_threshold_samples`;
the environment variable keeps its external name (`NDSL_TEST_N_THRESHOLD_SAMPLES`).
See `ndsl_config.schema.json` at the repository root for the full list of options: it is a
JSON schema describing every key, type and default, usable for editor and CI validation of
your `ndsl_config.yaml` (e.g. via the `yaml-language-server` schema association).

```yaml
# ndsl_config.yaml
test_n_threshold_samples: 0
```

Related options are grouped into *sections*, keyed by the internal section name. Structured
sections (`logging`, `runtime`, `build`) hold a mapping of leaf names; each leaf keeps its own
environment variable, which overrides the yaml value. They are read as attributes of the
section, e.g. `NDSL_CONFIG.logging.level`:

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

Two sections are *free-form*: their value is a nested mapping (native yaml types, no quotes
needed) interpreted by the consumer, and they have no environment variable — the yaml file
is the single source of truth for them. `optimization` configures the full-program optimizer
(interpreted by `OptimizationConfig`) and `debug` the debugger — the mere presence of a
`debug` section enables it:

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

### Literal precision (float/int)

Unspecified integer and floating point literals (e.g. `42` and `3.1415`) default to 64-bit precision. This can be changed with the `NDSL_LITERAL_PRECISION` option (environment variable or yaml file, see above).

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

The behavior of the full program optimizer is controlled by `ORCHESTRATION_BUILD_MODE`. Valid values are:

`Python`

:   The default. Disables full program optimization and only accelerates stencil code.

`Build`

:   Build the program, then exit. This mode is only available for backends `dace:gpu` and `dace:cpu`.

`BuildAndRun`

:   Build the program, then run it immediately. This mode is only available for backends `dace:gpu` and `dace:cpu`.

`Run`

:   Load a pre-compiled program and run it. Fails if the pre-compiled program can not be found. This mode is only available for backends `dace:gpu` and `dace:cpu`.
