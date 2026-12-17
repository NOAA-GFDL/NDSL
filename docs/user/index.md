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
after changing the environment at runtime. Options are read as attributes of `NDSL_CONFIG`
under their internal name, e.g. `NDSL_CONFIG.LOGLEVEL`, while the environment variable and
the yaml key keep the external name (`NDSL_LOGLEVEL`).
See `ndsl_config.example.yaml` at the repository root for the full list of options.

```yaml
# ndsl_config.yaml
NDSL_LOGLEVEL: debug
ORCHESTRATION_BUILD_MODE: BuildAndRun
```

Two options are *sections*: their yaml key is the internal option name and their value a
nested mapping (native yaml types, no quotes needed). Sections have no environment
variable — the yaml file is the single source of truth for them. `OPTIMIZATION` configures
the full-program optimizer (interpreted by `OptimizationConfig`) and `DEBUG` the debugger —
the mere presence of a `DEBUG` section enables it:

```yaml
# ndsl_config.yaml
OPTIMIZATION:
  stree:
    enabled: true
    kernelize: true
DEBUG:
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
