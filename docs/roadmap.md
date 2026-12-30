# Roadmap

We are building NDSL in the open. On this page we'll start to share our public roadmap. This allows you to track our progress and see what's coming in the future. Head over to the [community section](./community.md) for discussions, questions, collaboration opportunities, and development updates.

## 2027.01.x

- :robot: Updated agentic workflows skills
- :robot: Extended code generation

## 2026.12.x

- :robot: Agentic workflows / skills
    - port code from Fortran to NDSL
    - upgrade an existing NDSL port to a new Fortran reference
    - allow users to bring their custom `.USER_AGENTS.md`
- :battery: More science included
    - :sparkles: `CubedToLatLon` with 2nd order interpolation
    - :sparkles: More metric terms
        - `ec1` / `ec2`: x/y/z cartesian unit vectors at cell centers
        - `en1` / `en2`: x/y/z cartesian unit normals on edges
    - :beetle: Fixes for mix-precision runs
- :gear: Debugger gets a re-work with: NaN/Info catch, custom catcher, better control
    on the application of the debugger, clean up config.
- :beetle: Fixed compiler flags for arm-based MacOS hardware
- :beetle: updated DaCe & GT4py to fix regression found with `pace`'s baroclinic test case

## 2026.11.x

- :sparkles: Support for nested grids
- :sparkles: Allow usage of NDSL types (`Int`, `Float`) inside stencils
- :snake: Support for python 3.14

## 2026.10.x

- :rocket: Heavy CPU optimizations
- :gear: Introducing `DaceExecutable` as basis for performance profiling
- :gear: use `uv` for dependency management

## 2026.08.x

- :sparkles: Support for (integer) enum types in stencil code
- :sparkles: Support for `gcc-16`
- :rocket: Handle off-grid conditionals when merging cartesian axis
- :rocket: Avoid allocation of temporaries inside loops
- :beetle: Register data dimension fields with NDSL `Int` type
- :construction: Guard usage of `Local`s in non-orchestrated code paths
- :snake: Drop support for python 3.11
