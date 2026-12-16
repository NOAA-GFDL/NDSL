---
name: fortran-ndsl-upgrade-porting
description: Load when updating or debugging and existing port of Fortran to NDSL, GT4Py or DaCe code - covers correcting the DSL against a single Fortran source of truth, indexing conventions, stencil/API constraints, dead-code traps, and verification discipline.
---

# Fortran-to-Python Translation and Numerical Parity

## Purpose and use

Use this workflow to translate Fortran routines into Python, review an existing
port, build adapters for reference data, or investigate numerical differences.
It applies to ordinary Python/NumPy and compiled numerical frameworks; follow
framework-specific sections only when relevant.

Porting numerical Fortran to NDSL (GT4Py/DaCe) python. Applies to stencil
porting and correction in an existing port.

## IMPORTANT: Pre-requisite — ALWAYS ASK, NEVER SEARCH

1. You need the Fortran reference from the user. If the user has not given
   you a path or content for the reference Fortran file in their request,
   you MUST ask the user for it as your first action — before any file
   reads, greps, or searches. Do NOT search the filesystem, other repos,
   or the web for a Fortran file that might be the reference. Searching
   wastes time and can pick the wrong version. Ask: "Which Fortran file
   is the source of truth for this port?" and wait for the answer.
2. Do not do any porting work until the user has provided the reference
   and you have read the relevant subroutine end to end.
3. You can also use the previous version of the reference Fortran. Request
   it from the user but it is optional. If not given, feedback it to the user
   and carry forward.

## Working principles

- Preserve unrelated changes and respect the user's permitted files and
  repositories.
- Use existing tests and reference datasets first. Do not create new TRANSLATE
  tests unless requested or agreed upon.
- Treat the specified Fortran version as the behavioral reference. Do not
  silently fix its physics or algorithms while claiming translation parity.
  Separate intentional improvements from reference-compatible changes.
- Prefer small, independently validated changes over broad rewrites.
- Do not weaken validation thresholds or omit failing outputs to obtain a pass.
- Do not modify installed dependencies or bypass runtime guards to hide a design
  mismatch. Use documented testing/interoperability APIs.

## 1. Establishing the reference and execution contract

Identify and record:

- Exact Fortran revision, routine and entry point.
- Called helpers, module variables, included files and preprocessor branches.
- Precision/kind settings, compiler options, parallel execution and backend.
- Namelists, tables, configuration files and working-directory requirements.
- Corresponding Python entry point, dependencies and selected interpreter.
- Existing test command, reference data, and filters for cases/ranks/timesteps.
- Whether the goal is bitwise parity, ULP-bounded agreement, tolerance-based
  agreement, conservation, or intentional algorithmic modernization.

Read helper implementations rather than assuming their behavior from names,
signatures or comments. Extra unused arguments and reordered named arguments do
not, by themselves, establish a numerical difference.

## 2. Mapping state, inputs and outputs

Create an explicit mapping for every relevant field:

| Property | Questions to answer |
| --- | --- |
| Meaning | What physical or algorithmic quantity does it represent? |
| Direction | Input, output, in/out, scratch, diagnostic, or persistent state? |
| Shape | Which axes, staggered locations, bounds and halo regions apply? |
| Units | Are scaling factors or coordinate conversions required? |
| Type | Integer, logical, real kind, complex, character, or derived type? |
| Lifetime | Initialized by allocation, constructor, setup, or previous calls? |
| Mutation | Updated in place, accumulated, reset, or preserved unchanged? |
| Presence | Optional argument, unassociated pointer, or conditional export? |

## 3. Converting language semantics explicitly
### Array bounds and indexing

- Inspect declared bounds. Fortran arrays need not start at one: bounds may be
  zero, negative, configurable or inherited through argument association.
- For an axis whose Fortran lower bound is `L`, its element at index `i` maps to
  Python position `i - L`, subject to slicing and dummy-argument remapping.
- Fortran inclusive ranges differ from Python's exclusive slice stop.
- Confirm axis ordering, strides and contiguity at interfaces. Column-major
  storage does not imply that every logical array needs a transpose.
- Verify cell-centered versus interface fields, including extra edge elements,
  halos, vertical direction and absolute versus restricted-domain indices.
- Convert serialized indices once at the translation/configuration boundary.
  Document the Python convention and reverse the conversion for reference output.
- Copy reference configuration before conversion to avoid repeated shifts across
  calls. Audit all configuration producers, including production bridges.
- Preserve documented sentinel values deliberately; do not subtract one from a
  sentinel or replace it with zero unless that matches the intended contract.
- An index field used by cleanup and a restricted computation domain can encode
  the same boundary but still serve distinct purposes. Keep them consistent.

### Scalar and control-flow semantics

- Fortran `NINT` and Python `round` differ at ties: `NINT` rounds halfway away
  from zero; Python normally uses ties-to-even. A truncation-after-adding-0.5
  shortcut applies only to an appropriately constrained nonnegative domain.
- Check integer division, casts, overflow, exponentiation, logical operations,
  and distinctions such as `MOD` versus `MODULO`.
- Do not rely on Fortran logical expressions short-circuiting. Python and
  vectorized frameworks have different evaluation behavior.
- Preserve loop direction, dependencies, stopping conditions and iteration counts.
  Do not vectorize a sequential recurrence as independent updates.
- Match mutation order and aliasing. Python views, references and temporary
  copies can change behavior relative to Fortran argument association.
- Check optional arguments, pointer association, allocation and module/`SAVE`
  state. Uninitialized storage must not be assumed zero.
- Preserve string and logical conventions at foreign-function interfaces.

## 4. Matching numerical behavior

Compare source formulas term by term:

- Constant values, units, precision and literal kinds.
- Parenthesization and arithmetic evaluation order.
- Intermediate rounding: a double-precision helper result may be assigned back
  to a single-precision Fortran variable before later calculations.
- Fused multiply-add, reassociation, fast-math and compiler optimization flags.
- Reduction order, thread/rank decomposition and deterministic execution.
- Table generation, interpolation, bounds handling and saturation/lookup options.
- Conditional thresholds, clipping order, cleanup order and convergence criteria.
- Runtime configuration versus hard-coded defaults in shared helpers.

Common translation mistakes include applying a unit conversion twice, using a
neighboring species in a mass/heat update, skipping an `else` path over part of a
domain, or selecting a default parameterization instead of the configured one.

When shared helper behavior changes, inspect all callers. Preserve existing
defaults where appropriate and pass configuration explicitly for the target
routine rather than changing global behavior accidentally.

### Audit precision at assignments and function boundaries

- Establish the actual compiler kind settings first; default `REAL` is not
  universally float32. Record the kinds of literals, operands, local variables,
  dummy arguments and function results, not just stored input/output fields.
- Match expression evaluation precision separately from destination precision.
  A mixed-kind expression can evaluate in a wider kind and then round on
  assignment to a default-REAL temporary. Preserve that rounding before the
  temporary is reused; rounding only the final field is not equivalent.
- An unsuffixed real literal has default-real precision even when initializing
  a wider variable. For a float32 default, `real(kind=r8) :: x = 0.1` widens the
  already-rounded default-real value; it is not equivalent to a double-precision
  `0.1` literal. Mirror this with explicit default-kind then wider-kind casts.
- Audit helper entry and exit independently. Python annotations alone do not
  enforce casts, and stencil helpers may be inlined with inferred types. Match
  explicit Fortran conversions, caller temporaries, helper-local assignments and
  declared result kinds where they round values. Do not assume Fortran silently
  converts mismatched actual/dummy argument kinds: an ordinary explicit-interface
  call generally requires matching kinds.
- Intrinsics such as `exp`, `log` and `sqrt` depend on operand kind. Python math
  functions and NumPy scalar promotion can differ from Fortran; inspect actual
  intermediate dtypes, especially when mixing Python scalars with NumPy scalars.
- Inspect newly generated backend code when inference is uncertain. Check
  `float` versus `double`, explicit casts, literal kinds, helper return values
  and temporary declarations. An inactive branch can widen a shared temporary;
  a passing active branch does not certify precision in other configurations.

## 5. Separating construction, setup and execution

Constructing a Python object may allocate fields and compile kernels without
executing numerical setup. Identify those stages separately.

For an independent phase test:

1. Normalize copied reference configuration and initialize required components.
2. Allocate externally accessible test storage through the framework's supported
   APIs and initialize every field that the selected phase reads.
3. Load phase-boundary state and derived fields.
4. Reproduce only preparation included inside the reference phase boundary.
5. Execute only the selected phase, not a full driver that reruns earlier stages.
6. Collect the complete output contract and restore reference representations.

Do not rerun setup that overwrites serialized inputs, repeats source increments,
or destroys the snapshots needed for output tendencies. Conversely, skipping
setup means any fields it normally initializes must be supplied explicitly.

## New Implementations in DSL against Fortran reference

The Fortran reference file is the single source of truth.
Read the relevant subroutine in the reference
end to end.

1. Derive what the Fortran actually computes on the code path the test
   exercises.
2. Check whether an upstream call is *commented out* before porting/keeping
   it.
3. A stencil that exists but is never called (or writes to a field nobody
   reads) can hide a real bug — trace the consumer of every output.
4. Check which code path is exercised. Demand a configuration
   or a namelist from the user. When unclear, request information which
   configuration is being run from the user.


## Indexing conventions (load-bearing)

- Port fields are 0-based; Fortran is 1-based. Level `k` in Fortran is index
  `k-1`; interface `k` is `k` in `K_INTERFACE_DIM` fields.
- Established mappings: port `pe[m]` = Fortran `pe(i,m+1,j)` (`pe[0]` = ptop,
  via `edge_pe`); port `pem[k]` = Fortran `pem(i,k+1,j)`. Derive these on
  paper before writing offsets like `[0,0,1]`, and write the derivation in a
  comment — wrong offsets compile fine and fail only numerically.
- Interface (npz+1) fields need `domain add=(2,2,1)`, not `(2,2,0)`; a
  surface-pressure write at `k=npz` is silently dropped with the wrong
  domain.
- Time-step scalars: `rdt = 1/dt` with `dt = bdt/n_split` — express as
  `Float(1.0) / dt_acoustic_substep`, do not re-derive from k_split.

## Stencil constraints (gt4py/DaCe)

- The DSL forbids writing to an offset except for K when using the FORWARD
  or BACKWARD computation order. If need be re-derive the fortran to match
  this limitation
- PARALLEL computation is the default behavior, only change when'
  the algorithmics cannot be satisfied with a PARALLEL computation
  (e.g. race conditions around read and write with combination with offsets)
- Read with offset after write is forbidden. Break the computation in two
  rather than using FORWARD or BACKWARD. Maximize PARALLEL usage at all time.
- Vertical accumulation over k (cumulative sums) must use
  `computation(FORWARD)` with `interval(0, 1)` (first level init) and
  `interval(1, None)` (propagate), writing through a 2D temp field. You
  cannot accumulate in a PARALLEL stencil.
- gtfunction locals with offset reads work but are the first thing to
  suspect when DaCe fails to lower a stencil.
- Splitting a `[..., 3]` vector Quantity into 2D component Quantities: use a
  full-buffer getitem `quantity[:, :, n]` plus
  `quantity.np.ascontiguousarray`, reusing `metadata.n_halo` (precedent:
  `GridData._fC_from_data`, `adv_pe.cartesian_component`).
- `stencil_factory.from_dims_halo` is preferred over `from_origin_domain`;
  use `compute_halos=(1, 1, 0)` when a stencil reads one halo cell in i/j
  (e.g. `pin = pem[0,0,1]` needs pem halos computed).
- Edge stencils with a singleton i-dimension need an explicit origin
  override.. Corner stencils get origins via `_idx.origin_compute()`
  with `iec+1` / `jec+1` and `_exclude_tile_edges`.
- Carry over scientific or implementation comments from the Fortran if they are
  relevant.
- Do not use `_external_` for constants that come from the configuration
  or namelist; use stencil arguments instead. `_external_` is for constants
  that are truly external to the model (e.g. a physical constant like `pi`).

## Verification without running (tests forbidden in some sessions)

- In a first step, verify the validity of the implementation by running a
  "smoke test": Write a test-file under `tests/implementation` that
  instantiates the newly written class, generates a state and locals and passes
  them in. In this first step, we are not concerned with the correctness of the
  implementation, but only with the fact that it runs without errors. If this
  test fails, you have a bug in your implementation and you need to fix it
  before proceeding.
- `python3 -c "import ast; ast.parse(...)"` is static analysis, allowed; it
  only catches syntax errors, not stencil-lowering failures.
- When you cannot execute, say so explicitly and name the DaCe risk spots
  (offset reads in gtfunctions, component splits, `compute_halos`) so the
  user knows where failures will surface first.
- Write the Fortran source mapping into a new file named
  `fortran_port__<short_topic>.md`for every behavioral change,
  with line numbers from the reference file. Structure this file with a table
  containing the columns `Content`, `Fortran line`, `Fortran File`, `DSL line`,
  `DSL File`, and `Notes`. The `Content` column should describe the part of
  the code, while the `Fortran line` and `DSL line` columns should indicate the
  corresponding line numbers in the Fortran and DSL files and their filenames,
  respectively. The `Notes` column can be used for any additional comments or
   explanations regarding the porting process.

## Git discipline

- Never commit on your own initiative — not even after a completed
  multi-phase implementation. Porting work stays as uncommitted changes in
  the working tree; the user reviews and commits. Commit only when the user
  explicitly asks for a commit in the current request.
- At the end of a plan implementation you may *prepare* a commit for the
  user: write the full commit message as a fenced code block in markdown
  (subject line + body, Fortran line references included) and feed it back
  to the user so they can review, adjust, and run `git commit` themselves.
  Do not stage or run `git commit` — only present the message.
- Persist the commit preparation in a repo-root markdown file named
  `commit_prep__<short_topic>.md` (e.g.
  `commit_prep__remapping_upgrade_GEOS_11_10_2.md`) containing the files
  to stage (with unrelated working-tree changes explicitly excluded), the
  full commit message in a fenced block, and suggested
  `git add`/`git commit` commands. State at the top of the file that
  nothing has been staged or committed. Also give the user the commit
  subject line as the title in the response.
