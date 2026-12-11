---
name: fortran-ndsl-upgrade-porting
description: Load when updating or debugging and existing port of Fortran to NDSL, GT4Py or DaCe code - covers correcting the DSL against a single Fortran source of truth, indexing conventions, stencil/API constraints, dead-code traps, and verification discipline.
---

# NDSL porting rules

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

## Correcting the DSL against one Fortran source of truth

The Fortran reference file is the single source of truth. Do not rely on a
diff between two reference versions or on assumptions about what "changed" —
those may not exist. Instead, read the relevant subroutine in the reference
end to end and compare it line by line against the port:

1. Re-derive what the Fortran actually computes on the code path the test
   exercises. Guards may have no counterpart in the port (e.g. a
   `hydrostatic .and.` guard in front of an omega block — the port had the
   data but never computed the result on the non-hydrostatic path).
2. Check whether an upstream call is *commented out* before porting/keeping
   it (`fv_dynamics`'s `omga = delp/delz*w` is dead upstream; keeping it
   actively corrupted results because it overwrote the computed omga).
3. A stencil that exists but is never called (or writes to a field nobody
   reads) can hide a real bug — trace the consumer of every output.
4. Check which code path is exercise. Demand from the user a configuration
   or a namelist. When unclear, request from the user which configuration
   is being run.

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

## Verification without running (tests forbidden in some sessions)

- `python3 -c "import ast; ast.parse(...)"` is static analysis, allowed; it
  only catches syntax errors, not stencil-lowering failures.
- When you cannot execute, say so explicitly and name the DaCe risk spots
  (offset reads in gtfunctions, component splits, `compute_halos`) so the
  user knows where failures will surface first.
- Write the Fortran source mapping into a new file named
  `fortran_port__<short_topic>.md`for every behavioral change,
  with line numbers from the reference file.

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
