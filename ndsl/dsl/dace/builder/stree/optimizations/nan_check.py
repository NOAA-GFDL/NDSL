"""Insert a NaN-detection tasklet after every tasklet, checking all its outputs."""

import copy

import numpy as np
import sympy
from dace import nodes
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.subsets import Indices, Range

from ndsl import ndsl_log
from ndsl.dsl.dace.builder.stree.common import CARTESIAN_AXIS_SYMBOLS

_CARTESIAN_SYMBOL_NAMES = {axis.as_str() for axis in CARTESIAN_AXIS_SYMBOLS}
_TASKLET_INPUT_CONTEXT = list[tuple[str, str, Range | Indices | None, tuple[int, ...]]]


def _cartesian_symbols_in_scope(node: tn.ScheduleTreeNode) -> list[str]:
    """Cartesian axis symbols (`__i`, `__j`, `__k`) bound by the scopes
    enclosing `node`, outermost first. Empty when not inside a stencil."""
    per_scope: list[list[str]] = []
    parent = node.parent
    while parent is not None:
        if isinstance(parent, tn.MapScope):
            per_scope.append(
                [p for p in parent.node.map.params if p in _CARTESIAN_SYMBOL_NAMES]
            )
        elif isinstance(parent, tn.ForScope):
            var = parent.loop.loop_variable
            if var in _CARTESIAN_SYMBOL_NAMES:
                per_scope.append([var])
        parent = parent.parent
    # Innermost scope first -> reorder to outermost first, keeping each map's
    # own parameter order.
    symbols: list[str] = []
    for scope_params in reversed(per_scope):
        symbols.extend(scope_params)
    return symbols


def _is_floating_point(root: tn.ScheduleTreeRoot, name: str) -> bool:
    """Returns True if the container `name` holds floating point values."""
    container = root.containers.get(name)
    if container is None or container.dtype is None:
        return False
    np_dtype = getattr(container.dtype, "type", None)
    if np_dtype is None:
        return False
    return bool(np.issubdtype(np_dtype, np.floating))


def _is_single_point(start: object, end: object, step: object) -> bool:
    """True if the range denotes a single element.

    Covers both the half-open single element `[s, s + step)` and DaCe's
    single-index convention `(s, s, step)`.
    """
    try:
        delta = sympy.simplify(sympy.sympify(end) - sympy.sympify(start))
        return bool(delta == 0 or delta - sympy.sympify(step) == 0)
    except Exception:
        return False


def _context_access(
    connector: str,
    subset: Range | Indices | None,
    shape: tuple[int, ...],
    loop_vars: dict[int, str],
) -> str:
    """Access expression for an input of the checked tasklet, reusing the
    output's loop variables for ranged dimensions so the reported input value
    corresponds to the same element as the NaN."""
    subscripts = []
    for d, dim_size in enumerate(shape):
        if isinstance(subset, Indices):
            continue
        if isinstance(subset, Range):
            start, end, step = subset.ranges[d]
        else:
            start, end, step = 0, dim_size, 1
        if _is_single_point(start, end, step):
            # Single-point dimension: the connector is scalar along it.
            continue
        # Ranged dimension: index it with the output's loop variable when
        # available (same element), else with the range start.
        subscripts.append(loop_vars.get(d, str(start)))
    index = ", ".join(subscripts)
    return f"{connector}[{index}]" if subscripts else connector


def _check_code(
    field_name: str,
    connector: str,
    subset: Range | Indices | None,
    shape: tuple[int, ...],
    context_inputs: _TASKLET_INPUT_CONTEXT | None = None,
    cartesian_symbols: list[str] | None = None,
    abort_on_nan: bool = True,
    tasklet_label: str = "",
) -> str:
    """Tasklet code printing a message for every element written through
    `connector` that is NaN, then aborting to exit early (if `abort_on_nan`).

    The message reports the cartesian position (`cartesian_symbols`, e.g.
    `__i, __j, __k` when inside a stencil; empty otherwise) and the values of
    the checked tasklet's inputs (`context_inputs` as (name, connector,
    subset, shape)) at the same element, to help trace where the NaN came
    from.

    A NaN is detected through the self-inequality `x != x`.

    A dimension covered by a single point (possibly symbolic) makes the
    connector scalar along that dimension, so it is not looped over nor
    subscripted, but still appears in the reported indices. Ranged
    dimensions are looped over with a `while` loop, so arbitrarily large
    fields are fully checked.
    """
    context_inputs = context_inputs or []
    cartesian_symbols = cartesian_symbols or []
    # Per dimension: ("point", index expression) or ("range", start, end, step).
    dims: list[tuple[str, str] | tuple[str, str, str, str]] = []
    for d, dim_size in enumerate(shape):
        if isinstance(subset, Indices):
            dims.append(("point", str(subset[d])))
            continue
        if isinstance(subset, Range):
            start, end, step = subset.ranges[d]
        else:
            start, end, step = 0, dim_size, 1
        if _is_single_point(start, end, step):
            dims.append(("point", str(start)))
        else:
            dims.append(("range", str(start), str(end), str(step)))

    lines: list[str] = []
    indent = ""
    loop_vars: dict[int, str] = {}
    subscripts: list[str] = []
    logical: list[str] = []
    for d, dim in enumerate(dims):
        if dim[0] == "point":
            logical.append(dim[1])
            continue
        _, start, end, step = dim  # type: ignore
        var = f"_nan_d{d}"
        try:
            descending = int(step) < 0
        except (TypeError, ValueError):
            descending = False
        cmp = ">" if descending else "<"
        lines.append(f"{indent}{var} = {start}")
        lines.append(f"{indent}while {var} {cmp} {end}:")
        indent += "    "
        loop_vars[d] = var
        subscripts.append(var)
        logical.append(var)

    index = ", ".join(subscripts)
    access = f"{connector}[{index}]" if subscripts else connector
    index_spec = ", ".join(["%d"] * len(logical)) if logical else ""
    args = list(logical)
    extra_parts = []
    if tasklet_label:
        extra_parts.append(f"tasklet={tasklet_label}")
    if cartesian_symbols:
        extra_parts.append(f"pos=({', '.join(['%d'] * len(cartesian_symbols))})")
        args.extend(cartesian_symbols)
    for name, conn, in_subset, in_shape in context_inputs:
        extra_parts.append(f"{name}=%g")
        args.append(_context_access(conn, in_subset, in_shape, loop_vars))
    message = f"NaN detected in field '{field_name}' at indices ({index_spec})"
    if extra_parts:
        message += f", {', '.join(extra_parts)}"
    message += "\\n"
    call = f'printf("{message}", {", ".join(args)})' if args else f'printf("{message}")'
    lines.append(f"{indent}if not ({access} == {access}):")
    lines.append(f"{indent}    {call}")
    # fflush before abort: stdout is buffered and abort() would discard it.
    lines.append(f"{indent}    fflush(0)")
    if abort_on_nan:
        lines.append(f"{indent}    abort()")

    for d in reversed(range(len(dims))):
        if dims[d][0] == "range":
            var = f"_nan_d{d}"
            # Increment is the last statement of the loop body; then unwind.
            lines.append(f"{indent}{var} = {var} + ({dims[d][3]})")  # type: ignore
            indent = indent[:-4]

    return "\n".join(lines) + "\n"


class NaNCheck(tn.ScheduleNodeTransformer):
    """Insert a NaN-check tasklet after every tasklet of the schedule tree.

    Each inserted tasklet reads all (floating point) outputs of the preceding
    tasklet and prints the field name, offending indices, cartesian position
    and input values of any NaN found, then aborts to exit early (unless
    `abort_on_nan` is False).
    """

    def __init__(self, abort_on_nan: bool = True) -> None:
        self.abort_on_nan = abort_on_nan
        self.inserted = 0

    def __str__(self) -> str:
        return "NaNCheck"

    def _make_check_node(self, node: tn.TaskletNode) -> tn.TaskletNode | None:
        root = node.get_root()
        out_memlets = [
            m for m in node.out_memlets.values() if _is_floating_point(root, m.data)
        ]
        if not out_memlets:
            return None

        # The checked tasklet's own (floating point) inputs are read as well,
        # so the NaN report can show the input values that produced it.
        context_inputs: _TASKLET_INPUT_CONTEXT = []
        inputs: dict[str, None] = {}
        in_memlets: dict[str, Memlet] = {}
        for in_memlet in node.in_memlets.values():
            if not _is_floating_point(root, in_memlet.data):
                continue
            connector = f"__nan_check_in_{in_memlet.data}"
            inputs[connector] = None
            in_memlets[connector] = Memlet(
                data=in_memlet.data, subset=copy.copy(in_memlet.subset)
            )
            context_inputs.append(
                (
                    in_memlet.data,
                    connector,
                    in_memlet.subset,
                    tuple(root.containers[in_memlet.data].shape),
                )
            )

        label = f"nan_check_{self.inserted}"
        code_blocks = []
        for out_memlet in out_memlets:
            connector = f"__nan_check_{out_memlet.data}"
            inputs[connector] = None
            in_memlets[connector] = Memlet(
                data=out_memlet.data, subset=copy.copy(out_memlet.subset)
            )
            shape = tuple(root.containers[out_memlet.data].shape)
            code_blocks.append(
                _check_code(
                    out_memlet.data,
                    connector,
                    out_memlet.subset,
                    shape,
                    context_inputs,
                    _cartesian_symbols_in_scope(node),
                    self.abort_on_nan,
                    label,
                )
            )

        tasklet = nodes.Tasklet(
            label,
            inputs=inputs,
            outputs={},
            code=CodeBlock("".join(code_blocks)),
        )
        self.inserted += 1
        return tn.TaskletNode(node=tasklet, in_memlets=in_memlets, out_memlets={})

    def visit_TaskletNode(self, node: tn.TaskletNode) -> list[tn.ScheduleTreeNode]:
        check = self._make_check_node(node)
        if check is None:
            return [node]
        return [node, check]


def add_nan_checks(
    stree: tn.ScheduleTreeScope,
    abort_on_nan: bool = True,
) -> tn.ScheduleTreeScope:
    """Instrument `stree` with NaN-check tasklets (see `NaNCheck`).

    :param stree: The schedule tree to instrument.
    :param abort_on_nan: Whether the check tasklets abort on NaN (default)
        or only print the feedback and let the computation continue.
    :return: The instrumented schedule tree.
    """
    transformer = NaNCheck(abort_on_nan=abort_on_nan)
    result = transformer.visit(stree)
    ndsl_log.debug(f"add_nan_checks: inserted {transformer.inserted} check tasklets")
    return result
