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


def _check_code(
    field_name: str,
    connector: str,
    subset: Range | Indices | None,
    shape: tuple[int, ...],
) -> str:
    """Tasklet code printing a message for every element written through
    `connector` that is NaN, then aborting to exit early.

    A NaN is detected through the self-inequality `x != x`.

    A dimension covered by a single point (possibly symbolic) makes the
    connector scalar along that dimension, so it is not looped over nor
    subscripted, but still appears in the reported indices. Ranged
    dimensions are looped over with a `while` loop, so arbitrarily large
    fields are fully checked.
    """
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
        subscripts.append(var)
        logical.append(var)

    index = ", ".join(subscripts)
    access = f"{connector}[{index}]" if subscripts else connector
    if logical:
        format_spec = ", ".join(["%d"] * len(logical))
        message = f"NaN detected in field '{field_name}' at indices ({format_spec})\\n"
        args = ", ".join(logical)
        call = f'printf("{message}", {args})'
    else:
        call = f"printf(\"NaN detected in field '{field_name}'\\n\")"
    lines.append(f"{indent}if not ({access} == {access}):")
    lines.append(f"{indent}    {call}")
    # fflush before abort: stdout is buffered and abort() would discard it.
    lines.append(f"{indent}    fflush(0)")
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
    tasklet and prints the field name and offending indices of any NaN found,
    then aborts to exit early.
    """

    def __init__(self) -> None:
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

        inputs: dict[str, None] = {}
        in_memlets: dict[str, Memlet] = {}
        code_blocks = []
        for out_memlet in out_memlets:
            connector = f"__nan_check_{out_memlet.data}"
            inputs[connector] = None
            in_memlets[connector] = Memlet(
                data=out_memlet.data, subset=copy.copy(out_memlet.subset)
            )
            shape = tuple(root.containers[out_memlet.data].shape)
            code_blocks.append(
                _check_code(out_memlet.data, connector, out_memlet.subset, shape)
            )

        tasklet = nodes.Tasklet(
            f"nan_check_{self.inserted}",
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


def add_nan_checks(stree: tn.ScheduleTreeScope) -> tn.ScheduleTreeScope:
    """Instrument `stree` with NaN-check tasklets (see `NaNCheck`).

    :param stree: The schedule tree to instrument.
    :return: The instrumented schedule tree.
    """
    transformer = NaNCheck()
    result = transformer.visit(stree)
    ndsl_log.debug(f"add_nan_checks: inserted {transformer.inserted} check tasklets")
    return result
