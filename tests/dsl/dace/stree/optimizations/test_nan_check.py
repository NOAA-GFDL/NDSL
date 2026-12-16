from pathlib import Path

import dace
import pytest
from dace import nodes
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.subsets import Range

from ndsl import Backend, OptimizationConfig, StencilFactory, orchestrate
from ndsl.boilerplate import get_factories_single_tile
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.dace.builder.stree.optimizations import NaNCheck, add_nan_checks
from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.optimization_config import OptimizationOption
from ndsl.dsl.typing import Float, FloatField
from tests.dsl.dace.stree import StreePipeline
from tests.dsl.dace.stree.optimizations import Factories


def _float_array(shape: tuple[int, ...]) -> dace.data.Array:
    return dace.data.Array(dtype=dace.float64, shape=shape, transient=True)


def _int_array(shape: tuple[int, ...]) -> dace.data.Array:
    return dace.data.Array(dtype=dace.int32, shape=shape, transient=True)


def _make_tasklet(
    label: str,
    outputs: dict[str, Memlet],
    inputs: dict[str, Memlet] | None = None,
) -> tn.TaskletNode:
    inputs = inputs or {}
    tasklet = nodes.Tasklet(
        label,
        inputs={k: None for k in inputs},
        outputs={k: None for k in outputs},
        code=CodeBlock("pass"),
    )
    return tn.TaskletNode(node=tasklet, in_memlets=inputs, out_memlets=outputs)


def _make_stree(children: list[tn.ScheduleTreeNode]) -> tn.ScheduleTreeRoot:
    containers = {
        "out_float": _float_array((3, 3, 4)),
        "out_other_float": _float_array((3, 3, 4)),
        "out_int": _int_array((3,)),
    }
    return tn.ScheduleTreeRoot(name="tester", children=children, containers=containers)


def _full_memlet(name: str) -> Memlet:
    return Memlet(data=name, subset=Range([(0, 2, 1), (0, 2, 1), (0, 3, 1)]))


def test_insert_check_after_tasklet_at_root() -> None:
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})
    stree = _make_stree([tasklet])

    result = add_nan_checks(stree)

    assert result is stree
    assert len(stree.children) == 2
    assert stree.children[0] is tasklet
    check = stree.children[1]
    assert isinstance(check, tn.TaskletNode)
    assert check.parent is stree
    # The check reads the output of the original tasklet
    assert len(check.in_memlets) == 1
    in_memlet = next(iter(check.in_memlets.values()))
    assert in_memlet.data == "out_float"
    assert not check.out_memlets
    # The generated code checks for NaN and reports the field name.
    # The ranged memlet is looped over with a while loop (no unrolling cap).
    code = check.node.code.as_string
    assert "printf" in code
    assert "while" in code
    assert "==" in code
    assert "out_float" in code
    assert "NaN detected" in code


def test_no_output_no_check() -> None:
    tasklet = _make_tasklet("t0", {})
    stree = _make_stree([tasklet])

    add_nan_checks(stree)

    assert stree.children == [tasklet]


def test_non_float_output_skipped() -> None:
    tasklet = _make_tasklet(
        "t0", {"out": Memlet(data="out_int", subset=Range([(0, 2, 1)]))}
    )
    stree = _make_stree([tasklet])

    add_nan_checks(stree)

    assert stree.children == [tasklet]


def test_multiple_float_outputs_all_checked() -> None:
    tasklet = _make_tasklet(
        "t0",
        {
            "out_a": _full_memlet("out_float"),
            "out_b": _full_memlet("out_other_float"),
            "out_i": Memlet(data="out_int", subset=Range([(0, 2, 1)])),
        },
    )
    stree = _make_stree([tasklet])

    add_nan_checks(stree)

    assert len(stree.children) == 2
    check = stree.children[1]
    assert isinstance(check, tn.TaskletNode)
    assert {m.data for m in check.in_memlets.values()} == {
        "out_float",
        "out_other_float",
    }
    code = check.node.code.as_string
    assert "out_float" in code
    assert "out_other_float" in code
    assert "out_int" not in code


def test_check_inserted_inside_map_scope() -> None:
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})
    map_scope = tn.MapScope(
        node=nodes.MapEntry(map=nodes.Map("m", ["i"], Range([(0, 2, 1)]))),
        children=[tasklet],
    )
    stree = _make_stree([map_scope])

    add_nan_checks(stree)

    assert len(stree.children) == 1
    assert len(map_scope.children) == 2
    assert map_scope.children[0] is tasklet
    check = map_scope.children[1]
    assert isinstance(check, tn.TaskletNode)
    assert check.parent is map_scope


def test_cartesian_position_reported_inside_stencil() -> None:
    # Inside a map over cartesian axes, the check reports the __i/__j/__k
    # position at the time of the failure.
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})
    map_scope = tn.MapScope(
        node=nodes.MapEntry(
            map=nodes.Map("m", ["__i", "__j", "__k"], Range([(0, 2, 1)] * 3))
        ),
        children=[tasklet],
    )
    stree = _make_stree([map_scope])

    add_nan_checks(stree)

    code = map_scope.children[1].node.code.as_string  # type: ignore
    assert "pos=(%d, %d, %d)" in code
    assert "__i, __j, __k" in code


def test_no_cartesian_position_outside_stencil() -> None:
    # At root level (not in a stencil), no cartesian position is reported.
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})
    stree = _make_stree([tasklet])

    add_nan_checks(stree)

    code = stree.children[1].node.code.as_string  # type: ignore
    assert "pos=" not in code


def test_abort_on_nan_is_optional() -> None:
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})

    stree_default = _make_stree([tasklet])
    add_nan_checks(stree_default)
    assert "abort()" in stree_default.children[1].node.code.as_string  # type: ignore

    stree_no_abort = _make_stree(
        [_make_tasklet("t0", {"out": _full_memlet("out_float")})]
    )
    add_nan_checks(stree_no_abort, abort_on_nan=False)
    code = stree_no_abort.children[1].node.code.as_string  # type: ignore
    assert "abort" not in code
    assert "printf" in code


def test_transformer_counts_insertions() -> None:
    tasklet = _make_tasklet("t0", {"out": _full_memlet("out_float")})
    stree = _make_stree([tasklet])

    transformer = NaNCheck()
    transformer.visit(stree)

    assert transformer.inserted == 1
    assert len(stree.children) == 2


def test_check_reports_tasklet_inputs() -> None:
    # The check tasklet also reads the original tasklet's float inputs and
    # reports their values in the NaN message.
    containers = {
        "out_float": _float_array((3, 3, 4)),
        "in_float": _float_array((3, 3, 4)),
        "scalar_float": _float_array((1,)),
        "flag_int": _int_array((1,)),
    }
    tasklet = _make_tasklet(
        "t0",
        {"out": _full_memlet("out_float")},
        inputs={
            "i": _full_memlet("in_float"),
            "s": Memlet(data="scalar_float", subset=Range([(0, 0, 1)])),
            "f": Memlet(data="flag_int", subset=Range([(0, 0, 1)])),
        },
    )
    stree = tn.ScheduleTreeRoot(
        name="tester", children=[tasklet], containers=containers
    )

    add_nan_checks(stree)

    check = stree.children[1]
    assert isinstance(check, tn.TaskletNode)
    # Output + float inputs are read; the int input is not.
    assert {m.data for m in check.in_memlets.values()} == {
        "out_float",
        "in_float",
        "scalar_float",
    }
    code = check.node.code.as_string
    assert "in_float=%g" in code
    assert "scalar_float=%g" in code
    assert "flag_int" not in code
    # The check tasklet's label is hardcoded in the feedback.
    assert "tasklet=nan_check_0" in code


# ---------------------------------------------------------------------------
# End-to-end: compile and run an SDFG instrumented with the pass
# ---------------------------------------------------------------------------


def scale_stencil(in_field: FloatField, scalar: Float, out_field: FloatField) -> None:
    with computation(PARALLEL), interval(...):
        out_field = in_field * scalar


class NaNCheckCode:
    def __init__(self, stencil_factory: StencilFactory) -> None:
        config = OptimizationConfig(
            stree=OptimizationConfig.Tree(
                enabled=True, merger=OptimizationConfig.Tree.Merger(enabled=False)
            ),
            serial_cpu_vectorization=OptimizationConfig.SerialCPUVectorization(
                enabled=OptimizationOption.DO_NOT_APPLY
            ),
        )
        orchestrate(
            obj=self,
            config=stencil_factory.config.dace_config,
            method_to_orchestrate="run",
            optimization_config=config,
        )
        self._scale_stencil = stencil_factory.from_dims_halo(
            scale_stencil, [I_DIM, J_DIM, K_DIM]
        )

    def run(
        self,
        clean_scalar: float,
        nan_scalar: float,
        in_field: FloatField,
        out_clean: FloatField,
        out_nan: FloatField,
    ) -> None:
        self._scale_stencil(in_field, clean_scalar, out_clean)
        self._scale_stencil(in_field, nan_scalar, out_nan)


@pytest.fixture(scope="session", autouse=True)
def project_root(request: pytest.FixtureRequest) -> Path:
    return request.config.rootpath


class TestNaNCheckEndToEnd:
    @pytest.fixture(params=["orch:dace:cpu:IJK"])
    def factories(self, request: pytest.FixtureRequest) -> Factories:
        domain = (3, 3, 4)
        return get_factories_single_tile(
            domain[0], domain[1], domain[2], 0, backend=Backend(request.param)
        )

    def test_clean_run_passes(self, factories: Factories) -> None:
        stencil_factory, quantity_factory = factories
        code = NaNCheckCode(stencil_factory)

        in_qty = quantity_factory.ones([I_DIM, J_DIM, K_DIM], "")
        out_clean = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")
        out_nan = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")
        with StreePipeline(passes=[NaNCheck()]):
            code.run(2.0, 3.0, in_qty, out_clean, out_nan)

        assert (out_clean.field[:] == 2.0).all()
        assert (out_nan.field[:] == 3.0).all()

    def test_nan_run_aborts_with_field_feedback(self, project_root: Path) -> None:
        # The NaN check aborts the process, so run it in a subprocess and
        # inspect the printed feedback. Two fields are written: `out_clean`
        # (no NaN, its check must pass silently) and `out_nan` (NaN, its
        # check must report that field).
        import os
        import subprocess
        import sys
        import tempfile
        import textwrap

        script = textwrap.dedent("""
            from ndsl import Backend
            from ndsl.boilerplate import get_factories_single_tile
            from ndsl.constants import I_DIM, J_DIM, K_DIM
            from ndsl.dsl.dace.builder.stree.optimizations import NaNCheck
            from tests.dsl.dace.stree import StreePipeline
            from tests.dsl.dace.stree.optimizations.test_nan_check import NaNCheckCode

            stencil_factory, quantity_factory = get_factories_single_tile(
                3, 3, 4, 0, backend=Backend("orch:dace:cpu:IJK")
            )
            code = NaNCheckCode(stencil_factory)
            in_qty = quantity_factory.ones([I_DIM, J_DIM, K_DIM], "")
            out_clean = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")
            out_nan = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")
            with StreePipeline(passes=[NaNCheck()]):
                code.run(2.0, float("nan"), in_qty, out_clean, out_nan)
            """)
        # Use a fresh cache root: the orchestration cache is keyed without the
        # injected stree passes, so a warm cache would skip the pass entirely.
        env = dict(os.environ)
        env["GT_CACHE_ROOT"] = tempfile.mkdtemp(prefix="nan_check_test_")
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=project_root,
            env=env,
        )
        # The check prints the field and indices (printf survives -O3/-DNDEBUG)
        # and then aborts, killing the process with a signal.
        assert "NaN detected in field" in result.stdout
        assert "out_nan" in result.stdout
        assert "out_clean" not in result.stdout
        assert "tasklet=nan_check_" in result.stdout
        # The input values of the failing tasklet are reported too
        # (in_field is all ones, scalar is NaN), plus the cartesian position.
        assert "in_field=1" in result.stdout
        assert "scalar=nan" in result.stdout
        assert "pos=(" in result.stdout
        # abort() kills the process with SIGABRT (negative returncode).
        assert result.returncode != 0
