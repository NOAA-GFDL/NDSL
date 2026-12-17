from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ndsl import (
    CompilationConfig,
    FrozenStencil,
    GridIndexing,
    NDSLRuntime,
    StencilConfig,
    StencilFactory,
)
from ndsl.backend import Backend
from ndsl.boilerplate import get_factories_single_tile
from ndsl.constants import (
    I_DIM,
    I_INTERFACE_DIM,
    J_DIM,
    J_INTERFACE_DIM,
    K_DIM,
    K_INTERFACE_DIM,
)
from ndsl.dsl.gt4py import FORWARD, PARALLEL, Field, computation, interval
from ndsl.dsl.stencil import _DEPRECATED_STENCILS, deprecated_stencil
from ndsl.dsl.typing import (
    BoolFieldIJ,
    Float,
    Float32,
    Float64,
    FloatField,
    FloatFieldIJ,
    FloatFieldIJ32,
    FloatFieldIJ64,
    Int,
    Int32,
    Int64,
    IntFieldIJ,
    IntFieldIJ32,
    IntFieldIJ64,
)
from ndsl.quantity import Quantity
from tests.dsl import utils

from gt4py.storage import empty, ones


def test_timing_collector() -> None:
    grid_indexing = GridIndexing(
        domain=(5, 5, 5),
        n_halo=2,
        south_edge=True,
        north_edge=True,
        west_edge=True,
        east_edge=True,
    )
    stencil_config = StencilConfig(
        compilation_config=CompilationConfig(Backend.python(), rebuild=True)
    )

    stencil_factory = StencilFactory(stencil_config, grid_indexing)

    def func(inp: Field[float], out: Field[float]):
        with computation(PARALLEL), interval(...):
            out = inp

    test = stencil_factory.from_origin_domain(
        func, (0, 0, 0), domain=grid_indexing.domain
    )

    build_report = stencil_factory.build_report(key="parse_time")
    assert "func" in build_report

    inp = utils.make_storage(ones, grid_indexing, stencil_config, dtype=float)
    out = utils.make_storage(empty, grid_indexing, stencil_config, dtype=float)

    test(inp, out)
    exec_report = stencil_factory.exec_report()
    assert "func" in exec_report


@pytest.mark.parametrize("klevel,expected_origin_k", [(None, 0), (1, 1), (30, 30)])
def test_grid_indexing_get_2d_compute_origin_domain(
    klevel: int | None,
    expected_origin_k: int,
):
    indexing = GridIndexing(
        domain=(12, 12, 79),
        n_halo=3,
        south_edge=True,
        north_edge=True,
        west_edge=True,
        east_edge=True,
    )

    if klevel is None:
        origin, domain = indexing.get_2d_compute_origin_domain()
    else:
        origin, domain = indexing.get_2d_compute_origin_domain(klevel)

    assert origin[2] == expected_origin_k
    assert domain[2] == 1


def copy_stencil(q_in: FloatField, q_out: FloatField):  # type: ignore
    with computation(PARALLEL), interval(...):
        q_out[0, 0, 0] = q_in


@pytest.mark.parametrize(
    "extent,dimensions,domain,call_count",
    [
        ((20, 20, 30), [I_DIM, J_DIM, K_DIM], (20, 20, 20), 0),
        ((20, 20), [I_DIM, J_DIM], (20, 20, 30), 0),
        ((20, 20), [I_INTERFACE_DIM, J_DIM], (20, 20, 30), 0),
        ((20, 20), [I_DIM, J_INTERFACE_DIM], (20, 20, 30), 0),
        ((20,), [K_DIM], (20, 20, 10), 0),
        ((20,), [K_INTERFACE_DIM], (20, 20, 10), 0),
        ((15, 20, 30), [I_DIM, J_DIM, K_DIM], (20, 20, 30), 1),
        ((20, 15, 30), [I_DIM, J_DIM, K_DIM], (20, 20, 30), 1),
        ((20, 20, 15), [I_DIM, J_DIM, K_DIM], (20, 20, 30), 1),
    ],
)
def test_domain_size_comparison(
    extent: tuple[int],
    dimensions: list[str],
    domain: tuple[int],
    call_count: int,
):
    quantity = Quantity(
        np.zeros(extent), dimensions, "n/a", extent=extent, backend=Backend.python()
    )
    stencil = FrozenStencil(
        copy_stencil,
        origin=(0, 0, 0),
        domain=domain,
        stencil_config=MagicMock(spec=StencilConfig()),
    )
    # with expectation:
    warning_mock = MagicMock()
    with patch("ndsl.ndsl_log.warning", warning_mock):
        stencil._validate_quantity_sizes(quantity)

    assert warning_mock.call_count == call_count


def two_dim_temporaries_stencil(q_out: FloatField) -> None:
    with computation(FORWARD), interval(0, 1):
        tmp_2d_fij: FloatFieldIJ = 1.0
        tmp_2d_fij32: FloatFieldIJ32 = 2.0
        tmp_3d_fij64: FloatFieldIJ64 = 3.0
        tmp_3d_iij: IntFieldIJ = 4
        tmp_3d_iij32: IntFieldIJ32 = 5
        tmp_3d_iij64: IntFieldIJ64 = 6
        mask: BoolFieldIJ = q_out >= 0

    with computation(PARALLEL), interval(...):
        if mask:
            q_out = (
                tmp_2d_fij
                + tmp_2d_fij32
                + tmp_3d_fij64
                + tmp_3d_iij
                + tmp_3d_iij32
                + tmp_3d_iij64
            )


def test_stencil_2D_temporaries() -> None:
    domain = (2, 2, 5)
    quantity = Quantity(
        np.zeros(domain),
        [I_DIM, J_DIM, K_DIM],
        "n/a",
        extent=domain,
        backend=Backend.python(),
    )
    stencil = FrozenStencil(
        two_dim_temporaries_stencil,
        origin=(0, 0, 0),
        domain=domain,
        stencil_config=MagicMock(spec=StencilConfig()),
    )
    stencil(quantity)
    assert (quantity[1, 1, :] == 21.0).all()


def test_stencil_native_NDSL_types() -> None:
    def the_stencil(in_field: FloatField, out_field: FloatField):
        with computation(PARALLEL), interval(...):
            i: Int = 0
            i32: Int32 = 0
            i64: Int64 = 0
            f: Float = 0.0
            f32: Float32 = 0.0
            f64: Float64 = 0.0

            out_field = in_field + i + i32 + i64 + f + f32 + f64

    class Code(NDSLRuntime):
        def __init__(self, stencil_factory: StencilFactory) -> None:
            super().__init__(stencil_factory)
            self._the_stencil = stencil_factory.from_dims_halo(
                func=the_stencil,
                compute_dims=[I_DIM, J_DIM, K_DIM],
            )

        def __call__(self, in_field: Quantity, out_field: Quantity) -> None:
            self._the_stencil(in_field, out_field)

    # actual test starts here
    domain = (2, 2, 5)
    stencil_factory, quantity_factory = get_factories_single_tile(
        domain[0], domain[1], domain[2], nhalo=0, backend=Backend.python()
    )

    A = quantity_factory.full(dims=[I_DIM, J_DIM, K_DIM], units="n/a", value=2.0)
    B = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], units="n/a")

    code = Code(stencil_factory)
    code(A, B)
    assert (A.field[:] == B.field[:]).all()


@pytest.mark.parametrize(
    "iterations",
    [2, 1],
)
def test_validation_call_count(iterations: tuple[int]):
    domain = (2, 2, 5)
    quantity = Quantity(
        np.zeros(domain),
        [I_DIM, J_DIM, K_DIM],
        "n/a",
        extent=domain,
        backend=Backend.python(),
    )
    stencil_config = StencilConfig(
        compilation_config=CompilationConfig(Backend.python(), rebuild=True)
    )
    stencil = FrozenStencil(
        copy_stencil,
        origin=(0, 0, 0),
        domain=domain,
        stencil_config=stencil_config,
    )
    # with expectation:
    counting_mock = MagicMock()
    with patch.object(FrozenStencil, "_validate_quantity_sizes", counting_mock):
        for _i in range(iterations):
            stencil(quantity, quantity)

    assert counting_mock.call_count == 1


def test_deprecated_stencil() -> None:

    @deprecated_stencil
    def stencil_to_deprecate(q_in: FloatField, q_out: FloatField) -> None:  # type: ignore
        with computation(PARALLEL), interval(...):
            q_out = q_in

    assert stencil_to_deprecate in _DEPRECATED_STENCILS

    domain = (2, 2, 5)
    quantity = Quantity(
        np.zeros(domain),
        [I_DIM, J_DIM, K_DIM],
        "n/a",
        extent=domain,
        backend=Backend.python(),
    )
    stencil_config = StencilConfig(
        compilation_config=CompilationConfig(Backend.python(), rebuild=True)
    )
    with pytest.warns(
        UserWarning, match="is deprecated and will be removed in a future version"
    ):
        stencil = FrozenStencil(
            stencil_to_deprecate,
            origin=(0, 0, 0),
            domain=domain,
            stencil_config=stencil_config,
        )

    stencil(quantity, quantity)

    _DEPRECATED_STENCILS.clear()
