from ndsl import NDSLRuntime, StencilFactory
from ndsl.backend import Backend
from ndsl.boilerplate import get_factories_single_tile
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import PARALLEL, computation, function, interval
from ndsl.dsl.typing import FloatField


def test_lazy_function_from_externals() -> None:
    @function
    def square(field):  # type: ignore
        return field * field

    def my_stencil(input_field: FloatField, output_field: FloatField) -> None:
        """Saves the squared values of `input_field`  in `output_field`.

        Stencils usually live in the global space. Simple stencils (e.g. `copy`)
        can be imported from `ndsl.stencils`."""

        from __externals__ import square_impl

        with computation(PARALLEL), interval(...):
            output_field = square_impl(input_field)

    class LazyFunction(NDSLRuntime):
        """All model code should derive from NDSLRuntime objects."""

        def __init__(self, stencil_factory: StencilFactory) -> None:
            super().__init__(stencil_factory)

            self._square = stencil_factory.from_dims_halo(
                func=my_stencil,
                externals={"square_impl": square},
                compute_dims=[I_DIM, J_DIM, K_DIM],
            )

        def __call__(self, input_field: FloatField, output_field: FloatField) -> None:
            self._square(input_field, output_field)

    # -- test setup starts here
    stencil_factory, quantity_factory = get_factories_single_tile(
        nx=8,
        ny=8,
        nz=4,
        nhalo=1,
        backend=Backend("st:python:cpu:IJK"),
    )

    testLazyFunction = LazyFunction(stencil_factory)

    quantity = quantity_factory.full(
        value=42.42, dims=[I_DIM, J_DIM, K_DIM], units="n/a"
    )
    squared = quantity_factory.zeros(dims=[I_DIM, J_DIM, K_DIM], units="n/a")

    testLazyFunction(quantity, squared)

    assert (
        squared.field[:] == quantity.field[:] * quantity.field[:]
    ).all(), "TestLazyFunction saves squared values."
