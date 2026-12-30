import unittest.mock

from ndsl import (
    CompilationConfig,
    DaceConfig,
    GridIndexing,
    StencilConfig,
    StencilFactory,
)
from ndsl.backend import Backend
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.typing import FloatField

# will need to update this import when gt4py is updated
from gt4py.cartesian.gtc.passes.oir_optimizations.horizontal_execution_merging import (
    HorizontalExecutionMerging,
)
from gt4py.cartesian.gtc.passes.oir_pipeline import DefaultPipeline


def stencil_definition(a: FloatField):
    with computation(PARALLEL), interval(...):
        a = 0.0


def test_skip_passes_becomes_oir_pipeline() -> None:
    backend = Backend.python()
    dace_config = DaceConfig(None, backend)
    config = StencilConfig(
        compilation_config=CompilationConfig(backend=backend), dace_config=dace_config
    )
    grid_indexing = GridIndexing(
        domain=(4, 4, 7),
        n_halo=3,
        south_edge=False,
        north_edge=False,
        west_edge=False,
        east_edge=False,
    )
    factory = StencilFactory(config=config, grid_indexing=grid_indexing)
    with unittest.mock.patch(
        "gt4py.cartesian.gtscript.stencil"
    ) as mock_stencil_builder:
        factory.from_dims_halo(
            stencil_definition,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
    pipeline: DefaultPipeline = mock_stencil_builder.call_args.kwargs.get(
        "oir_pipeline", DefaultPipeline()
    )
    assert HorizontalExecutionMerging not in pipeline.skip
    assert HorizontalExecutionMerging in pipeline.steps
    with unittest.mock.patch(
        "gt4py.cartesian.gtscript.stencil"
    ) as mock_stencil_builder:
        factory.from_dims_halo(
            stencil_definition,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            skip_passes=("HorizontalExecutionMerging",),
        )
    assert "oir_pipeline" in mock_stencil_builder.call_args.kwargs
    pipeline: DefaultPipeline = mock_stencil_builder.call_args.kwargs["oir_pipeline"]
    assert HorizontalExecutionMerging in pipeline.skip
    assert HorizontalExecutionMerging not in pipeline.steps
