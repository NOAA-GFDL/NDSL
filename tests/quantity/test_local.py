import dataclasses

import numpy as np
import pytest

from ndsl import (
    Local,
    LocalState,
    NDSLRuntime,
    Quantity,
    QuantityFactory,
    StencilFactory,
)
from ndsl.backend import Backend
from ndsl.boilerplate import get_factories_single_tile
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import Float


def test_dace_data_descriptor_is_transient() -> None:
    nx = 5
    shape = (nx,)
    local = Local(
        data=np.empty(shape),
        origin=(0,),
        extent=(nx,),
        dims=("dim_X",),
        units="n/a",
        backend=Backend.python(),
    )
    array = local.__descriptor__()
    assert array.transient


@pytest.mark.parametrize(
    "env_value, expected_transient",
    [
        (None, True),
        ("false", True),
        ("0", True),
        ("true", False),
        ("TRUE", False),
        ("True", False),
    ],
)
def test_dace_data_descriptor_no_transients_env_var(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None, expected_transient: bool
) -> None:
    if env_value is None:
        monkeypatch.delenv("NDSL_NO_TRANSIENTS", raising=False)
    else:
        monkeypatch.setenv("NDSL_NO_TRANSIENTS", env_value)
    nx = 5
    local = Local(
        data=np.empty((nx,)),
        origin=(0,),
        extent=(nx,),
        dims=("dim_X",),
        units="n/a",
        backend=Backend.python(),
    )
    assert local.__descriptor__().transient == expected_transient


@pytest.mark.filterwarnings("ignore:Suboptimal data layout")
def test_dace_data_descriptor_gpu_not_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GPU stays non-transient regardless of NDSL_NO_TRANSIENTS
    monkeypatch.setenv("NDSL_NO_TRANSIENTS", "false")
    nx = 5
    local = Local(
        data=np.empty((nx,)),
        origin=(0,),
        extent=(nx,),
        dims=("dim_X",),
        units="n/a",
        backend=Backend("st:dace:gpu:KJI"),
    )
    assert local._on_gpu
    assert not local.__descriptor__().transient


def test_string_representation() -> None:
    nx = 5
    shape = (nx,)
    local = Local(
        data=np.empty(shape),
        origin=(0,),
        extent=(nx,),
        dims=("dim_X",),
        units="n/a",
        backend=Backend.python(),
    )
    assert f"{local}".startswith("Local(")


@dataclasses.dataclass
class GoodLocals(LocalState):
    my_local: Local = dataclasses.field(
        metadata={
            "name": "my_local",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "?",
            "intent": "?",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class NestedLocals(LocalState):
    my_local: Local = dataclasses.field(
        metadata={
            "name": "my_local",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "?",
            "intent": "?",
            "dtype": Float,
        }
    )

    @dataclasses.dataclass
    class MyNestedLocals(LocalState):
        my_local: Local = dataclasses.field(
            metadata={
                "name": "my_local",
                "dims": [I_DIM, J_DIM, K_DIM],
                "units": "?",
                "intent": "?",
                "dtype": Float,
            }
        )

    nested_locals: MyNestedLocals


@dataclasses.dataclass
class BadLocals(LocalState):
    my_local: Local = dataclasses.field(
        metadata={
            "name": "my_local",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "?",
            "intent": "?",
            "dtype": Float,
        }
    )
    my_quantity: Quantity = dataclasses.field(
        metadata={
            "name": "my_local",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "?",
            "intent": "?",
            "dtype": Float,
        }
    )


class TheCode(NDSLRuntime):
    def __init__(
        self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory
    ) -> None:
        super().__init__(stencil_factory)
        self._quantity_factory = quantity_factory
        self._locals = GoodLocals.make_locals(quantity_factory)
        self._a_local = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])

    def allocate_bad_locals(self) -> None:
        self._bad = BadLocals.make_locals(self._quantity_factory)

    def check_local_right_after_init(self) -> bool:
        return (self._locals.my_local.field[:] == 123456789).all()

    def __call__(self) -> None:
        self._a_local.field[:] = 1  # legal
        self._locals.my_local.field[:] = 2  # legal


def test_proper_initialization() -> None:
    stencil_factory, quantity_factory = get_factories_single_tile(
        3, 3, 5, 0, Backend.python()
    )
    the_code = TheCode(stencil_factory, quantity_factory)
    assert the_code.check_local_right_after_init()


def test_forbidden_access_to_locals() -> None:
    stencil_factory, quantity_factory = get_factories_single_tile(
        3, 3, 5, 0, Backend.python()
    )
    the_code = TheCode(stencil_factory, quantity_factory)

    the_code()

    with pytest.raises(
        RuntimeError,
        match="Forbidden Local access: _a_local called outside of TheCode.",
    ):
        the_code._a_local.field[:] = 0

    with pytest.raises(
        RuntimeError,
        match="Forbidden Local access: my_local called outside*",
    ):
        the_code._locals.my_local.field[:] = 0

    with pytest.raises(
        RuntimeError,
        match="LocalState allocated outside of NDSLRuntime: forbidden",
    ):
        A = GoodLocals.make_locals(quantity_factory)

    with pytest.raises(
        TypeError,
        match="State contains Quantity my_quantity but is allocated as a LocalState. LocalState with Locals can _only_ contain Locals.",
    ):
        the_code.allocate_bad_locals()


def test_local_state_as_regular_state() -> None:
    _, quantity_factory = get_factories_single_tile(3, 3, 5, 0, Backend.python())
    with pytest.raises(
        RuntimeError,
        match="LocalState allocated outside of NDSLRuntime: forbidden",
    ):
        _ = GoodLocals.make_locals(quantity_factory)

    with pytest.warns(UserWarning, match="LocalState is allocated as a regular State"):
        B = GoodLocals.make_as_state(quantity_factory)
        assert type(B.my_local) is Quantity

    # Ensure that local have been correctly reset
    GoodLocals._check_only_locals()

    with pytest.raises(
        RuntimeError,
        match="LocalState allocated outside of NDSLRuntime: forbidden",
    ):
        _ = GoodLocals.make_locals(quantity_factory)


def test_nested_local_state_as_regular_state() -> None:
    _, quantity_factory = get_factories_single_tile(
        3, 3, 5, 0, backend=Backend.python()
    )

    with pytest.warns(UserWarning, match="LocalState is allocated as a regular State"):
        nested = NestedLocals.make_as_state(quantity_factory)
        assert type(nested.my_local) is Quantity
        assert type(nested.nested_locals.my_local) is Quantity

    # Ensure that locals have been correctly reset
    NestedLocals._check_only_locals()
