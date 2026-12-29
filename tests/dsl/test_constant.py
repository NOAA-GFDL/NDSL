import numpy as np
import pytest

from ndsl import Backend, NDSLRuntime, StencilFactory
from ndsl.boilerplate import get_factories_single_tile
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl import NDSL_GLOBAL_PRECISION
from ndsl.dsl.constant import Constant
from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.typing import (
    FLOAT_TYPES,
    INT_TYPES,
    Float,
    Float32,
    Float64,
    FloatField,
    FloatField64,
)


@pytest.fixture(params=[32, 64], autouse=True)
def precision(request: pytest.FixtureRequest) -> int:
    """Run every test twice, once per constant-class precision."""
    return request.param


def test_declaration_casts_python_scalars_to_class_precision(precision: int) -> None:
    class M(Constant, precision=precision):
        X = 2.0
        N = 3

    assert M.X.dtype == np.dtype(FLOAT_TYPES[precision])
    assert M.X == 2.0
    assert M.N.dtype == np.dtype(INT_TYPES[precision])
    assert M.N == 3


def test_invalid_precision_raises() -> None:
    with pytest.raises(ValueError, match="precision"):

        class M(Constant, precision=16):
            X = 2.0


def test_precision_inherited(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 1.0

    class M2(M):
        B = 2.0

    assert M2.B.dtype == np.dtype(FLOAT_TYPES[precision])  # inherited from M


def test_default_precision_uses_ndsl_global_precision() -> None:
    class M(Constant):  # no precision anywhere -> NDSL_GLOBAL_PRECISION default
        X = 1.0

    assert M.X.dtype == np.dtype(FLOAT_TYPES[NDSL_GLOBAL_PRECISION])


def test_class_body_expressions_use_c_promotion(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 2.0
        N = 3
        SUM = A + N  # int + float -> class-precision float (C rule)
        PROD = A * N

    float_type = FLOAT_TYPES[precision]
    assert M.SUM.dtype == np.dtype(float_type)
    assert M.SUM == 5.0
    assert M.PROD.dtype == np.dtype(float_type)
    assert M.PROD == 6.0


def test_integer_division_truncates_toward_zero(precision: int) -> None:
    int_type = INT_TYPES[precision]

    class M(Constant, precision=precision):
        N = 3
        Q = N / int_type(2)
        NQ = -N / int_type(2)

    assert M.Q.dtype == np.dtype(int_type)  # numpy true division would give float64
    assert M.Q == 1
    assert M.NQ.dtype == np.dtype(int_type)
    assert M.NQ == -1  # C truncation toward zero, not Python floor (-2)


def test_float_division_stays_in_precision(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 1.0
        B = 3.0
        Q = A / B

    float_type = FLOAT_TYPES[precision]
    assert M.Q.dtype == np.dtype(float_type)
    assert M.Q == float_type(1.0) / float_type(3.0)


def test_wider_type_wins(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 1.0
        P = Float64(2.0)  # pinned float64
        S = A + P

    assert M.S.dtype == np.dtype(np.float64)
    assert M.S == 3.0


def test_python_literal_typed_by_global_precision(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 1.0
        S = A + 2.0  # python literal typed by the ambient NDSL_GLOBAL_PRECISION

    # GT4Py literal rule: the wider of class precision and literal precision wins.
    expected = np.float64 if 64 in (precision, NDSL_GLOBAL_PRECISION) else np.float32
    assert M.S.dtype == np.dtype(expected)


def test_reflected_operations_follow_c_rules(precision: int) -> None:
    float_type = FLOAT_TYPES[precision]

    class M(Constant, precision=precision):
        A = 2.0

    r = float_type(2.0) + M.A  # numpy scalar of the class precision
    assert r.dtype == np.dtype(float_type)
    assert r == 4.0

    r2 = 2.0 + M.A  # python literal typed by the ambient global precision
    expected = np.float64 if 64 in (precision, NDSL_GLOBAL_PRECISION) else np.float32
    assert r2.dtype == np.dtype(expected)
    assert r2 == 4.0


def test_pinning_explicit_numpy_scalar_keeps_dtype(precision: int) -> None:
    pinned_type = FLOAT_TYPES[64 if precision == 32 else 32]  # the opposite precision

    class M(Constant, precision=precision):
        A = 1.0
        P = pinned_type(2.0)

    assert M.P.dtype == np.dtype(pinned_type)  # pinned despite the class precision
    assert M.P == 2.0


def test_constants_immutable_after_class_creation(precision: int) -> None:
    class M(Constant, precision=precision):
        X = 2.0

    with pytest.raises(AttributeError, match="immutable"):
        M.X = 4.0
    with pytest.raises(AttributeError, match="immutable"):
        M.X += 1.0
    with pytest.raises(AttributeError, match="immutable"):
        M.NEW = 1.0
    with pytest.raises(AttributeError, match="immutable"):
        M._internal_precision = 16
    with pytest.raises(AttributeError, match="immutable"):
        del M.X
    assert M.X == 2.0
    assert M._internal_precision == precision


def test_internal_prefix_reserved_and_single_underscore_cast(precision: int) -> None:
    class M(Constant, precision=precision):
        _internal_note = 2.0
        _private = 2.0

    assert type(M._internal_note) is float  # reserved: stored as-is
    assert M._private.dtype == np.dtype(FLOAT_TYPES[precision])


def test_non_scalar_values_passthrough(precision: int) -> None:
    class M(Constant, precision=precision):
        LABEL = "hello"
        NOTHING = None

        def method(self) -> int:
            return 1

    assert M.LABEL == "hello"
    assert M.NOTHING is None
    assert callable(M.method)


def test_instantiation_raises(precision: int) -> None:
    class M(Constant, precision=precision):
        X = 2.0

    with pytest.raises(TypeError, match="cannot be instantiated"):
        M()


def test_conversions_comparisons_hash(precision: int) -> None:
    class M(Constant, precision=precision):
        A = 2.0
        N = 3

    assert type(float(M.A)) is float
    assert float(M.A) == 2.0
    assert int(M.N) == 3
    assert bool(M.N) is True
    assert M.A == 2.0
    assert M.N > 2
    assert M.A != M.N
    assert hash(M.A) == hash(FLOAT_TYPES[precision](2.0))


def test_floordiv_mod_pow(precision: int) -> None:
    int_type = INT_TYPES[precision]
    float_type = FLOAT_TYPES[precision]

    class M(Constant, precision=precision):
        N = 7
        F = N // int_type(2)
        R = N % int_type(3)
        B = 2.0
        P = B ** int_type(3)

    assert M.F.dtype == np.dtype(int_type)
    assert M.F == 3
    assert M.R.dtype == np.dtype(int_type)
    assert M.R == 1
    assert M.P.dtype == np.dtype(float_type)
    assert M.P == 8.0


def test_constants_inline_into_stencil(precision: int) -> None:
    class StencilConstants(Constant, precision=precision):
        TERM = 0.1  # class precision
        F32_TERM = Float32(0.1)  # pinned float32
        F64_TERM = Float64(0.1)  # pinned float64

    def constant_stencil(input_field: FloatField, output_field: FloatField64) -> None:
        with computation(PARALLEL), interval(...):
            output_field = (
                input_field
                + StencilConstants.TERM
                + StencilConstants.F32_TERM
                + StencilConstants.F64_TERM
            )

    class Code(NDSLRuntime):
        def __init__(self, stencil_factory: StencilFactory) -> None:
            super().__init__(stencil_factory)
            self._stencil = stencil_factory.from_dims_halo(
                func=constant_stencil, compute_dims=[I_DIM, J_DIM, K_DIM]
            )

        def __call__(self, input_field: FloatField, output_field: FloatField64) -> None:
            self._stencil(input_field, output_field)

    stencil_factory, quantity_factory = get_factories_single_tile(
        nx=3, ny=3, nz=5, nhalo=0, backend=Backend("orch:dace:cpu:IJK")
    )
    input_field = quantity_factory.full(
        dims=[I_DIM, J_DIM, K_DIM], units="n/a", value=1.0, dtype=Float
    )
    output_field = quantity_factory.zeros(
        dims=[I_DIM, J_DIM, K_DIM],
        units="n/a",
        dtype=Float64,
        allow_mismatch_float_precision=True,  # float64 output in a float32 world
    )

    code = Code(stencil_factory)
    code(input_field, output_field)

    # Mirror of the stencil expression, evaluated in Python with the wrappers.
    result = np.asarray(output_field.field)
    expected = (
        np.asarray(input_field.field)
        + StencilConstants.TERM
        + StencilConstants.F32_TERM
        + StencilConstants.F64_TERM
    )
    assert np.array_equal(result, expected)
