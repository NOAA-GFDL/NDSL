"""Scalar wrappers implementing GT4Py/C promotion rules for constant expressions.

Wrappers directly subclass the numpy scalar types: single inheritance is
required, a Python mixin in the MRO would make ``.dtype`` return object dtype
and corrupt GT4Py constant inlining. Dunders are module-level functions
installed on each class after definition, sharing code without a mixin.

Semantics (user docs in :mod:`ndsl.dsl.constant`): binary operations promote
to ``max(operand dtypes)`` by the GT4Py DataType ordering, Python literals are
typed by ``NDSL_GLOBAL_PRECISION``, integer division truncates toward zero
(exact Python integer arithmetic), and arithmetic is evaluated in the
promoted type via numpy scalars. Dunder parameters are annotated ``Any``
because the functions are installed dynamically.
"""

from typing import Any

import numpy as np

from ndsl.dsl import NDSL_GLOBAL_PRECISION
from ndsl.dsl.typing import FLOAT_TYPES, INT_TYPES

# GT4Py DataType ordering (gtc/common.py): BOOL < INT8 < ... < FLOAT64.
_RANK: dict[type, int] = {
    np.bool_: 0,
    np.int8: 1,
    np.int16: 2,
    np.int32: 3,
    np.int64: 4,
    np.float32: 5,
    np.float64: 6,
}
_INT_TYPES_BY_ITEMSIZE = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}
_FLOAT_TYPES_BY_ITEMSIZE = {4: np.float32, 8: np.float64}


def _dtype_of(value: object) -> type:
    """Operand dtype: Python literals take the global literal precision
    (GT4PY_LITERAL_*_PRECISION), numpy scalars keep their own."""
    if isinstance(value, (bool, np.bool_)):
        return np.bool_
    if type(value) is int:
        return INT_TYPES[NDSL_GLOBAL_PRECISION]
    if type(value) is float:
        return FLOAT_TYPES[NDSL_GLOBAL_PRECISION]
    if isinstance(value, np.integer):
        itemsize = value.dtype.itemsize
        if itemsize not in _INT_TYPES_BY_ITEMSIZE:
            raise TypeError(f"unsupported integer dtype {value.dtype}")
        return _INT_TYPES_BY_ITEMSIZE[itemsize]
    if isinstance(value, np.floating):
        itemsize = value.dtype.itemsize
        if itemsize == 2:
            # GT4Py has no FLOAT16 DataType; reject like the stencil frontend would.
            raise TypeError(
                "float16 constants are not supported (GT4Py has no FLOAT16)"
            )
        if itemsize not in _FLOAT_TYPES_BY_ITEMSIZE:
            raise TypeError(f"unsupported float dtype {value.dtype}")
        return _FLOAT_TYPES_BY_ITEMSIZE[itemsize]
    raise TypeError(f"unsupported operand type {type(value).__name__!r}")


def _promote(left: object, right: object) -> type:
    """Result dtype of a binary operation: max(operand dtypes), GT4Py ordering."""
    left_dtype = _dtype_of(left)
    right_dtype = _dtype_of(right)
    return left_dtype if _RANK[left_dtype] >= _RANK[right_dtype] else right_dtype


class _Int8Wrapper(np.int8):
    pass


class _Int16Wrapper(np.int16):
    pass


class _Int32Wrapper(np.int32):
    pass


class _Int64Wrapper(np.int64):
    pass


class _Float32Wrapper(np.float32):
    pass


class _Float64Wrapper(np.float64):
    pass


_WRAPPERS: dict[type, type] = {
    np.int8: _Int8Wrapper,
    np.int16: _Int16Wrapper,
    np.int32: _Int32Wrapper,
    np.int64: _Int64Wrapper,
    np.float32: _Float32Wrapper,
    np.float64: _Float64Wrapper,
}


def _wrap(value: object, dtype: type) -> object:
    """Wrap a plain numpy scalar (or Python number) in the wrapper of `dtype`."""
    if dtype is np.bool_:
        return bool(value)
    return _WRAPPERS[dtype](value)


def _int_div(dividend: int, divisor: int) -> int:
    """C truncating integer division (toward zero), exact for any precision."""
    if divisor == 0:
        raise ZeroDivisionError("integer division by zero")
    quotient = abs(dividend) // abs(divisor)
    return -quotient if (dividend < 0) != (divisor < 0) else quotient


def _c_add(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) + dtype(other), dtype)


def _c_radd(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) + dtype(self), dtype)


def _c_sub(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) - dtype(other), dtype)


def _c_rsub(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) - dtype(self), dtype)


def _c_mul(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) * dtype(other), dtype)


def _c_rmul(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) * dtype(self), dtype)


def _c_truediv(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    if _RANK[dtype] <= _RANK[np.int64]:
        # Integer result: C truncating division (GT4Py result dtype is INT).
        return _wrap(_int_div(int(self), int(other)), dtype)
    return _wrap(dtype(self) / dtype(other), dtype)


def _c_rtruediv(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    if _RANK[dtype] <= _RANK[np.int64]:
        return _wrap(_int_div(int(other), int(self)), dtype)
    return _wrap(dtype(other) / dtype(self), dtype)


def _c_floordiv(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) // dtype(other), dtype)


def _c_rfloordiv(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) // dtype(self), dtype)


def _c_mod(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) % dtype(other), dtype)


def _c_rmod(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) % dtype(self), dtype)


def _c_pow(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(self) ** dtype(other), dtype)


def _c_rpow(self: Any, other: Any) -> object:
    dtype = _promote(self, other)
    return _wrap(dtype(other) ** dtype(self), dtype)


def _c_neg(self: Any) -> object:
    return _wrap(np.negative(self), _dtype_of(self))


def _c_pos(self: Any) -> object:
    return _wrap(np.positive(self), _dtype_of(self))


def _c_abs(self: Any) -> object:
    return _wrap(np.absolute(self), _dtype_of(self))


# Install dunders after class definition: keeps single inheritance (a mixin
# would break `.dtype`) while sharing implementations. Names come from a dict
# so linters do not flag constant-string setattr.
_DUNDERS: dict[str, Any] = {
    "__add__": _c_add,
    "__radd__": _c_radd,
    "__sub__": _c_sub,
    "__rsub__": _c_rsub,
    "__mul__": _c_mul,
    "__rmul__": _c_rmul,
    "__truediv__": _c_truediv,
    "__rtruediv__": _c_rtruediv,
    "__floordiv__": _c_floordiv,
    "__rfloordiv__": _c_rfloordiv,
    "__mod__": _c_mod,
    "__rmod__": _c_rmod,
    "__pow__": _c_pow,
    "__rpow__": _c_rpow,
    "__neg__": _c_neg,
    "__pos__": _c_pos,
    "__abs__": _c_abs,
}

for _wrapper_cls in _WRAPPERS.values():
    for _name, _implementation in _DUNDERS.items():
        setattr(_wrapper_cls, _name, _implementation)


def _convert(value: object, precision: int) -> object:
    """Convert an assigned value to a wrapper scalar.

    Python floats/ints take the class precision, numpy scalars keep their
    dtype (pinning) and are re-wrapped, everything else passes through.
    """
    if type(value) is float:
        return _wrap(value, FLOAT_TYPES[precision])
    if type(value) is int:
        return _wrap(value, INT_TYPES[precision])
    if isinstance(value, (np.floating, np.integer)):
        return _wrap(value, _dtype_of(value))
    return value
