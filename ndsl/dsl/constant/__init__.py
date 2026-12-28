"""Mixed-precision constants declared on classes, with GT4Py/C expression semantics.

Constants are class attributes converted to wrapper scalars of the class
precision, combined with the same promotion rules GT4Py applies in stencils::

    from ndsl.dsl.constant import Constant, GlobalPrecisionConstant

    class MyConstants(Constant, precision=32):
        MULTIPLIER = 2.0         # float32
        N = 3                    # int32
        OFFSET = MULTIPLIER + 3  # float32: int32 + float32 -> float32
        HALF = N / 2             # int32 1: C truncating division

    class MyGlobalConstants(GlobalPrecisionConstant):
        GRAV = 9.80665  # precision defaults to NDSL_GLOBAL_PRECISION

Semantics, matching in-stencil GT4Py:

- Python floats/ints take the class precision on assignment; explicit numpy
  scalars keep their dtype (pinning: ``P = Float64(2.0)`` stays float64).
- Binary operations promote to the wider operand dtype (GT4Py ordering
  BOOL < INT8 < INT16 < INT32 < INT64 < FLOAT32 < FLOAT64).
- Python literals in expressions are typed by ``NDSL_GLOBAL_PRECISION``
  (GT4Py literal rule), not NEP 50 weak promotion.
- Integer division truncates toward zero; ``//`` and ``%`` floor like numpy.
- Constants are immutable after class creation; the class cannot be
  instantiated. ``_internal_``-prefixed attributes are stored as-is.

Static view follows Python semantics, runtime values follow GT4Py/C rules.
Known deviations: bool operands are converted rather than rejected, comparisons and
ufunc results follow numpy.
"""

from ndsl.dsl.constant.base import Constant, GlobalPrecisionConstant

__all__ = ["Constant", "GlobalPrecisionConstant"]
