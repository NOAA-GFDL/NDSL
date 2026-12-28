"""Base classes for class-declared mixed-precision constants."""

from typing import Any

from ndsl.dsl import NDSL_GLOBAL_PRECISION
from ndsl.dsl.constant.metaclass import ConstantMeta


class Constant(metaclass=ConstantMeta):
    """Base class for declaring mixed-precision constants as class attributes.

    The class keyword ``precision`` (bits) is inherited from the bases when
    omitted, defaulting to ``NDSL_GLOBAL_PRECISION``::

        class MyConstants(Constant, precision=32):
            MULTIPLIER = 2.0         # float32
            OFFSET = MULTIPLIER + 3  # GT4Py/C promotion rules

    Constants are immutable after class creation. See :mod:`ndsl.dsl.constant`
    for the expression semantics.
    """

    def __init_subclass__(cls, precision: int | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)


class GlobalPrecisionConstant(Constant, precision=NDSL_GLOBAL_PRECISION):
    """Constant base class pinned to ``NDSL_GLOBAL_PRECISION``::

    class MyConstants(GlobalPrecisionConstant):
        GRAV = 9.80665
    """
