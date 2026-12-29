"""Metaclass machinery for class-declared mixed-precision constants."""

from typing import Any, Never

from ndsl.dsl import NDSL_GLOBAL_PRECISION
from ndsl.dsl.constant.wrappers import _convert

_ALLOWED_PRECISIONS: list[int] = [32, 64]
"""Bit precisions supported by `Constant` subclasses."""


def _resolve_precision(bases: tuple[type, ...], precision: int | None) -> int:
    """Resolve a class precision: explicit kwarg, else inherited, else global default."""
    if precision is not None:
        if precision not in _ALLOWED_PRECISIONS:
            raise ValueError(
                f"precision must be one of {_ALLOWED_PRECISIONS}, got {precision!r}"
            )
        return precision
    for base in bases:
        inherited = base.__dict__.get("_internal_precision")
        if inherited is not None:
            return int(inherited)
    return NDSL_GLOBAL_PRECISION


def _immutable_error(cls: type, name: str) -> str:
    return (
        f"cannot modify {cls.__name__}.{name}: constants are immutable after "
        "class creation; declare them in the class body"
    )


class _ConstantNamespace(dict):
    """Class-body namespace converting assigned scalars to wrapper scalars.

    Returned by `ConstantMeta.__prepare__` so conversion happens during class
    body execution: later expressions in the body already see wrappers and
    follow the GT4Py/C promotion rules.
    """

    def __init__(self, precision: int) -> None:
        super().__init__()
        self._precision = precision

    def __setitem__(self, name: str, value: object) -> None:
        if name.startswith("_internal_"):
            super().__setitem__(name, value)
            return
        super().__setitem__(name, _convert(value, self._precision))


class ConstantMeta(type):
    """Metaclass of `Constant`: converts constants at declaration, then freezes it.

    Class keyword ``precision`` (bits); inherited from the bases when omitted,
    defaulting to ``NDSL_GLOBAL_PRECISION``. Post-creation assignment and
    deletion raise ``AttributeError``.
    """

    @classmethod
    def __prepare__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        /,
        **kwargs: Any,
    ) -> _ConstantNamespace:
        precision = kwargs.pop("precision", None)
        return _ConstantNamespace(_resolve_precision(bases, precision))

    def __new__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict,
        precision: int | None = None,
        **kwargs: Any,
    ) -> "ConstantMeta":
        precision = _resolve_precision(bases, precision)
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        type.__setattr__(cls, "_internal_precision", precision)
        return cls

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict,
        precision: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, bases, namespace)

    def __setattr__(cls, name: str, value: object) -> None:
        raise AttributeError(_immutable_error(cls, name))

    def __delattr__(cls, name: str) -> None:
        raise AttributeError(_immutable_error(cls, name))

    def __call__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError(
            f"{cls.__name__} is a constant declaration class and cannot be "
            "instantiated; declare constants as class attributes"
        )
