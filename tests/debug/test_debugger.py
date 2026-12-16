import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from ndsl import NDSLRuntime
from ndsl.boilerplate import get_factories_single_tile
from ndsl.config import Backend
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.debug import config as debug_config
from ndsl.debug import get_debugger
from ndsl.debug.debugger import Debugger, DebuggerStartFrom, SaveConfig
from ndsl.dsl.gt4py import PARALLEL, computation, interval, log
from ndsl.dsl.typing import FloatField
from tests.debug import restore_debugger


def test_debug_config_loader_reads_yaml(monkeypatch, tmp_path: Path) -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "control": {
                    "compute_domain_only": True,
                    "save_from": {"ndslruntime_name": "StencilA", "start_from_call": 2},
                },
                "save": {
                    "dir_name": str(tmp_path),
                    "stencils_or_class": ["StencilA"],
                    "track_parameter_by_name": ["alpha"],
                    "save_all": False,
                },
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = debug_config._set_debugger_from_config()

        assert isinstance(debugger, Debugger)
        assert debugger.rank == 0
        assert debugger.save.stencils_or_class == ["StencilA"]
        assert debugger.save.track_parameter_by_name == ["alpha"]
        assert debugger.control.compute_domain_only is True
        assert debugger.save.dir_name == str(tmp_path)
        assert debugger.save.save_all is False
        assert debugger.control.save_from.ndslruntime_name == "StencilA"
        assert debugger.control.save_from.start_from_call == 2

    restore_debugger(old_value)


def test_debugger_start_from_threshold() -> None:
    start_from = DebuggerStartFrom(ndslruntime_name="StencilA", start_from_call=2)

    assert start_from.call_count == -1
    assert not start_from.can_run()

    start_from.record("other_runtime")
    assert start_from.call_count == -1
    assert not start_from.can_run()

    start_from.record("StencilA")
    assert start_from.call_count == 0
    assert not start_from.can_run()

    start_from.record("StencilA")
    start_from.record("StencilA")
    assert start_from.call_count == 2
    assert start_from.can_run()


def test_debugger_track_data_creates_track_file(tmp_path: Path) -> None:
    debugger = Debugger(
        save={"track_parameter_by_name": ["x"], "dir_name": str(tmp_path)},
        rank=1,
    )

    debugger.track_data({"x": np.arange(3), "y": np.arange(2)}, "MyStencil", is_in=True)

    track_file = (
        tmp_path / "debug" / "savepoints" / "R1" / "T000000_MyStencil-Call0-In.nc4"
    )
    assert track_file.exists()
    assert debugger.track_parameter_count["x"] == 1


def test_debugger_save_from_waits_until_threshold(tmp_path: Path) -> None:
    debugger = Debugger(
        control={
            "save_from": DebuggerStartFrom(
                ndslruntime_name="StencilA", start_from_call=1
            )
        },
        save=SaveConfig(
            stencils_or_class=["StencilA"],
            save_all=False,
            dir_name=str(tmp_path),
        ),
        rank=0,
    )

    output_file = (
        tmp_path / "debug" / "savepoints" / "R0" / "S000000_StencilA-Call0-In.nc4"
    )

    debugger.save_as_dataset({"x": np.arange(3)}, "StencilA", is_in=True)
    assert (
        not output_file.exists()
    ), "Debugger should not save before the configured call threshold"

    debugger.save_as_dataset({"x": np.arange(3)}, "StencilA", is_in=True)
    assert (
        output_file.exists()
    ), "Debugger should save once the start_from threshold is reached"
    assert debugger.step == 1


def test_ndslruntime_saves_data_for_python_backend(tmp_path: Path, monkeypatch) -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")

    # Set configuration to be read by the global debugger
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "save": {
                    "dir_name": str(tmp_path),
                    "stencils_or_class": ["DebugCode", "OtherStencil"],
                    "track_parameter_by_name": ["A", "B"],
                    "save_all": True,
                },
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)

        stencil_factory, quantity_factory = get_factories_single_tile(
            nx=5,
            ny=5,
            nz=3,
            nhalo=0,
            backend=Backend.python(),
        )

        A_ = quantity_factory.ones(dims=(I_DIM, J_DIM, K_DIM), units="n/a")
        B_ = quantity_factory.zeros(dims=(I_DIM, J_DIM, K_DIM), units="n/a")

        # Code definition needs to be done after `_set_debugger_from_config` so that the class
        # gets the correct monkey patching of it's __call__ method
        def copy_stencil(A: FloatField, B: FloatField):
            with computation(PARALLEL), interval(...):
                B = A

        class DebugCode(NDSLRuntime):
            def __init__(self, stencil_factory, quantity_factory):
                super().__init__(stencil_factory)
                self.copy = stencil_factory.from_dims_halo(
                    copy_stencil, compute_dims=(I_DIM, J_DIM, K_DIM)
                )

            def __call__(self, A: FloatField, B: FloatField):
                self.copy(A, B)

        code = DebugCode(stencil_factory, quantity_factory)
        code(A_, B_)

        qualname_of_locals = "test_ndslruntime_saves_data_for_python_backend.<locals>"

        input_file = (
            tmp_path
            / "debug"
            / "savepoints"
            / "R0"
            / f"S000000_{qualname_of_locals}.DebugCode-Call0-In.nc4"
        )
        output_file = (
            tmp_path
            / "debug"
            / "savepoints"
            / "R0"
            / f"S000003_{qualname_of_locals}.DebugCode-Call0-Out.nc4"
        )
        track_file_in = (
            tmp_path
            / "debug"
            / "savepoints"
            / "R0"
            / f"T000000_{qualname_of_locals}.DebugCode-Call0-In.nc4"
        )
        track_file_out = (
            tmp_path
            / "debug"
            / "savepoints"
            / "R0"
            / f"T000003_{qualname_of_locals}.DebugCode-Call3-Out.nc4"
        )

        assert input_file.exists(), "NDSLRuntime should save input data"
        assert output_file.exists(), "NDSLRuntime should save output data"
        assert track_file_in.exists(), "Debugger should track the stencil input data"
        assert track_file_out.exists(), "Debugger should track the stencil output data"
        assert debugger
        assert debugger.step == 4
        assert (A_.field[:] == B_.field[:]).all()

    restore_debugger(old_value)


def non_negative(field) -> bool:
    """Example custom catcher: catch negative values in a given field."""
    return (field[:] < 0).any()


def test_custom_catcher_apply_custom_condition_on_named_field(
    tmp_path: Path, monkeypatch
) -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "save": {"dir_name": str(tmp_path), "save_all": True},
                "catcher": {
                    "custom": [{"fields": ["B"], "catch": f"{__name__}.non_negative"}]
                },
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert len(debugger.catcher._resolved_custom_catchers) == 1

        stencil_factory, quantity_factory = get_factories_single_tile(
            nx=5,
            ny=5,
            nz=3,
            nhalo=0,
            backend=Backend.python(),
        )
        A_ = quantity_factory.ones(dims=(I_DIM, J_DIM, K_DIM), units="n/a")
        B_ = quantity_factory.zeros(dims=(I_DIM, J_DIM, K_DIM), units="n/a")

        def negate(A: FloatField, B: FloatField):
            with computation(PARALLEL), interval(...):
                B = -A

        stencil = stencil_factory.from_dims_halo(
            negate, compute_dims=(I_DIM, J_DIM, K_DIM)
        )

        with pytest.raises(RuntimeError, match="Custom catcher failed for field 'B'"):
            stencil(A_, B_)

    restore_debugger(old_value)


def catch_negative_sum_of_two_fields(a, b) -> bool:
    """Two-argument custom catcher: True when the sum of both fields is negative anywhere."""
    return ((a[:] + b[:]) < 0).any()


def test_custom_catcher_multiple_fields_run_independently(
    tmp_path: Path, monkeypatch
) -> None:
    """A one-argument catcher listed on several fields runs on each of them (OR)."""
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "save": {"dir_name": str(tmp_path), "save_all": True},
                "catcher": {
                    "custom": [
                        {
                            "fields": ["A", "B"],
                            "catch": f"{__name__}.non_negative",
                        }
                    ]
                },
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert len(debugger.catcher._resolved_custom_catchers) == 1

        stencil_factory, quantity_factory = get_factories_single_tile(
            nx=5,
            ny=5,
            nz=3,
            nhalo=0,
            backend=Backend.python(),
        )
        A_ = quantity_factory.ones(dims=(I_DIM, J_DIM, K_DIM), units="n/a")
        B_ = quantity_factory.zeros(dims=(I_DIM, J_DIM, K_DIM), units="n/a")

        def negate(A: FloatField, B: FloatField):
            with computation(PARALLEL), interval(...):
                B = -A

        stencil = stencil_factory.from_dims_halo(
            negate, compute_dims=(I_DIM, J_DIM, K_DIM)
        )

        # A stays positive but B becomes negative: the check must fire on B.
        with pytest.raises(RuntimeError, match="Custom catcher failed for field 'B'"):
            stencil(A_, B_)

    restore_debugger(old_value)


def test_field_checks_two_field_combination_runs_on_strict_pair(
    tmp_path: Path, monkeypatch
) -> None:
    """A two-argument custom catcher listed on two fields runs once on the pair (AND)."""
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "save": {"dir_name": str(tmp_path), "save_all": True},
                "catcher": {
                    "custom": [
                        {
                            "fields": ["A", "B"],
                            "catch": f"{__name__}.catch_negative_sum_of_two_fields",
                        }
                    ]
                },
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert len(debugger.catcher._resolved_custom_catchers) == 1

        stencil_factory, quantity_factory = get_factories_single_tile(
            nx=5,
            ny=5,
            nz=3,
            nhalo=0,
            backend=Backend.python(),
        )
        A_ = quantity_factory.ones(dims=(I_DIM, J_DIM, K_DIM), units="n/a")
        B_ = quantity_factory.zeros(dims=(I_DIM, J_DIM, K_DIM), units="n/a")

        def negate(A: FloatField, B: FloatField):
            with computation(PARALLEL), interval(...):
                B = -2.0 * A

        stencil = stencil_factory.from_dims_halo(
            negate, compute_dims=(I_DIM, J_DIM, K_DIM)
        )

        # A + B = 1 - 2 = -1 < 0: the pair triggers the catcher even though
        # neither field alone would satisfy a single-field condition here.
        with pytest.raises(
            RuntimeError, match=r"Custom catcher failed for fields \['A', 'B'\]"
        ):
            stencil(A_, B_)

    restore_debugger(old_value)


def test_custom_catcher_two_field_combination_passes_when_pair_is_clean(
    tmp_path: Path,
) -> None:
    """The two-argument catcher must not fire when the combination is clean."""
    from ndsl.debug.debugger import CatcherConfig

    catcher = CatcherConfig(
        custom=[
            {
                "fields": ["A", "B"],
                "catch": f"{__name__}.catch_negative_sum_of_two_fields",
            }
        ]
    )
    assert len(catcher._resolved_custom_catchers) == 1

    debugger = Debugger(catcher=catcher, save={"dir_name": str(tmp_path)}, rank=0)
    a = np.ones((2, 2, 2))
    b = np.zeros((2, 2, 2))
    # A + B is never negative: no error expected.
    debugger.custom_catcher({"A": a, "B": b}, "StencilX")


def test_custom_catcher_two_field_combination_skipped_when_field_missing(
    tmp_path: Path,
) -> None:
    """A combination catcher requires all listed fields in the same call."""
    from ndsl.debug.debugger import CatcherConfig

    catcher = CatcherConfig(
        custom=[
            {
                "fields": ["A", "B"],
                "catch": f"{__name__}.catch_negative_sum_of_two_fields",
            }
        ]
    )
    debugger = Debugger(catcher=catcher, save={"dir_name": str(tmp_path)}, rank=0)
    # B is absent: the combination check must be skipped, not crash.
    debugger.custom_catcher({"A": -np.ones((2, 2, 2))}, "StencilX")


def test_nan_catcher_catches_division_by_zero(tmp_path: Path, monkeypatch) -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "catcher": {"nan": True, "inf": True},
                "save": {"dir_name": str(tmp_path), "save_all": True},
            }
        )
    )

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert debugger.catcher.nan is True
        assert debugger.catcher.inf is True

        stencil_factory, quantity_factory = get_factories_single_tile(
            nx=5,
            ny=5,
            nz=3,
            nhalo=0,
            backend=Backend.python(),
        )

        A_ = quantity_factory.ones(dims=(I_DIM, J_DIM, K_DIM), units="n/a")
        B_ = quantity_factory.zeros(dims=(I_DIM, J_DIM, K_DIM), units="n/a")

        def divide_by_zero(A: FloatField, B: FloatField):
            with computation(PARALLEL), interval(...):
                B = A / 0.0

        def log_negative(A: FloatField) -> None:
            with computation(PARALLEL), interval(...):
                A = log(-1.0)

        inf_stencil = stencil_factory.from_dims_halo(
            divide_by_zero, compute_dims=(I_DIM, J_DIM, K_DIM)
        )

        nan_stencil = stencil_factory.from_dims_halo(
            log_negative, compute_dims=(I_DIM, J_DIM, K_DIM)
        )

        with pytest.raises(RuntimeError, match="Inf detected"):
            inf_stencil(A_, B_)

        with pytest.raises(RuntimeError, match="NaN detected"):
            nan_stencil(A_)

        # The offending data should have been dumped next to the savepoints,
        # with the "C" (check) prefix used for checker dumps.
        savepoints_dir = tmp_path / "debug" / "savepoints" / "R0"
        assert any(
            p.name.startswith("C") and "_Inf_" in p.name and p.name.endswith("-Out.nc4")
            for p in savepoints_dir.glob("C*_Inf_*-Out.nc4")
        ), "Debugger should dump data with a C-prefixed file when Inf is detected"

    restore_debugger(old_value)
