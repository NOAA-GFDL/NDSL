import pytest

from ndsl.config import NDSL_CONFIG
from ndsl.dsl.optimization_config import (
    OptimizationConfig,
    OptimizationHint,
    OptimizationOption,
)
from ndsl.internal.config_helpers import CONFIG_ENV_VAR


@pytest.fixture
def reload_config_after_test(monkeypatch):
    """Re-resolve NDSL_CONFIG after monkeypatch undoes its env changes."""
    yield
    monkeypatch.undo()
    NDSL_CONFIG.reload()


def test_get_default_converts_boolean_optimization_options(
    tmp_path, monkeypatch, reload_config_after_test
) -> None:
    config_file = tmp_path / "ndsl_config.yaml"
    config_file.write_text(
        "optimization:\n"
        "  stree:\n"
        "    kernelize: true\n"
        "  serial_cpu_vectorization:\n"
        "    enabled: false\n"
        "    coarsen_guards: true\n"
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()

    config = OptimizationConfig.get_default()

    assert config.stree.kernelize is OptimizationOption.APPLY
    assert config.serial_cpu_vectorization.enabled is OptimizationOption.DO_NOT_APPLY
    assert config.serial_cpu_vectorization.coarsen_guards is OptimizationOption.APPLY


def test_get_default_from_central_yaml_section(
    tmp_path, monkeypatch, reload_config_after_test
) -> None:
    config_file = tmp_path / "ndsl_config.yaml"
    config_file.write_text(
        "optimization:\n"
        "  hint: SERIAL\n"
        "  stree:\n"
        "    kernelize: true\n"
        "  serial_cpu_vectorization:\n"
        "    enabled: false\n"
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()

    config = OptimizationConfig.get_default()

    assert config.hint is OptimizationHint.SERIAL
    assert config.stree.kernelize is OptimizationOption.APPLY
    assert config.serial_cpu_vectorization.enabled is OptimizationOption.DO_NOT_APPLY
    # keys absent from the section fall back to the dataclass defaults
    assert config.stree.merger.enabled is True
    assert config.gpu.common_gpu_xforms is False


def test_get_default_defaults_when_no_section(
    tmp_path, monkeypatch, reload_config_after_test
) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)  # no ndsl_config.yaml in CWD either
    NDSL_CONFIG.reload()

    config = OptimizationConfig.get_default()

    assert config.hint is OptimizationHint.AUTO
    assert config.stree.kernelize is OptimizationOption.AUTO


def test_invalid_enum_name_raises(
    tmp_path, monkeypatch, reload_config_after_test
) -> None:
    config_file = tmp_path / "ndsl_config.yaml"
    config_file.write_text("optimization:\n  stree:\n    kernelize: MAYBE\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()

    with pytest.raises(ValueError, match="Invalid value 'MAYBE' for 'kernelize'"):
        OptimizationConfig.get_default()
