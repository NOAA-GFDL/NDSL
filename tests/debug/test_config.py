from ndsl.config import NDSL_CONFIG
from ndsl.debug.config import get_debugger
from ndsl.debug.debugger import Debugger
from ndsl.internal.config_helpers import CONFIG_ENV_VAR


def test_no_debugger_if_no_debug_section(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)  # no ndsl_config.yaml in CWD either
    NDSL_CONFIG.reload()
    try:
        assert get_debugger(force_reload=True) is None
    finally:
        monkeypatch.undo()
        NDSL_CONFIG.reload()
        get_debugger(force_reload=True)


def test_debugger_from_central_yaml_debug_section(monkeypatch, tmp_path) -> None:
    config_file = tmp_path / "ndsl_config.yaml"
    config_file.write_text(
        "debug:\n"
        "  control: {execute_only_on_rank: 0}\n"
        "  save: {dir_name: ./debug_out, save_all: true}\n"
        "  catch: {nan: true, inf: false}\n"
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()
    try:
        debugger = get_debugger(force_reload=True)
        assert isinstance(debugger, Debugger)
        assert debugger.control.execute_only_on_rank == 0
        assert debugger.save.dir_name == "./debug_out"
        assert debugger.save.save_all is True
        assert debugger.catch.nan is True
        assert debugger.catch.inf is False
    finally:
        monkeypatch.undo()
        NDSL_CONFIG.reload()
        get_debugger(force_reload=True)
