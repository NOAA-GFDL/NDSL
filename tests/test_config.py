import logging
import re
from pathlib import Path

import pytest
import yaml

from ndsl.config import CONFIG_ENV_VAR, NDSL_CONFIG, Config, ReadOnlyOption

EXAMPLE_CONFIG_FILE = Path(__file__).parent.parent / "ndsl_config.example.yaml"


@pytest.fixture
def clean_config(monkeypatch, tmp_path):
    """Run the test with no NDSL_CONFIG env var and an empty CWD, restoring after."""
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    NDSL_CONFIG.reload()
    yield tmp_path
    monkeypatch.undo()
    NDSL_CONFIG.reload()


def test_defaults_without_yaml(clean_config):
    assert NDSL_CONFIG.config_file is None
    assert NDSL_CONFIG.LOGLEVEL == "info"
    assert NDSL_CONFIG.ORCHESTRATION_BUILD_MODE == "BuildAndRun"
    assert NDSL_CONFIG.LITERAL_PRECISION == "64"
    assert NDSL_CONFIG.UNSAFE_MODE is False
    assert NDSL_CONFIG.TEST_N_THRESHOLD_SAMPLES == 0
    assert NDSL_CONFIG.DEBUG_CONFIG == ""


def test_options_carry_type_default_and_env_var_on_the_class(clean_config):
    # the class attribute is the Option (type + default + env var), the instance
    # attribute is the resolved runtime value
    options = Config.options()
    assert options["COMPILER_SILENCE"].type is bool
    assert options["COMPILER_SILENCE"].default is False
    assert options["COMPILER_SILENCE"].env_var == "NDSL_COMPILER_SILENCE"
    assert options["LOGLEVEL"].type is str
    assert options["LOGLEVEL"].default == "info"
    assert options["LOGLEVEL"].env_var == "NDSL_LOGLEVEL"
    assert options["TEST_N_THRESHOLD_SAMPLES"].type is int
    assert options["TEST_N_THRESHOLD_SAMPLES"].default == 0
    assert (
        options["TEST_N_THRESHOLD_SAMPLES"].env_var == "NDSL_TEST_N_THRESHOLD_SAMPLES"
    )
    assert Config.LOGLEVEL.default == NDSL_CONFIG.LOGLEVEL


def test_option_rejects_default_of_wrong_type():
    with pytest.raises(TypeError, match="does not match declared type"):
        ReadOnlyOption(str, default=False, env_var="NDSL_WRONG")


def test_class_default_is_untouched_by_yaml_or_env(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("NDSL_LOGLEVEL: warning\n")
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "true")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.LOGLEVEL == "warning"
    assert NDSL_CONFIG.UNSAFE_MODE is True
    assert Config.LOGLEVEL.default == "info"
    assert Config.UNSAFE_MODE.default is False


def test_yaml_in_cwd_is_loaded(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("NDSL_LOGLEVEL: warning\nNDSL_LOG_ALL: true\n")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == config_file
    assert NDSL_CONFIG.LOGLEVEL == "warning"
    assert NDSL_CONFIG.LOG_ALL is True
    # options absent from the yaml keep their built-in default
    assert NDSL_CONFIG.CONSTANTS == Config.CONSTANTS.default


def test_yaml_from_NDSL_CONFIG_env_var(clean_config, monkeypatch):
    config_file = clean_config / "custom_name.yaml"
    config_file.write_text("ORCHESTRATION_BUILD_MODE: Build\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == config_file
    assert NDSL_CONFIG.ORCHESTRATION_BUILD_MODE == "Build"


def test_NDSL_CONFIG_env_var_takes_precedence_over_cwd_yaml(clean_config, monkeypatch):
    cwd_file = clean_config / "ndsl_config.yaml"
    cwd_file.write_text("NDSL_LOGLEVEL: error\n")
    env_file = clean_config / "env.yaml"
    env_file.write_text("NDSL_LOGLEVEL: debug\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(env_file))
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == env_file
    assert NDSL_CONFIG.LOGLEVEL == "debug"


def test_env_var_is_resolved_at_load_time_not_at_access(clean_config, monkeypatch):
    assert NDSL_CONFIG.LOGLEVEL == "info"
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    # not reloaded yet: the attribute still holds the load-time value
    assert NDSL_CONFIG.LOGLEVEL == "info"
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.LOGLEVEL == "debug"


def test_env_var_takes_precedence_over_yaml(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("NDSL_LOGLEVEL: error\nNDSL_UNSAFE_MODE: false\n")
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.LOGLEVEL == "debug"
    # yaml still applies where the env var is not set
    assert NDSL_CONFIG.UNSAFE_MODE is False
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "True")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.UNSAFE_MODE is True


def test_missing_NDSL_CONFIG_file_warns_and_uses_defaults(
    clean_config, monkeypatch, caplog
):
    monkeypatch.setenv(CONFIG_ENV_VAR, str(clean_config / "does_not_exist.yaml"))
    with caplog.at_level(logging.WARNING, logger="ndsl.config"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file is None
    assert NDSL_CONFIG.LOGLEVEL == "info"
    assert any(CONFIG_ENV_VAR in record.message for record in caplog.records)


def test_unknown_yaml_keys_warn_and_are_ignored(clean_config, caplog):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("NDSL_NOT_A_REAL_OPTION: true\nNDSL_LOGLEVEL: debug\n")
    with caplog.at_level(logging.WARNING, logger="ndsl.config"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.LOGLEVEL == "debug"
    assert not hasattr(NDSL_CONFIG, "NDSL_NOT_A_REAL_OPTION")
    assert any("NDSL_NOT_A_REAL_OPTION" in record.message for record in caplog.records)


def test_options_have_typed_attributes(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "NDSL_LOG_ALL: true\nNDSL_TEST_N_THRESHOLD_SAMPLES: 7\nNDSL_LITERAL_PRECISION: 32\n"
    )
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.LOG_ALL is True
    assert NDSL_CONFIG.TEST_N_THRESHOLD_SAMPLES == 7
    assert isinstance(NDSL_CONFIG.TEST_N_THRESHOLD_SAMPLES, int)
    assert NDSL_CONFIG.LITERAL_PRECISION == "32"


def test_undeclared_env_vars_are_ignored(clean_config, monkeypatch):
    monkeypatch.setenv("NDSL_CUSTOM_EXPERIMENT", "1")
    NDSL_CONFIG.reload()

    assert not hasattr(NDSL_CONFIG, "NDSL_CUSTOM_EXPERIMENT")
    with pytest.raises(AttributeError):
        NDSL_CONFIG.NDSL_DOES_NOT_EXIST


def test_bool_parsing_matches_legacy_semantics(clean_config, monkeypatch):
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "TRUE")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.UNSAFE_MODE is True
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "1")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.UNSAFE_MODE is False
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "yes")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.UNSAFE_MODE is False


def test_attribute_access_by_option_name(clean_config):
    assert NDSL_CONFIG.LOGLEVEL == "info"
    assert NDSL_CONFIG.ORCHESTRATION_BUILD_MODE == "BuildAndRun"
    with pytest.raises(AttributeError):
        NDSL_CONFIG.NO_SUCH_OPTION


def test_option_write_is_blocked_by_the_descriptor(clean_config, monkeypatch):
    with pytest.raises(AttributeError, match="read-only"):
        NDSL_CONFIG.LOGLEVEL = "debug"
    assert NDSL_CONFIG.LOGLEVEL == "info"

    # the supported path still works: env var + reload
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.LOGLEVEL == "debug"


def test_example_config_file_is_in_sync_with_declared_options():
    text = EXAMPLE_CONFIG_FILE.read_text()
    yaml.safe_load(text)  # the example file itself must be valid yaml

    # every documented option key (env var name) must be a declared option
    documented = set(re.findall(r"^# ([A-Z][A-Z0-9_]+):", text, re.MULTILINE))
    declared = {opt.env_var: opt for opt in Config.options().values()}
    assert documented == set(declared)

    # the commented-out option lines (above the "Example overrides" section)
    # form a valid yaml config whose values are exactly the declared defaults
    options_section = text.split("# Example overrides:")[0]
    option_lines = [
        line[2:]
        for line in options_section.splitlines()
        if re.match(r"^# [A-Z][A-Z0-9_]+:", line)
    ]
    data = yaml.safe_load("\n".join(option_lines))
    assert set(data) == set(declared)
    for env_var, raw in data.items():
        assert str(raw) == str(declared[env_var].default), env_var
