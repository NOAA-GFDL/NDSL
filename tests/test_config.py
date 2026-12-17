import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from ndsl.config import (
    CONFIG_ENV_VAR,
    NDSL_CONFIG,
    Config,
    ConfigSection,
    ReadOnlyOption,
)
from ndsl.debug.debugger import Debugger
from ndsl.dsl.optimization_config import OptimizationConfig

EXAMPLE_CONFIG_FILE = Path(__file__).parent.parent / "ndsl_config.example.yaml"

SECTION_SCHEMAS = {"OPTIMIZATION": OptimizationConfig, "DEBUG": Debugger}
"""Dataclass each section option is interpreted as (used to validate the example file)."""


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
    assert NDSL_CONFIG.DEBUG is None
    assert NDSL_CONFIG.OPTIMIZATION == {}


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


def test_sections_carry_default_on_the_class_but_no_env_var(clean_config):
    sections = Config.sections()
    assert set(sections) == {"DEBUG", "OPTIMIZATION"}
    assert all(isinstance(opt, ConfigSection) for opt in sections.values())
    assert sections["DEBUG"].default is None
    assert sections["OPTIMIZATION"].default == {}
    # sections have no env var: the yaml file is their single source
    assert all(opt.env_var == "" for opt in sections.values())
    assert Config.DEBUG.default is None  # class attribute is the descriptor
    assert NDSL_CONFIG.DEBUG is None  # instance attribute is the resolved value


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


def test_missing_NDSL_CONFIG_file_warns_and_uses_defaults(clean_config, monkeypatch):
    monkeypatch.setenv(CONFIG_ENV_VAR, str(clean_config / "does_not_exist.yaml"))
    with pytest.warns(RuntimeWarning, match="NDSL_CONFIG is set but .* is not a file"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file is None
    assert NDSL_CONFIG.LOGLEVEL == "info"


def test_unknown_yaml_keys_warn_and_are_ignored(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("NDSL_NOT_A_REAL_OPTION: true\nNDSL_LOGLEVEL: debug\n")
    with pytest.warns(RuntimeWarning, match="Unknown option.*NDSL_NOT_A_REAL_OPTION"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.LOGLEVEL == "debug"
    assert not hasattr(NDSL_CONFIG, "NDSL_NOT_A_REAL_OPTION")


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
    with pytest.raises(AttributeError, match="read-only"):
        NDSL_CONFIG.DEBUG = {"catch": {"nan": True}}
    assert NDSL_CONFIG.LOGLEVEL == "info"
    assert NDSL_CONFIG.DEBUG is None

    # the supported path still works: env var + reload
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.LOGLEVEL == "debug"


def test_section_from_yaml(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "NDSL_LOGLEVEL: debug\n"
        "OPTIMIZATION:\n"
        "  stree:\n"
        "    enabled: true\n"
        "    merger: {overcompute_horizontal: true}\n"
        "DEBUG:\n"
        "  catch: {nan: true}\n"
    )
    NDSL_CONFIG.reload()

    # sections keep native yaml types, scalars are stringified then converted
    assert NDSL_CONFIG.LOGLEVEL == "debug"
    assert NDSL_CONFIG.OPTIMIZATION == {
        "stree": {"enabled": True, "merger": {"overcompute_horizontal": True}}
    }
    assert NDSL_CONFIG.DEBUG == {"catch": {"nan": True}}


def test_section_yaml_value_must_be_a_mapping(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("OPTIMIZATION: true\n")
    with pytest.raises(TypeError, match="section 'OPTIMIZATION' must be a mapping"):
        NDSL_CONFIG.reload()


def test_section_env_vars_are_not_read(clean_config, monkeypatch):
    # NDSL_DEBUG_CONFIG / NDSL_OPTIMIZATION_CONFIG no longer exist: setting them
    # has no effect, the yaml file is the single source for sections
    monkeypatch.setenv("NDSL_DEBUG_CONFIG", "some_file.yaml")
    monkeypatch.setenv("NDSL_OPTIMIZATION_CONFIG", "other_file.yaml")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.DEBUG is None
    assert NDSL_CONFIG.OPTIMIZATION == {}


def _assert_section_keys_valid(section_name: str, value: dict, cls: type) -> None:
    """Every documented key of a section must be a field of the dataclass it maps to."""
    assert isinstance(value, dict), section_name
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, sub in value.items():
        assert key in fields, f"{section_name}.{key} is not a field of {cls.__name__}"
        if dataclasses.is_dataclass(fields[key].type) and isinstance(sub, dict):
            _assert_section_keys_valid(f"{section_name}.{key}", sub, fields[key].type)


def test_example_config_file_is_in_sync_with_declared_options():
    text = EXAMPLE_CONFIG_FILE.read_text()
    yaml.safe_load(text)  # the example file itself must be valid yaml

    scalar_options = {
        opt.env_var: opt
        for opt in Config.options().values()
        if not isinstance(opt, ConfigSection)
    }
    sections = Config.sections()

    # the commented-out option lines (above the "Example overrides" section) form
    # a valid yaml config: top-level option lines plus their indented continuations
    options_section = text.split("# Example overrides:")[0]
    option_lines = []
    for line in options_section.splitlines():
        if re.match(r"^# [A-Z][A-Z0-9_]*:", line) or re.match(r"^#  +\S", line):
            option_lines.append(line[2:])
    data = yaml.safe_load("\n".join(option_lines))

    # documented top-level keys are exactly the declared scalar env vars + sections
    assert set(data) == set(scalar_options) | set(sections)

    # documented scalar values are exactly the declared defaults
    for env_var, raw in data.items():
        if env_var in scalar_options:
            assert str(raw) == str(scalar_options[env_var].default), env_var

    # documented section keys are valid fields of the dataclass they map to
    for name in sections:
        _assert_section_keys_valid(name, data[name], SECTION_SCHEMAS[name])
