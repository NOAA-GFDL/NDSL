import dataclasses
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from ndsl.config import (
    CONFIG_VERSION,
    NDSL_CONFIG,
    BuildSection,
    Config,
    LoggingSection,
    RuntimeSection,
)
from ndsl.debug.debugger import Debugger
from ndsl.dsl.optimization_config import OptimizationConfig
from ndsl.internal.config_helpers import (
    CONFIG_ENV_VAR,
    ConfigSection,
    ReadOnlyOption,
    SectionOption,
)
from ndsl.save_config import main as save_config_main

SCHEMA_FILE = Path(__file__).parent.parent / "ndsl_config.schema.json"

SECTION_SCHEMAS = {"optimization": OptimizationConfig, "debug": Debugger}
"""Dataclass each free-form section is interpreted as (used to validate the schema)."""

JSON_TYPE = {str: "string", bool: "boolean", int: "integer"}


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
    assert NDSL_CONFIG.version == CONFIG_VERSION
    assert NDSL_CONFIG.logging.level == "info"
    assert NDSL_CONFIG.logging.all is False
    assert NDSL_CONFIG.build.orchestration_build_mode == "BuildAndRun"
    assert NDSL_CONFIG.build.literal_precision == "64"
    assert NDSL_CONFIG.runtime.unsafe_mode is False
    assert NDSL_CONFIG.test_n_threshold_samples == 0
    assert NDSL_CONFIG.debug is None
    assert NDSL_CONFIG.optimization == {}


def test_options_carry_type_default_and_env_var_on_the_class(clean_config):
    # the class attribute is the Option (type + default + env var), the instance
    # attribute is the resolved runtime value
    build_options = BuildSection.options()
    assert build_options["compiler_silence"].type is bool
    assert build_options["compiler_silence"].default is False
    assert build_options["compiler_silence"].env_var == "NDSL_COMPILER_SILENCE"
    logging_options = LoggingSection.options()
    assert logging_options["level"].type is str
    assert logging_options["level"].default == "info"
    assert logging_options["level"].env_var == "NDSL_LOGLEVEL"
    top_options = Config.options()
    assert top_options["test_n_threshold_samples"].type is int
    assert top_options["test_n_threshold_samples"].default == 0
    assert (
        top_options["test_n_threshold_samples"].env_var
        == "NDSL_TEST_N_THRESHOLD_SAMPLES"
    )
    assert top_options["version"].type is str
    assert top_options["version"].default == CONFIG_VERSION
    assert top_options["version"].env_var == ""
    assert LoggingSection.level.default == NDSL_CONFIG.logging.level


def test_sections_and_groups_are_declared_on_the_class(clean_config):
    sections = Config.sections()
    assert set(sections) == {"debug", "optimization", "logging", "runtime", "build"}
    raw = {k: v for k, v in sections.items() if isinstance(v, ConfigSection)}
    groups = {k: v for k, v in sections.items() if isinstance(v, SectionOption)}
    assert set(raw) == {"debug", "optimization"}
    assert set(groups) == {"logging", "runtime", "build"}
    # free-form sections have no env var: the yaml file is their single source
    assert all(opt.env_var == "" for opt in raw.values())
    assert raw["debug"].default is None
    assert raw["optimization"].default == {}
    assert groups["logging"].section_cls is LoggingSection
    assert groups["build"].section_cls is BuildSection
    assert groups["runtime"].section_cls is RuntimeSection
    # class attribute is the descriptor, instance attribute is the resolved value
    assert Config.debug.default is None
    assert NDSL_CONFIG.debug is None
    assert isinstance(NDSL_CONFIG.logging, LoggingSection)
    assert NDSL_CONFIG.logging.level == "info"


def test_option_rejects_default_of_wrong_type():
    with pytest.raises(TypeError, match="does not match declared type"):
        ReadOnlyOption(str, default=False, env_var="NDSL_WRONG")


def test_class_default_is_untouched_by_yaml_or_env(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("logging:\n  level: warning\n")
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "true")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.logging.level == "warning"
    assert NDSL_CONFIG.runtime.unsafe_mode is True
    assert LoggingSection.level.default == "info"
    assert RuntimeSection.unsafe_mode.default is False


def test_yaml_in_cwd_is_loaded(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("logging:\n  level: warning\n  all: true\n")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == config_file
    assert NDSL_CONFIG.logging.level == "warning"
    assert NDSL_CONFIG.logging.all is True
    # options absent from the yaml keep their built-in default
    assert NDSL_CONFIG.build.constants == BuildSection.constants.default


def test_yaml_from_NDSL_CONFIG_env_var(clean_config, monkeypatch):
    config_file = clean_config / "custom_name.yaml"
    config_file.write_text("build:\n  orchestration_build_mode: Build\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == config_file
    assert NDSL_CONFIG.build.orchestration_build_mode == "Build"


def test_NDSL_CONFIG_env_var_takes_precedence_over_cwd_yaml(clean_config, monkeypatch):
    cwd_file = clean_config / "ndsl_config.yaml"
    cwd_file.write_text("logging:\n  level: error\n")
    env_file = clean_config / "env.yaml"
    env_file.write_text("logging:\n  level: debug\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(env_file))
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file == env_file
    assert NDSL_CONFIG.logging.level == "debug"


def test_env_var_is_resolved_at_load_time_not_at_access(clean_config, monkeypatch):
    assert NDSL_CONFIG.logging.level == "info"
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    # not reloaded yet: the attribute still holds the load-time value
    assert NDSL_CONFIG.logging.level == "info"
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.logging.level == "debug"


def test_env_var_takes_precedence_over_yaml(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("logging:\n  level: error\nruntime:\n  unsafe_mode: false\n")
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.logging.level == "debug"
    # yaml still applies where the env var is not set
    assert NDSL_CONFIG.runtime.unsafe_mode is False
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "True")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.runtime.unsafe_mode is True


def test_group_leaf_env_var_takes_precedence_over_yaml(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "build:\n  orchestration_build_mode: Run\n  verbose_orchestration: true\n"
    )
    monkeypatch.setenv("ORCHESTRATION_BUILD_MODE", "Build")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.build.orchestration_build_mode == "Build"
    # other leaves of the same section still come from the yaml
    assert NDSL_CONFIG.build.verbose_orchestration is True


def test_missing_NDSL_CONFIG_file_warns_and_uses_defaults(clean_config, monkeypatch):
    monkeypatch.setenv(CONFIG_ENV_VAR, str(clean_config / "does_not_exist.yaml"))
    with pytest.warns(RuntimeWarning, match="NDSL_CONFIG is set but .* is not a file"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.config_file is None
    assert NDSL_CONFIG.logging.level == "info"


def test_unknown_yaml_keys_warn_and_are_ignored(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("not_a_real_option: true\ntest_n_threshold_samples: 3\n")
    with pytest.warns(RuntimeWarning, match="Unknown option.*not_a_real_option"):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.test_n_threshold_samples == 3
    assert not hasattr(NDSL_CONFIG, "not_a_real_option")


def test_unknown_group_keys_warn_and_are_ignored(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("logging:\n  levl: debug\n  level: warning\n")
    with pytest.warns(
        RuntimeWarning, match="Unknown option.*'levl'.*section 'logging'"
    ):
        NDSL_CONFIG.reload()

    assert NDSL_CONFIG.logging.level == "warning"


def test_options_have_typed_attributes(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "logging:\n  all: true\n"
        "test_n_threshold_samples: 7\n"
        "build:\n  literal_precision: 32\n"
    )
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.logging.all is True
    assert NDSL_CONFIG.test_n_threshold_samples == 7
    assert isinstance(NDSL_CONFIG.test_n_threshold_samples, int)
    assert NDSL_CONFIG.build.literal_precision == "32"


def test_undeclared_env_vars_are_ignored(clean_config, monkeypatch):
    monkeypatch.setenv("NDSL_CUSTOM_EXPERIMENT", "1")
    NDSL_CONFIG.reload()

    assert not hasattr(NDSL_CONFIG, "NDSL_CUSTOM_EXPERIMENT")
    with pytest.raises(AttributeError):
        NDSL_CONFIG.NDSL_DOES_NOT_EXIST


def test_bool_parsing_matches_legacy_semantics(clean_config, monkeypatch):
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "TRUE")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.runtime.unsafe_mode is True
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "1")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.runtime.unsafe_mode is False
    monkeypatch.setenv("NDSL_UNSAFE_MODE", "yes")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.runtime.unsafe_mode is False


def test_attribute_access_by_option_name(clean_config):
    assert NDSL_CONFIG.logging.level == "info"
    assert NDSL_CONFIG.build.orchestration_build_mode == "BuildAndRun"
    with pytest.raises(AttributeError):
        NDSL_CONFIG.NO_SUCH_OPTION


def test_option_write_is_blocked_by_the_descriptor(clean_config, monkeypatch):
    with pytest.raises(AttributeError, match="read-only"):
        NDSL_CONFIG.logging.level = "debug"
    with pytest.raises(AttributeError, match="read-only"):
        NDSL_CONFIG.logging = LoggingSection()
    with pytest.raises(AttributeError, match="read-only"):
        NDSL_CONFIG.debug = {"catch": {"nan": True}}
    assert NDSL_CONFIG.logging.level == "info"
    assert NDSL_CONFIG.debug is None

    # the supported path still works: env var + reload
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.logging.level == "debug"


def test_section_from_yaml(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "logging:\n"
        "  level: debug\n"
        "optimization:\n"
        "  stree:\n"
        "    enabled: true\n"
        "    merger: {overcompute_horizontal: true}\n"
        "debug:\n"
        "  catch: {nan: true}\n"
    )
    NDSL_CONFIG.reload()

    # sections keep native yaml types, scalars are stringified then converted
    assert NDSL_CONFIG.logging.level == "debug"
    assert NDSL_CONFIG.optimization == {
        "stree": {"enabled": True, "merger": {"overcompute_horizontal": True}}
    }
    assert NDSL_CONFIG.debug == {"catch": {"nan": True}}


def test_section_yaml_value_must_be_a_mapping(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("optimization: true\nlogging: true\n")
    with pytest.raises(TypeError, match="must be a mapping"):
        NDSL_CONFIG.reload()


def test_section_env_vars_are_not_read(clean_config, monkeypatch):
    # NDSL_DEBUG_CONFIG / NDSL_OPTIMIZATION_CONFIG no longer exist: setting them
    # has no effect, the yaml file is the single source for sections
    monkeypatch.setenv("NDSL_DEBUG_CONFIG", "some_file.yaml")
    monkeypatch.setenv("NDSL_OPTIMIZATION_CONFIG", "other_file.yaml")
    NDSL_CONFIG.reload()

    assert NDSL_CONFIG.debug is None
    assert NDSL_CONFIG.optimization == {}


def test_version_mismatch_raises(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("version: 2026.12.00\n")
    with pytest.raises(ValueError, match="version mismatch.*2026.12.00"):
        NDSL_CONFIG.reload()


def test_save_writes_the_resolved_config(clean_config, monkeypatch):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text(
        "logging:\n  level: debug\n"
        "optimization:\n  stree: {enabled: true}\n"
        "debug:\n  catch: {nan: true}\n"
    )
    NDSL_CONFIG.reload()

    out = clean_config / "saved.yaml"
    assert NDSL_CONFIG.save(out) == out

    # the saved file validates against the schema...
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.validate(yaml.safe_load(out.read_text()), schema)

    # ...and round-trips through reload
    monkeypatch.setenv(CONFIG_ENV_VAR, str(out))
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.config_file == out
    assert NDSL_CONFIG.version == CONFIG_VERSION
    assert NDSL_CONFIG.logging.level == "debug"
    assert NDSL_CONFIG.optimization == {"stree": {"enabled": True}}
    assert NDSL_CONFIG.debug == {"catch": {"nan": True}}


def test_save_defaults_to_the_loaded_file(clean_config):
    config_file = clean_config / "ndsl_config.yaml"
    config_file.write_text("logging:\n  level: debug\n")
    NDSL_CONFIG.reload()
    assert NDSL_CONFIG.save() == config_file
    assert "level: debug" in config_file.read_text()


def test_save_without_loaded_file_uses_cwd_default(clean_config):
    assert NDSL_CONFIG.config_file is None
    out = NDSL_CONFIG.save()
    assert out == clean_config / "ndsl_config.yaml"
    # a defaults-only save still validates against the schema (debug: null)
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.validate(yaml.safe_load(out.read_text()), schema)


def test_save_config_tool_writes_the_cwd_default(clean_config):
    save_config_main([])
    out = clean_config / "ndsl_config.yaml"
    assert out.is_file()
    data = yaml.safe_load(out.read_text())
    assert data["version"] == CONFIG_VERSION
    assert data["logging"] == {"level": "info", "all": False}
    # the file validates against the schema
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.validate(data, schema)


def test_save_config_tool_writes_the_resolved_config(clean_config, monkeypatch):
    # the tool writes the in-memory configuration: environment overrides included
    monkeypatch.setenv("NDSL_LOGLEVEL", "debug")
    NDSL_CONFIG.reload()
    save_config_main([])
    out = clean_config / "ndsl_config.yaml"
    assert yaml.safe_load(out.read_text())["logging"]["level"] == "debug"


def test_save_config_tool_refuses_to_overwrite(clean_config):
    out = clean_config / "ndsl_config.yaml"
    out.write_text("logging:\n  level: debug\n")
    with pytest.raises(SystemExit):
        save_config_main([])
    # the existing file is untouched
    assert "level: debug" in out.read_text()
    save_config_main(["--force"])
    assert yaml.safe_load(out.read_text())["logging"]["level"] == "info"


def test_save_config_tool_custom_path(clean_config):
    out = clean_config / "custom.yaml"
    save_config_main([str(out)])
    assert out.is_file()
    assert yaml.safe_load(out.read_text())["version"] == CONFIG_VERSION


def _assert_schema_keys_valid(section_name: str, subschema: dict, cls: type) -> None:
    """Every documented key of a free-form section schema must be a field of the dataclass it maps to."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, sub in subschema.get("properties", {}).items():
        assert key in fields, f"{section_name}.{key} is not a field of {cls.__name__}"
        if dataclasses.is_dataclass(fields[key].type) and "properties" in sub:
            _assert_schema_keys_valid(f"{section_name}.{key}", sub, fields[key].type)


def test_config_schema_is_valid_and_in_sync_with_declared_options():
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    scalar_options = {
        name: opt
        for name, opt in Config.options().items()
        if not isinstance(opt, ConfigSection)
    }
    sections = Config.sections()
    raw_sections = {k: v for k, v in sections.items() if isinstance(v, ConfigSection)}
    groups = {k: v for k, v in sections.items() if isinstance(v, SectionOption)}

    props = schema["properties"]
    assert schema["additionalProperties"] is False
    # documented top-level keys are exactly the declared scalar names + sections
    assert set(props) == set(scalar_options) | set(sections)

    # scalar options: json type and default match the declaration
    for name, opt in scalar_options.items():
        assert props[name]["type"] == JSON_TYPE[opt.type], name
        assert props[name]["default"] == opt.default, name

    # structured sections: leaves, defaults and json types match the declarations
    for name, sec_opt in groups.items():
        leaves = sec_opt.section_cls.options()
        sub = props[name]
        assert sub["additionalProperties"] is False, name
        assert set(sub["properties"]) == set(leaves), name
        for leaf, opt in leaves.items():
            leaf_schema = sub["properties"][leaf]
            assert leaf_schema["default"] == opt.default, f"{name}.{leaf}"
            if "type" in leaf_schema:
                assert leaf_schema["type"] == JSON_TYPE[opt.type], f"{name}.{leaf}"

    # free-form sections: documented keys are fields of the dataclass they map to
    for name in raw_sections:
        _assert_schema_keys_valid(name, props[name], SECTION_SCHEMAS[name])

    # the schema accepts a realistic configuration...
    validator.validate(
        {
            "version": CONFIG_VERSION,
            "test_n_threshold_samples": 2,
            "logging": {"level": "debug", "all": True},
            "runtime": {"unsafe_mode": True},
            "build": {"literal_precision": "32", "orchestration_build_mode": "Build"},
            "optimization": {
                "stree": {"kernelize": True, "merger": {"order": "KJI"}},
            },
            "debug": {
                "catch": {"nan": True},
                "save": {"save_all": True},
            },
        }
    )
    # ...and rejects unknown keys and invalid values
    with pytest.raises(jsonschema.ValidationError):
        validator.validate({"not_an_option": 1})
    with pytest.raises(jsonschema.ValidationError):
        validator.validate({"logging": {"level": "chatty"}})
