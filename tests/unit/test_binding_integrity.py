"""Regression coverage for contradictory EDA service bindings."""

import pytest

from deepthought.eda.contracts import CanonicalSubjects
from deepthought.eda.subject_validator import validate_service_bindings


INPUT = CanonicalSubjects.INPUT_RECEIVED
RANKED = CanonicalSubjects.RESPONSE_RANKED


def validate(entry):
    return validate_service_bindings(
        {"service_bindings": {"gateway": {"subscribe": [entry]}}}
    )


def test_matching_fields_and_aliases():
    assert validate({
        "canonical_subject": RANKED,
        "event_subject": "EventSubjects.RESPONSE_RANKED",
        "legacy_aliases": ["dtr.response.ranked", "dtr.llm.response_generated"],
    }) == []
    assert validate({"event_subject": "EventSubjects.INPUT_RECEIVED"}) == []
    assert validate({"canonical_subject": INPUT}) == []


def test_conflicting_fields_are_rejected():
    result = validate({
        "canonical_subject": INPUT,
        "event_subject": "EventSubjects.RESPONSE_RANKED",
    })
    assert len(result) == 1
    assert result[0].reason == "binding subjects disagree"
    assert result[0].canonical_subject == INPUT


@pytest.mark.parametrize("entry", [
    {"canonical_subject": INPUT, "event_subject": "EventSubjects.DOES_NOT_EXIST"},
    {"canonical_subject": INPUT, "event_subject": "dtr.input.received"},
    {"canonical_subject": "EventSubjects.INPUT_RECEIVED"},
    {"canonical_subject": None, "event_subject": INPUT},
    {"canonical_subject": "dtr.unknown.v1"},
    {},
])
def test_invalid_fields_cannot_hide_behind_valid_fields(entry):
    assert validate(entry)


@pytest.mark.parametrize("aliases", [
    ["dtr.response.ranked"], ["dtr.input.received.v1"], ["unknown"],
    ["dtr.input.received", "dtr.input.received"], "dtr.input.received", [None],
])
def test_invalid_aliases(aliases):
    assert validate({"canonical_subject": INPUT, "legacy_aliases": aliases})


@pytest.mark.parametrize("config", [
    {"service_bindings": []},
    {"service_bindings": {"s": None}},
    {"service_bindings": {"s": {"publish": "not a list"}}},
    {"service_bindings": {"s": {"publish": [None]}}},
])
def test_malformed_configuration_returns_violations(config):
    assert validate_service_bindings(config)


def test_empty_yaml_returns_violation(tmp_path):
    path = tmp_path / "empty.yml"
    path.write_text("", encoding="utf-8")
    assert validate_service_bindings(path)
