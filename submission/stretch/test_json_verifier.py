"""Unit tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize("text,answer,expected", [
    ('{"net_quantity": 12}', "12", 1.0),
    ('  {"net_quantity": -24}\n', "-24", 1.0),
    ('{"net_quantity": 0}', "0", 1.0),
])
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_net_quantity_json(text, answer, truncated=False) == expected
    assert parse_net_quantity_json(text) == int(answer)


def test_rejects_duplicate_keys():
    assert verify_net_quantity_json('{"net_quantity": 99, "net_quantity": 12}', "12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_rejects_boolean_values(text, answer):
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 13}', "12", False),
    ('{"net_quantity": 12.0}', "12", False),
    ('{"net_quantity": "12"}', "12", False),
    ('{"net_quantity": 12, "unit": "sp"}', "12", False),
    ('{}', "12", False),
    ('[12]', "12", False),
    ('not json {"net_quantity": 12}', "12", False),
    ('{"net_quantity": 12}', "12", True),
])
def test_rejects_invalid_shapes_and_wrong_values(text, answer, truncated):
    assert verify_net_quantity_json(text, answer, truncated) == 0.0
