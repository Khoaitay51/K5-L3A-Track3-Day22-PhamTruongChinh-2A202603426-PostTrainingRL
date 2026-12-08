"""Bonus S3: Strict JSON output verifier for net_quantity."""

import json
import re

_C0_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_net_quantity_json(text: str) -> int | None:
    """Parse JSON object containing only an integer 'net_quantity' field.

    Rejects duplicate keys, booleans, floats, strings, extra keys, and malformed JSON.
    """
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Score JSON output against canonical C0 integer answer."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _C0_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
