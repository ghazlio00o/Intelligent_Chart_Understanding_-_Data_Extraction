"""Validate the v1 contract without a third-party runtime dependency."""
import json
import math
from pathlib import Path
import re

from .normalization import label

SCHEMA_PATH = Path(__file__).with_name("chart_data_schema.json")


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


TYPES = {
    "null": lambda value: value is None,
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: type(value) is int,
    "number": _finite,
    "boolean": lambda value: type(value) is bool,
}


def _check(value, rule, path):
    def require(condition, message):
        if not condition:
            raise ValueError(f"{path}: {message}")

    types = rule.get("type", [])
    if isinstance(types, str):
        types = [types]
    require(not types or any(TYPES[kind](value) for kind in types), "invalid type")
    if "enum" in rule:
        require(value in rule["enum"], "unexpected enum value")
    if "const" in rule:
        require(value == rule["const"], "unexpected constant")
    if isinstance(value, dict):
        properties = rule.get("properties", {})
        require(set(rule.get("required", ())) <= value.keys(), "missing properties")
        if rule.get("additionalProperties") is False:
            require(value.keys() <= properties.keys(), "unknown properties")
        for key in value.keys() & properties.keys():
            _check(value[key], properties[key], f"{path}.{key}")
    if isinstance(value, list):
        require(rule.get("minItems", 0) <= len(value) <= rule.get("maxItems", float("inf")), "invalid length")
        for index, item in enumerate(value):
            _check(item, rule.get("items", {}), f"{path}[{index}]")
    if isinstance(value, str):
        require(len(value) >= rule.get("minLength", 0), "empty string")
        if "pattern" in rule:
            require(re.search(rule["pattern"], value), "pattern mismatch")
    if _finite(value):
        require(rule.get("minimum", -float("inf")) <= value <= rule.get("maximum", float("inf")), "out of range")
        if "exclusiveMinimum" in rule:
            require(value > rule["exclusiveMinimum"], "out of range")


def validate_chart(chart):
    """Raise ValueError for a contract v1 shape or semantic violation."""
    _check(chart, json.loads(SCHEMA_PATH.read_bytes()), "$")
    for cell in chart["cells"]:
        for key in ("category", "series"):
            if cell[key] != label(cell[key]["raw"]):
                raise ValueError(f"Inconsistent normalized {key}")
        value = cell["value"]
        if (value["value"] is not None) != (value["value_status"] == "normalized"):
            raise ValueError("Inconsistent numeric status")
        if (value["unit"] is not None) != (value["unit_status"] == "explicit"):
            raise ValueError("Inconsistent unit status")
        if value["unit"] and {item["unit"] for item in value["evidence"] if item["unit"]} != {value["unit"]}:
            raise ValueError("Canonical unit must have consistent evidence")
        if value["multiplier"] is not None and {item["multiplier"] for item in value["evidence"]
                                                 if item["multiplier"] is not None} != {value["multiplier"]}:
            raise ValueError("Multiplier must have consistent evidence")
        if value["scale_applied"] and (value["multiplier"] in (None, 1) or value["value"] is None):
            raise ValueError("Invalid applied scale")
        extracted = cell["status"] == "extracted"
        if extracted != (value["value"] is not None) or extracted == bool(cell["abstention_reason"]):
            raise ValueError("Inconsistent extraction status or abstention reason")
        if cell["geometry"]:
            x1, y1, x2, y2 = cell["geometry"]["bbox"]
            if x1 > x2 or y1 > y2:
                raise ValueError("Inverted bounding box")
