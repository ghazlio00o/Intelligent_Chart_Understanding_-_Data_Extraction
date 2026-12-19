"""Conservative normalization of explicit value and unit evidence."""
from decimal import Decimal, InvalidOperation
import math
import re
import unicodedata

UNITS = frozenset(("count", "percent", "proportion", "percentage_point", "USD", "CAD", "AUD", "NZD",
                   "EUR", "GBP", "kg", "g", "tonne", "tonne_CO2e", "year"))
EXPLICIT_UNITS = {
    "%": "percent", "percent": "percent", "proportion": "proportion", "pp": "percentage_point",
    "percentage points": "percentage_point", "€": "EUR",
    **{code.casefold(): code for code in UNITS},
}
SCALE_WORDS = {"thousand": 1000, "million": 1000000, "billion": 1000000000}
DOLLAR = {"USD", "CAD", "AUD", "NZD"}
TOKEN = re.compile(
    r"^\s*(?:(USD|CAD|AUD|NZD|EUR|GBP|[$€£])\s*)?"
    r"([+-]?\s*[0-9][0-9., ']*|[+-]?[.,][0-9]+)"
    r"\s*(K|M|B|thousand|million|billion)?\s*"
    r"(percentage points|proportion|percent|pp|%|USD|CAD|AUD|NZD|EUR|GBP|[€$£])?\s*$",
    re.IGNORECASE,
)


def label(raw):
    normalized = " ".join(unicodedata.normalize("NFKC", raw or "").casefold().split())
    return {"raw": raw, "normalized": normalized or None}


def unit_evidence(source, text, *, unit=None, multiplier=None):
    if unit is not None and unit not in UNITS:
        raise ValueError("Unrecognized canonical unit")
    if multiplier is not None and (type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier <= 0):
        raise ValueError("Multiplier must be finite and positive")
    if not isinstance(source, str) or not source.strip() or not isinstance(text, str) or not text.strip():
        raise ValueError("Unit evidence needs a source and visible text or recorded metadata")
    return dict(source=source, text=text, unit=unit, multiplier=multiplier)


def decimal_token(token, decimal_mark):
    token = token.strip()
    sign = token[0] if token and token[0] in "+-" else ""
    token = token[1:].lstrip() if sign else token
    if decimal_mark is None:
        if "." in token and "," in token:
            decimal_mark = "." if token.rfind(".") > token.rfind(",") else ","
        elif re.fullmatch(r"[1-9]\d{0,2}[.,]\d{3}", token):
            return None
        elif token.count(".") == 1:
            decimal_mark = "."
        elif token.count(",") == 1:
            decimal_mark = ","
    mark = decimal_mark
    if mark is not None and token.count(mark) > 1:
        return None
    integer, sep, fraction = token.partition(mark) if mark else (token, "", "")
    separators = set(integer) & set("., '")
    if separators:
        if len(separators) != 1:
            return None
        delimiter = next(iter(separators))
        if not re.fullmatch(r"[1-9]\d{0,2}(?:" + re.escape(delimiter) + r"\d{3})+", integer):
            return None
        integer = integer.replace(delimiter, "")
    if (integer and not integer.isascii()) or (integer and not integer.isdigit()):
        return None
    if sep and not re.fullmatch(r"\d+", fraction):
        return None
    try:
        return Decimal(sign + (integer or "0") + ("." + fraction if sep else ""))
    except InvalidOperation:
        return None


def normalize_value(raw, *, evidence=(), decimal_mark=None, input_basis="display", scale_symbols=None):
    """Normalize once from display units, or preserve the magnitude of a base value."""
    if decimal_mark not in (None, ".", ",") or input_basis not in ("display", "base"):
        raise ValueError("Invalid numeric parsing context")
    if raw is not None and type(raw) not in (int, float, str):
        raise ValueError("Raw value must be JSON text, number or null")
    proofs = [unit_evidence(**item) for item in evidence]
    number, symbols, unresolved_scale = None, set(), False
    status = "missing"
    text = unicodedata.normalize("NFKC", str(raw)).strip().replace("−", "-") if raw is not None else ""
    if type(raw) in (int, float):
        try:
            finite = math.isfinite(raw)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("Raw numeric value must be finite")
        number = Decimal(str(raw))
    elif text.casefold() not in ("", "n/a", "na", "null", "unknown", "—", "-", "–"):
        status = "ambiguous_format"
        match = TOKEN.fullmatch(text)
        if match:
            prefix, token, suffix_scale, suffix_unit = match.groups()
            number = decimal_token(token, decimal_mark)
            for candidate in filter(None, (prefix, suffix_unit)):
                canonical = EXPLICIT_UNITS.get(candidate.casefold())
                if canonical:
                    proofs.append(unit_evidence("value_token", candidate, unit=canonical))
                elif candidate in ("$", "£"):
                    symbols.add(candidate)
                    proofs.append(unit_evidence("value_token", candidate))
            if suffix_scale:
                factor = SCALE_WORDS.get(suffix_scale.casefold())
                if factor is None:
                    factor = (scale_symbols or {}).get(suffix_scale.upper())
                unresolved_scale = factor is None
                proofs.append(unit_evidence("value_token", suffix_scale, multiplier=factor))
    # Legacy metadata can explicitly carry an unresolved currency symbol.
    symbols.update(item["text"] for item in proofs if item["unit"] is None and item["text"] in ("$", "£"))
    units = {item["unit"] for item in proofs if item["unit"]}
    unit = next(iter(units)) if len(units) == 1 else None
    expected_currencies = {"$": DOLLAR, "£": {"GBP"}}
    if len(units) > 1 or (unit and any(unit not in expected_currencies[symbol] for symbol in symbols)) or len(symbols) > 1:
        unit, unit_status = None, "conflict"
    elif unit:
        unit_status = "explicit"
    else:
        unit_status = "ambiguous" if symbols else "unknown"
    scales = {item["multiplier"] for item in proofs if item["multiplier"] is not None}
    scale = next(iter(scales)) if len(scales) == 1 else None
    applied = False
    value = None
    if number is not None:
        if len(scales) > 1:
            status = "conflicting_scale"
        elif unresolved_scale:
            status = "unknown_scale"
        else:
            applied = input_basis == "display" and scale not in (None, 1)
            try:
                value = float(number * Decimal(str(scale)) if applied else number)
            except (OverflowError, InvalidOperation):
                value = None
            if value is not None and math.isfinite(value):
                status = "normalized"
            else:
                value, applied, status = None, False, "ambiguous_format"
    return dict(raw=raw, value=value, unit=unit, multiplier=scale, scale_applied=applied,
                unit_status=unit_status, value_status=status, evidence=proofs)
