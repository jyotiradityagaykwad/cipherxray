"""Strict input validation, type safety, and DoS/memory resource caps."""

from __future__ import annotations

import math
from typing import Any

# Hard resource caps (prevent CPU/memory exhaustion on CLI and local HTTP API)
MAX_BODY_BYTES = 128 * 1024  # 128 KiB
MAX_PREDICATE_K = 13
MIN_PREDICATE_K = 2
MAX_EXPR_LENGTH = 512
MAX_EXPR_DEPTH = 24
MAX_EXPR_TOKENS = 256
MAX_TRUTHTABLE_LEN = 1 << MAX_PREDICATE_K
MAX_SOLVER_N = 400
MIN_SOLVER_N = 8
MAX_SOLVER_M = 2000
MAX_SOLVER_SEEDS = 8
MAX_BLIND_DPLL_N = 40
MAX_BLIND_DPLL_NODES = 50000
MAX_STRETCH_C = 8.0
MIN_STRETCH_C = 1.0
MAX_ZETA_K = 14
MIN_ZETA_K = 4
MAX_FEISTEL_ROUNDS = 8
MIN_FEISTEL_ROUNDS = 1
MAX_SBOX_BITS = 8
MIN_SBOX_BITS = 4
MAX_SUBSET_N = 14
MIN_SUBSET_N = 4
MAX_OTP_SAMPLES = 500
MAX_SCHUR_K = 16
MAX_CONCURRENT_JOBS = 4
MAX_HTTP_CONNS = 16
MAX_BODY_DEADLINE_SEC = 5.0
MAX_JOB_DEADLINE_SEC = 20.0
MAX_LLL_ITERS = 2000
MAX_REQUEST_JSON_DEPTH = 8

FORBIDDEN_KEYS = frozenset({"__proto__", "constructor", "prototype", "__class__", "__dict__"})


class ValidationError(ValueError):
    """Raised when user or API input violates strict schema or safety bounds."""


def reject_forbidden_keys(obj: Any, depth: int = 0) -> None:
    """Recursively reject prototype-pollution / Python dunder keys and excessive nesting."""
    if depth > MAX_REQUEST_JSON_DEPTH:
        raise ValidationError("JSON nesting depth exceeded")
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (
                not isinstance(key, str)
                or key in FORBIDDEN_KEYS
                or (len(key) >= 4 and key.startswith("__") and key.endswith("__"))
            ):
                raise ValidationError("Forbidden or non-string object key")
            reject_forbidden_keys(value, depth + 1)
    elif isinstance(obj, list):
        if len(obj) > MAX_TRUTHTABLE_LEN:
            raise ValidationError("Array exceeds maximum allowed length")
        for item in obj:
            reject_forbidden_keys(item, depth + 1)


def require_dict(obj: Any, allowed_keys: frozenset[str] | None = None) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValidationError("Expected JSON object")
    reject_forbidden_keys(obj)
    if allowed_keys is not None:
        extra = set(obj.keys()) - allowed_keys
        if extra:
            raise ValidationError(f"Unexpected field(s): {', '.join(sorted(extra)[:5])}")
    return obj


def require_int(value: Any, name: str, lo: int, hi: int) -> int:
    # Reject bool explicitly because isinstance(True, int) is True in Python.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer")
    if value < lo or value > hi:
        raise ValidationError(f"{name} must be in [{lo}, {hi}]")
    return value


def require_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{name} magnitude exceeds float range") from exc
    if not math.isfinite(out):
        raise ValidationError(f"{name} must be finite (no NaN/Inf)")
    if out < lo or out > hi:
        raise ValidationError(f"{name} must be in [{lo}, {hi}]")
    return out


def require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a boolean")
    return value


def require_str(value: Any, name: str, min_len: int = 1, max_len: int = 256) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be a string")
    if len(value) < min_len or len(value) > max_len:
        raise ValidationError(f"{name} length must be in [{min_len}, {max_len}]")
    if "\x00" in value:
        raise ValidationError(f"{name} must not contain null bytes")
    return value


def require_choice(value: Any, name: str, choices: frozenset[Any]) -> Any:
    try:
        hash(value)
    except TypeError as exc:
        raise ValidationError(f"{name} must be a scalar value") from exc
    if not any(type(value) is type(c) and value == c for c in choices):
        raise ValidationError(f"{name} must be one of {sorted(map(str, choices))}")
    return value


def require_int_list(
    value: Any,
    name: str,
    min_len: int,
    max_len: int,
    item_lo: int,
    item_hi: int,
) -> list[int]:
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be a list of integers")
    if len(value) < min_len or len(value) > max_len:
        raise ValidationError(f"{name} length must be in [{min_len}, {max_len}]")
    out: list[int] = []
    for item in value:
        out.append(require_int(item, f"{name}[]", item_lo, item_hi))
    return out


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection when exporting text to CSV."""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\v", " ").replace("\f", " ")
    stripped = text.lstrip(" ")
    if stripped and stripped[0] in ("=", "+", "-", "@", "\t", "|"):
        return "'" + text
    return text
