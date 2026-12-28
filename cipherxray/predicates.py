"""Built-in verified predicates, S-boxes, and safe zero-eval Boolean expression parser."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .validation import (
    MAX_EXPR_DEPTH,
    MAX_EXPR_LENGTH,
    MAX_EXPR_TOKENS,
    MAX_PREDICATE_K,
    MIN_PREDICATE_K,
    ValidationError,
)


def gf256_mul(a: int, b: int) -> int:
    a &= 0xFF
    b &= 0xFF
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


def gf256_pow(a: int, e: int) -> int:
    if e < 0:
        raise ValueError("Exponent must be non-negative")
    r = 1
    while e:
        if e & 1:
            r = gf256_mul(r, a)
        a = gf256_mul(a, a)
        e >>= 1
    return r


def gf256_trace(x: int) -> int:
    t = x
    for _ in range(7):
        x = gf256_mul(x, x)
        t ^= x
    return t & 1


def _f5_vec(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, x4: np.ndarray, x5: np.ndarray) -> np.ndarray:
    """Sarkar's 11-gate 1-resilient 5-variable core (arXiv:2510.01720)."""
    return (
        x3
        ^ x4
        ^ (x1 & (x3 ^ x5))
        ^ (x2 & (x4 ^ x5))
        ^ (x1 & x2 & (x3 ^ x4 ^ x5))
    )


def build_builtin_predicates() -> dict[str, dict[str, Any]]:
    """Return the 5 live-verified built-in cryptographic predicates + baseline XM5."""
    preds: dict[str, dict[str, Any]] = {}

    idx5 = np.arange(1 << 5, dtype=np.uint32)
    b5 = [(idx5 >> i) & 1 for i in range(5)]
    preds["P5"] = {
        "name": "P5",
        "label": "Goldreich P5 (x1^x2^x3^(x4&x5))",
        "k": 5,
        "tt": (b5[0] ^ b5[1] ^ b5[2] ^ (b5[3] & b5[4])).astype(np.uint8),
        "gates": 4,
        "split": (3, 2),
        "notes": "Classic baseline; vulnerable to n^1.5 birthday O(n^3) and 0.099n closed-loop.",
    }

    maj3 = ((b5[2] + b5[3] + b5[4]) >= 2).astype(np.uint8)
    preds["XM5"] = {
        "name": "XM5",
        "label": "XOR2-MAJ3 (x1^x2^MAJ(x3..x5))",
        "k": 5,
        "tt": (b5[0] ^ b5[1] ^ maj3).astype(np.uint8),
        "gates": 6,
        "split": (2, 3),
        "notes": "AI=2 with 3 quadratic annihilators; vulnerable to n^2 birthday O(n^3).",
    }

    idx13 = np.arange(1 << 13, dtype=np.uint32)
    b13 = [(idx13 >> i) & 1 for i in range(13)]
    xor6 = b13[0] ^ b13[1] ^ b13[2] ^ b13[3] ^ b13[4] ^ b13[5]
    maj7 = ((b13[6] + b13[7] + b13[8] + b13[9] + b13[10] + b13[11] + b13[12]) >= 4).astype(np.uint8)
    preds["XOR6_MAJ7"] = {
        "name": "XOR6_MAJ7",
        "label": "XOR6-MAJ7 (biregular 6+7)",
        "k": 13,
        "tt": (xor6 ^ maj7).astype(np.uint8),
        "gates": 22,
        "split": (6, 7),
        "notes": "High resilience (6) and compact 22 gates, but monotone bias (eps=0.3125).",
    }

    maj5 = ((b13[3] + b13[4] + b13[5] + b13[6] + b13[7]) >= 3).astype(np.uint8)
    ip5 = (b13[3] & b13[8]) ^ (b13[4] & b13[9]) ^ (b13[5] & b13[10]) ^ (b13[6] & b13[11]) ^ (b13[7] & b13[12])
    preds["P13_MM"] = {
        "name": "P13_MM",
        "label": "P13-MM (Sarkar Eq. 5, 25g)",
        "k": 13,
        "tt": (b13[0] ^ b13[1] ^ b13[2] ^ ip5 ^ maj5).astype(np.uint8),
        "gates": 25,
        "split": None,
        "notes": "Flat Walsh (eps=0.03125) and 25 gates, but AI=3 and MM u-slot structure.",
    }

    f1 = _f5_vec(b13[0], b13[1], b13[2], b13[3], b13[4])
    f2 = _f5_vec(b13[2], b13[3], b13[0], b13[1], b13[4])
    df = f1 ^ f2
    w6 = b13[6] + b13[7] + b13[8] + b13[9] + b13[10] + b13[11]
    g1_maj = b13[12] ^ ((w6 + b13[5]) >= 4).astype(np.uint8)
    g2_maj = b13[5] ^ ((w6 + b13[12]) >= 4).astype(np.uint8)
    preds["P13_IS_Maj"] = {
        "name": "P13_IS_Maj",
        "label": "P13-IS-Maj (Indirect Sum, 50g)",
        "k": 13,
        "tt": (f1 ^ g1_maj ^ (df & (g1_maj ^ g2_maj))).astype(np.uint8),
        "gates": 50,
        "split": None,
        "notes": "Exact 50 gates, res=3, deg=7, AI=5, zero finite-field inversion trapdoor.",
    }

    inv256 = np.array([0 if y == 0 else gf256_pow(y, 254) for y in range(256)], dtype=np.uint8)
    tr1 = np.array([gf256_trace(int(inv256[y])) for y in range(256)], dtype=np.uint8)
    tr2 = np.array([gf256_trace(gf256_mul(2, int(inv256[y]))) for y in range(256)], dtype=np.uint8)
    y_byte = (idx13 >> 5) & 0xFF
    g1_inv, g2_inv = tr1[y_byte], tr2[y_byte]
    preds["P13_IS_Inv"] = {
        "name": "P13_IS_Inv",
        "label": "P13-IS-Inv (AES-Inv IS, ~95g)",
        "k": 13,
        "tt": (f1 ^ g1_inv ^ (df & (g1_inv ^ g2_inv))).astype(np.uint8),
        "gates": 95,
        "split": None,
        "notes": "Black-box champ: res=2, deg=10, AI=5, eps=0.03125; Tseitin exposes y*w=1.",
    }
    return preds


BUILTIN_SBOXES: dict[str, dict[str, Any]] = {
    "PRESENT": {
        "bits": 4,
        "table": [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2],
        "notes": "PRESENT 4-bit optimal lightweight S-box (bijective, DDT=4, LAT=4).",
    },
    "KECCAK_CHI4": {
        "bits": 4,
        "table": [],
        "notes": "4-bit cyclic Keccak-chi toy mapping (quadratic deg=2).",
    },
    "AFFINE_WEAK": {
        "bits": 4,
        "table": [((x ^ ((x << 1) & 0xF)) ^ 0x5) & 0xF for x in range(16)],
        "notes": "Intentionally broken affine 4-bit box (DDT=16, LAT=8, deg=1).",
    },
}


def _keccak_chi(x: int, bits: int) -> int:
    mask = (1 << bits) - 1
    out = 0
    for i in range(bits):
        a = (x >> i) & 1
        b = (x >> ((i + 1) % bits)) & 1
        c = (x >> ((i + 2) % bits)) & 1
        out |= (a ^ ((1 ^ b) & c)) << i
    return out & mask


BUILTIN_SBOXES["KECCAK_CHI4"]["table"] = [_keccak_chi(x, 4) for x in range(16)]
BUILTIN_SBOXES["KECCAK_CHI5"] = {
    "bits": 5,
    "table": [_keccak_chi(x, 5) for x in range(32)],
    "notes": "Real 5-bit Keccak chi row (bijective, quadratic deg=2, DDT=8).",
}


# =====================================================================
# Safe recursive-descent Boolean expression parser (ZERO eval / exec!)
# Grammar:
#   expr   := xor_e
#   xor_e  := or_e  ( '^' or_e )*
#   or_e   := and_e ( '|' and_e )*
#   and_e  := unary ( '&' unary )*
#   unary  := ('~' | '!') unary | primary
#   primary:= '0' | '1' | VAR | FUNC '(' arglist ')' | '(' expr ')'
# Functions: MAJ(e1, e2, ...), XOR(e1, ...), AND(e1, ...), OR(e1, ...), NOT(e1)
# =====================================================================
_TOKEN_RE = re.compile(
    r"\s*(?:(x\d+)|([A-Za-z_][A-Za-z0-9_]*)|([01])|([()^&|~!,]))"
)
_VAR_RE = re.compile(r"^x([1-9][0-9]?)$")
_ALLOWED_FUNCS = frozenset({"MAJ", "XOR", "AND", "OR", "NOT"})


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    if not isinstance(expr, str):
        raise ValidationError("Expression must be a string")
    if len(expr) == 0 or len(expr) > MAX_EXPR_LENGTH:
        raise ValidationError(f"Expression length must be in [1, {MAX_EXPR_LENGTH}]")
    if "\x00" in expr:
        raise ValidationError("Expression must not contain null bytes")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        if expr[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValidationError(f"Invalid syntax near character {pos}")
        pos = m.end()
        var, ident, const, sym = m.groups()
        if var is not None:
            vm = _VAR_RE.match(var)
            if not vm:
                raise ValidationError("Variables must be named x1..x13")
            vnum = int(vm.group(1))
            if vnum < 1 or vnum > MAX_PREDICATE_K:
                raise ValidationError(f"Variable index must be in x1..x{MAX_PREDICATE_K}")
            tokens.append(("VAR", str(vnum)))
        elif ident is not None:
            up = ident.upper()
            if up not in _ALLOWED_FUNCS:
                raise ValidationError(f"Unsupported identifier/function: {ident[:20]}")
            tokens.append(("FUNC", up))
        elif const is not None:
            tokens.append(("CONST", const))
        else:
            tokens.append(("SYM", sym))
        if len(tokens) > MAX_EXPR_TOKENS:
            raise ValidationError(f"Expression exceeds max token limit ({MAX_EXPR_TOKENS})")
    if not tokens:
        raise ValidationError("Empty Boolean expression")
    return tokens


class _SafeBoolParser:
    def __init__(self, tokens: list[tuple[str, str]], k: int, var_vecs: list[np.ndarray], n_rows: int):
        self.tokens = tokens
        self.pos = 0
        self.k = k
        self.var_vecs = var_vecs
        self.n_rows = n_rows
        self.depth = 0
        self.gate_est = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _take(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_EXPR_DEPTH:
            raise ValidationError(f"Expression nesting exceeds max depth ({MAX_EXPR_DEPTH})")

    def _leave(self) -> None:
        self.depth -= 1

    def parse(self) -> np.ndarray:
        val = self._xor_e()
        if self.pos != len(self.tokens):
            raise ValidationError("Unexpected trailing tokens in expression")
        return val

    def _xor_e(self) -> np.ndarray:
        left = self._or_e()
        while (tok := self._peek()) is not None and tok == ("SYM", "^"):
            self._take()
            right = self._or_e()
            left = left ^ right
            self.gate_est += 1
        return left

    def _or_e(self) -> np.ndarray:
        left = self._and_e()
        while (tok := self._peek()) is not None and tok == ("SYM", "|"):
            self._take()
            right = self._and_e()
            left = left | right
            self.gate_est += 1
        return left

    def _and_e(self) -> np.ndarray:
        left = self._unary()
        while (tok := self._peek()) is not None and tok == ("SYM", "&"):
            self._take()
            right = self._unary()
            left = left & right
            self.gate_est += 1
        return left

    def _unary(self) -> np.ndarray:
        tok = self._peek()
        if tok is not None and tok[0] == "SYM" and tok[1] in ("~", "!"):
            self._take()
            self._enter()
            try:
                return self._unary() ^ 1
            finally:
                self._leave()
        return self._primary()

    def _primary(self) -> np.ndarray:
        tok = self._peek()
        if tok is None:
            raise ValidationError("Unexpected end of expression")
        kind, val = self._take()
        if kind == "CONST":
            return np.full(self.n_rows, int(val), dtype=np.uint8)
        if kind == "VAR":
            idx = int(val) - 1
            return self.var_vecs[idx].copy()
        if kind == "SYM" and val == "(":
            self._enter()
            try:
                inner = self._xor_e()
                nxt = self._peek()
                if nxt != ("SYM", ")"):
                    raise ValidationError("Missing closing parenthesis ')'")
                self._take()
                return inner
            finally:
                self._leave()
        if kind == "FUNC":
            self._enter()
            try:
                nxt = self._peek()
                if nxt != ("SYM", "("):
                    raise ValidationError(f"Expected '(' after {val}")
                self._take()
                args: list[np.ndarray] = []
                if self._peek() == ("SYM", ")"):
                    raise ValidationError(f"Function {val} requires at least one argument")
                while True:
                    args.append(self._xor_e())
                    if len(args) > MAX_PREDICATE_K:
                        raise ValidationError("Too many arguments to function")
                    sep = self._peek()
                    if sep == ("SYM", ","):
                        self._take()
                        continue
                    if sep == ("SYM", ")"):
                        self._take()
                        break
                    raise ValidationError(f"Expected ',' or ')' in {val}(...)")
                if val == "NOT":
                    if len(args) != 1:
                        raise ValidationError("NOT takes exactly 1 argument")
                    return args[0] ^ 1
                if val == "XOR":
                    out = args[0]
                    for a in args[1:]:
                        out = out ^ a
                        self.gate_est += 1
                    return out
                if val == "AND":
                    out = args[0]
                    for a in args[1:]:
                        out = out & a
                        self.gate_est += 1
                    return out
                if val == "OR":
                    out = args[0]
                    for a in args[1:]:
                        out = out | a
                        self.gate_est += 1
                    return out
                if val == "MAJ":
                    if len(args) < 3 or len(args) % 2 == 0:
                        raise ValidationError("MAJ requires an odd number of arguments >= 3")
                    acc = np.zeros(self.n_rows, dtype=np.int32)
                    for a in args:
                        acc += a.astype(np.int32)
                    self.gate_est += max(2, 2 * len(args) - 2)
                    return (acc * 2 > len(args)).astype(np.uint8)
            finally:
                self._leave()
        raise ValidationError(f"Unexpected token {val}")


def parse_boolean_expression(expr: str) -> dict[str, Any]:
    """Safely parse a Boolean formula into a truth table over x1..xk (no eval!)."""
    tokens = _tokenize_expr(expr)
    max_var = max((int(v) for kind, v in tokens if kind == "VAR"), default=0)
    if max_var < MIN_PREDICATE_K:
        raise ValidationError(f"Expression must use at least x1..x{MIN_PREDICATE_K}")
    if max_var > MAX_PREDICATE_K:
        raise ValidationError(f"Expression exceeds max arity k={MAX_PREDICATE_K}")
    n_rows = 1 << max_var
    idx = np.arange(n_rows, dtype=np.uint32)
    var_vecs = [((idx >> i) & 1).astype(np.uint8) for i in range(max_var)]
    parser = _SafeBoolParser(tokens, max_var, var_vecs, n_rows)
    tt = parser.parse()
    return {
        "name": "CUSTOM_EXPR",
        "label": expr.strip()[:80],
        "k": max_var,
        "tt": (tt & 1).astype(np.uint8),
        "gates": max(1, parser.gate_est),
        "split": None,
        "notes": "Parsed safely via bounded recursive-descent parser (gate count is syntactic estimate).",
    }


def parse_truth_table_string(bitstr: str, gates: int | None = None) -> dict[str, Any]:
    """Parse a binary truth-table string of length 2^k (2 <= k <= 13)."""
    if not isinstance(bitstr, str):
        raise ValidationError("Truth table must be a binary string")
    if len(bitstr) > 32768:
        raise ValidationError("Truth table input string exceeds size cap")
    cleaned = "".join(bitstr.split())
    if not cleaned or any(ch not in ("0", "1") for ch in cleaned):
        raise ValidationError("Truth table must contain only '0' and '1'")
    n = len(cleaned)
    if n & (n - 1) != 0:
        raise ValidationError("Truth table length must be an exact power of 2")
    k = n.bit_length() - 1
    if k < MIN_PREDICATE_K or k > MAX_PREDICATE_K:
        raise ValidationError(f"Truth table arity k must be in [{MIN_PREDICATE_K}, {MAX_PREDICATE_K}]")
    tt = np.frombuffer(cleaned.encode("ascii"), dtype=np.uint8) - ord("0")
    if gates is not None:
        if isinstance(gates, bool) or not isinstance(gates, int) or gates < 1 or gates > 2000:
            raise ValidationError("gates must be an integer in [1, 2000]")
        est_gates = gates
    else:
        est_gates = max(1, (1 << k) // max(k, 1))
    return {
        "name": "CUSTOM_TT",
        "label": f"Custom {k}-var Truth Table ({n} bits)",
        "k": k,
        "tt": tt.astype(np.uint8),
        "gates": est_gates,
        "split": None,
        "notes": "Uploaded truth table; gate count uses Shannon scale if unspecified.",
    }
