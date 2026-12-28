"""Core GF(2) algebra, tail-hash RREF, parity Union-Find, ANF, WHT, and Fast Zeta/SOS."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Iterable

import numpy as np


def H2(p: float) -> float:
    """Binary Shannon entropy H_2(p) in bits."""
    if not np.isfinite(p) or p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def fwht_float(vec: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform (floating point, 1D power-of-two length)."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("FWHT input must be 1D")
    n = int(len(arr))
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FWHT input length must be a positive power of 2")
    w = arr.copy()
    h = 1
    while h < n:
        w2 = w.reshape(-1, 2, h)
        a = w2[:, 0, :].copy()
        b = w2[:, 1, :].copy()
        w2[:, 0, :] = a + b
        w2[:, 1, :] = a - b
        h <<= 1
    return w


def fwht_int(tt: np.ndarray) -> np.ndarray:
    """Exact integer FWHT of (-1)^tt for Boolean truth table tt in {0, 1}^{2^k}."""
    arr = np.asarray(tt)
    if arr.ndim != 1:
        raise ValueError("FWHT input must be 1D")
    n = int(len(arr))
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FWHT input length must be a positive power of 2")
    bits = arr.astype(np.int64) & 1
    w = 1 - 2 * bits
    h = 1
    while h < n:
        w2 = w.reshape(-1, 2, h)
        a = w2[:, 0, :].copy()
        b = w2[:, 1, :].copy()
        w2[:, 0, :] = a + b
        w2[:, 1, :] = a - b
        h <<= 1
    return w


def mobius_anf(tt: np.ndarray) -> np.ndarray:
    """Exact GF(2) Fast Mobius Transform computing the ANF coefficient vector."""
    arr = np.asarray(tt)
    if arr.ndim != 1:
        raise ValueError("ANF input must be 1D")
    n = int(len(arr))
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("ANF input length must be a positive power of 2")
    a = (arr.astype(np.uint8) & 1).copy()
    h = 1
    while h < n:
        a2 = a.reshape(-1, 2, h)
        a2[:, 1, :] ^= a2[:, 0, :]
        h <<= 1
    return a


def zeta_sos_transform(values: np.ndarray) -> np.ndarray:
    """Williams-style Fast Zeta / Sum-Over-Subsets (SOS) transform in O(k * 2^k)."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("Zeta/SOS input must be 1D")
    n = int(len(arr))
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Zeta/SOS input length must be a positive power of 2")
    out = arr.astype(np.int64).copy()
    h = 1
    while h < n:
        v2 = out.reshape(-1, 2, h)
        v2[:, 1, :] += v2[:, 0, :]
        h <<= 1
    return out


def naive_subset_sum(values: np.ndarray) -> np.ndarray:
    """Reference O(3^k) subset-sum transform (for small-k correctness & speedup bench)."""
    n = int(len(values))
    arr = np.asarray(values, dtype=np.int64)
    out = np.zeros(n, dtype=np.int64)
    for mask in range(n):
        sub = mask
        total = 0
        while True:
            total += int(arr[sub])
            if sub == 0:
                break
            sub = (sub - 1) & mask
        out[mask] = total
    return out


def benchmark_zeta_sos(k: int, seed: int = 1337) -> dict:
    """Benchmark Williams Fast Zeta/SOS vs naive subset enumeration with exactness assert."""
    rng = np.random.default_rng(seed)
    n = 1 << k
    arr = rng.integers(0, 7, size=n, dtype=np.int64)

    t0 = time.perf_counter()
    fast_out = zeta_sos_transform(arr)
    t_fast_ms = (time.perf_counter() - t0) * 1000.0

    naive_exact = None
    t_naive_ms = None
    ops_fast = k * (n // 2)
    ops_naive = 3 ** k

    if k <= 11:
        t1 = time.perf_counter()
        naive_out = naive_subset_sum(arr)
        t_naive_ms = (time.perf_counter() - t1) * 1000.0
        naive_exact = bool(np.array_equal(fast_out, naive_out))
        if not naive_exact:
            raise RuntimeError("Zeta/SOS correctness mismatch against naive reference")
    else:
        # Spot-check 24 random masks against direct subset summation
        sample_masks = rng.integers(0, n, size=24)
        ok = True
        for mask in sample_masks:
            m = int(mask)
            sub = m
            total = 0
            while True:
                total += int(arr[sub])
                if sub == 0:
                    break
                sub = (sub - 1) & m
            if total != int(fast_out[m]):
                ok = False
                break
        naive_exact = ok
        if not ok:
            raise RuntimeError("Zeta/SOS spot-check mismatch")
        # Extrapolate naive time from a small calibrated probe (marked explicitly as estimate)
        probe_n = 1 << 9
        probe_arr = arr[:probe_n]
        tp = time.perf_counter()
        _ = naive_subset_sum(probe_arr)
        probe_ms = (time.perf_counter() - tp) * 1000.0
        t_naive_ms = probe_ms * (3 ** (k - 9))

    speedup_wall = (t_naive_ms / max(t_fast_ms, 1e-4)) if t_naive_ms is not None else None
    speedup_ops = ops_naive / max(ops_fast, 1)
    return {
        "k": k,
        "states": n,
        "fast_ms": round(t_fast_ms, 4),
        "naive_ms": round(t_naive_ms, 4) if t_naive_ms is not None else None,
        "naive_is_extrapolated": k > 11,
        "speedup_wall_x": round(speedup_wall, 2) if speedup_wall is not None else None,
        "speedup_ops_x": round(speedup_ops, 2),
        "ops_fast": ops_fast,
        "ops_naive": ops_naive,
        "exact_verified": bool(naive_exact),
        "checksum": int(np.sum(fast_out) % (10 ** 9 + 7)),
    }


def gf2_rank_and_basis(rows: Iterable[int]) -> tuple[int, list[int]]:
    """Compute exact GF(2) rank and indices of linearly independent rows."""
    pivots: dict[int, int] = {}
    basis_indices: list[int] = []
    for idx, r in enumerate(rows):
        cur = int(r)
        while cur:
            msb = cur.bit_length() - 1
            if msb in pivots:
                cur ^= pivots[msb]
            else:
                pivots[msb] = cur
                basis_indices.append(idx)
                break
    return len(pivots), basis_indices


def gf2_nullspace_basis(rows_eval_on_supp: Iterable[int]) -> list[int]:
    """Exact GF(2) left-nullspace basis: returns bitmasks of row combinations summing to 0."""
    pivots: dict[int, tuple[int, int]] = {}
    null_vecs: list[int] = []
    for m_idx, r in enumerate(rows_eval_on_supp):
        cur = int(r)
        comb = 1 << m_idx
        while cur:
            msb = cur.bit_length() - 1
            if msb in pivots:
                pm, pc = pivots[msb]
                cur ^= pm
                comb ^= pc
            else:
                pivots[msb] = (cur, comb)
                break
        if cur == 0:
            null_vecs.append(comb)
    return null_vecs


def gf2_solve_system(masks: list[int], rhs: list[int], n: int) -> tuple[bool, int, list[int], list[tuple[int, int]]]:
    """Solve A x = b over GF(2). Returns (consistent, rank, free_cols, rref_rows_with_pivot)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    limit = 1 << n
    aug = []
    for m, r in zip(masks, rhs, strict=True):
        im = int(m)
        if im < 0 or im >= limit:
            raise ValueError(f"Row mask out of range [0, 2^{n}-1]")
        aug.append((im << 1) | (int(r) & 1))
    piv_cols: list[int] = []
    row_idx = 0
    for col in range(n - 1, -1, -1):
        bit = 1 << (col + 1)
        piv = -1
        for i in range(row_idx, len(aug)):
            if aug[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        aug[row_idx], aug[piv] = aug[piv], aug[row_idx]
        pr = aug[row_idx]
        for i in range(len(aug)):
            if i != row_idx and (aug[i] & bit):
                aug[i] ^= pr
        piv_cols.append(col)
        row_idx += 1
    for i in range(row_idx, len(aug)):
        if aug[i] & 1:
            return False, len(piv_cols), [], []
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    rref_rows = [(aug[i] >> 1, aug[i] & 1) for i in range(row_idx)]
    return True, len(piv_cols), free_cols, rref_rows


class GF2RREF:
    """Exact incremental GF(2) RREF with non-pivot tail hashing for complete 2-var alias extraction."""

    def __init__(self, n: int):
        self.n = n
        self.pivots: dict[int, tuple[int, int]] = {}
        self.tail_buckets: dict[int, set[int]] = defaultdict(set)

    def clone(self) -> "GF2RREF":
        copy = GF2RREF(self.n)
        copy.pivots = self.pivots.copy()
        copy.tail_buckets = defaultdict(set, {k: v.copy() for k, v in self.tail_buckets.items()})
        return copy

    @property
    def rank(self) -> int:
        return len(self.pivots)

    def _register_row(self, p: int, mask: int, rhs: int, pinned: list, aliases: list) -> None:
        self.pivots[p] = (mask, rhs)
        tail = mask ^ (1 << p)
        if tail == 0:
            pinned.append((p, rhs))
        else:
            if tail.bit_count() == 1:
                aliases.append((p, tail.bit_length() - 1, rhs))
            bucket = self.tail_buckets[tail]
            if bucket:
                p2 = next(iter(bucket))
                _, rhs2 = self.pivots[p2]
                aliases.append((p, p2, rhs ^ rhs2))
            bucket.add(p)

    def add_equation(self, mask: int, rhs: int) -> tuple[bool, list[tuple[int, int]], list[tuple[int, int, int]]]:
        """Insert mask^T x = rhs. Returns (consistent, newly_pinned, newly_aliases)."""
        mask = int(mask)
        if mask < 0 or mask >= (1 << self.n):
            raise ValueError(f"Equation mask out of range [0, 2^{self.n}-1]")
        rhs = int(rhs) & 1
        while mask:
            msb = mask.bit_length() - 1
            if msb in self.pivots:
                pm, pr = self.pivots[msb]
                mask ^= pm
                rhs ^= pr
            else:
                break
        if mask == 0:
            return (rhs == 0), [], []

        # Reduce remaining lower pivot bits (safe because stored pivots are strictly in RREF:
        # no stored pivot row contains any lower pivot bit).
        p = mask.bit_length() - 1
        rem = mask ^ (1 << p)
        while rem:
            low_bit = rem & -rem
            col = low_bit.bit_length() - 1
            rem ^= low_bit
            if col in self.pivots:
                pm, pr = self.pivots[col]
                mask ^= pm
                rhs ^= pr

        p_bit = 1 << p
        pinned: list[tuple[int, int]] = []
        aliases: list[tuple[int, int, int]] = []
        affected = [q for q, (qm, _) in self.pivots.items() if q > p and (qm & p_bit)]
        for q in affected:
            qm, qr = self.pivots[q]
            old_tail = qm ^ (1 << q)
            if old_tail:
                self.tail_buckets[old_tail].discard(q)
                if not self.tail_buckets[old_tail]:
                    del self.tail_buckets[old_tail]
            self._register_row(q, qm ^ mask, qr ^ rhs, pinned, aliases)

        self._register_row(p, mask, rhs, pinned, aliases)
        return True, pinned, aliases

    def decode_full(self) -> np.ndarray:
        if self.rank != self.n:
            raise RuntimeError("Cannot decode underdetermined RREF system")
        x = np.zeros(self.n, dtype=np.uint8)
        for p in range(self.n):
            m_p, r_p = self.pivots[p]
            if m_p != (1 << p):
                raise RuntimeError(f"RREF invariant violated at column {p}")
            x[p] = r_p
        return x


class ParityUF:
    """Parity Union-Find forest tracking x_v = x_root(v) ^ parity[v] with exact member lists."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.parity = [0] * n
        self.fixed: list[int | None] = [None] * n
        self.members: list[list[int]] = [[i] for i in range(n)]

    def clone(self) -> "ParityUF":
        c = ParityUF.__new__(ParityUF)
        c.parent = self.parent.copy()
        c.parity = self.parity.copy()
        c.fixed = self.fixed.copy()
        c.members = [m.copy() for m in self.members]
        return c

    def find(self, i: int) -> tuple[int, int]:
        # Iterative path compression (prevents recursion-depth issues)
        path = []
        cur = i
        acc = 0
        while self.parent[cur] != cur:
            path.append(cur)
            acc ^= self.parity[cur]
            cur = self.parent[cur]
        root = cur
        rem = acc
        for node in path:
            p_old = self.parity[node]
            self.parent[node] = root
            self.parity[node] = rem
            rem ^= p_old
        return root, acc

    def pin(self, i: int, val: int) -> tuple[bool, list[int]]:
        r, p = self.find(i)
        rval = (val ^ p) & 1
        if self.fixed[r] is not None:
            return (self.fixed[r] == rval), []
        self.fixed[r] = rval
        return True, self.members[r]

    def merge(self, i: int, j: int, diff: int) -> tuple[bool, list[int]]:
        ri, pi = self.find(i)
        rj, pj = self.find(j)
        d = (diff ^ pi ^ pj) & 1
        if ri == rj:
            return (d == 0), []
        fi, fj = self.fixed[ri], self.fixed[rj]
        if fi is not None and fj is not None:
            return ((fi ^ fj) == d), []
        if len(self.members[ri]) < len(self.members[rj]):
            ri, rj = rj, ri
            fi, fj = fj, fi
        touched = list(self.members[rj])
        if fi is None and fj is not None:
            self.fixed[ri] = fj ^ d
            touched.extend(self.members[ri])
        self.parent[rj] = ri
        self.parity[rj] = d
        self.fixed[rj] = None
        self.members[ri].extend(self.members[rj])
        self.members[rj] = []
        return True, touched
