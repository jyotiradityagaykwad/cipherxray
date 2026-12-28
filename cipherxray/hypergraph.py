"""Exact (ck)-regular/biregular hypergraph generator + fixed expander & Aut(G) audit."""

from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np


def generate_regular_hypergraph(
    n: int,
    c: float,
    k: int,
    rng: np.random.Generator,
    split: tuple[int, int] | None = None,
) -> tuple[np.ndarray, bool]:
    """Generate a simple k-uniform (biregular if split given) hypergraph.

    Returns (edges, exact_regular). If m*k is not divisible by n, fills remainder evenly
    so non-integer stretches like c=1.1 still work cleanly without crashing.
    """
    m = int(round(c * n))
    if m < 1:
        raise ValueError("Clause count m must be >= 1")
    if k < 1 or k >= n:
        raise ValueError(f"Hyperedge arity k={k} must satisfy 1 <= k < n={n}")
    max_simple_edges = math.comb(n, k)
    if m > max_simple_edges:
        raise ValueError(f"Clause count m={m} exceeds maximum simple k-edges C({n},{k})={max_simple_edges}")

    exact_regular = True
    if split is None:
        base_deg = (m * k) // n
        rem = (m * k) - base_deg * n
        stubs = np.repeat(np.arange(n, dtype=np.int32), base_deg)
        if rem > 0:
            exact_regular = False
            stubs = np.concatenate([stubs, rng.choice(n, size=rem, replace=False).astype(np.int32)])
        rng.shuffle(stubs)
        edges = stubs.reshape(m, k).copy()
        col_groups = [(0, k)]
    else:
        r, s = split
        if r <= 0 or s <= 0 or r + s != k:
            raise ValueError("split (r, s) must have positive integers summing to k")
        d1, rem1 = divmod(m * r, n)
        d2, rem2 = divmod(m * s, n)
        s1 = np.repeat(np.arange(n, dtype=np.int32), d1)
        s2 = np.repeat(np.arange(n, dtype=np.int32), d2)
        if rem1 > 0:
            exact_regular = False
            s1 = np.concatenate([s1, rng.choice(n, size=rem1, replace=False).astype(np.int32)])
        if rem2 > 0:
            exact_regular = False
            s2 = np.concatenate([s2, rng.choice(n, size=rem2, replace=False).astype(np.int32)])
        rng.shuffle(s1)
        rng.shuffle(s2)
        edges = np.hstack([s1.reshape(m, r), s2.reshape(m, s)])
        col_groups = [(0, r), (r, r + s)]

    def has_dup(row: np.ndarray) -> bool:
        return len(set(row.tolist())) < k

    edge_sets = [frozenset(edges[i].tolist()) for i in range(m)]
    counts = Counter(edge_sets)
    bad = [i for i in range(m) if has_dup(edges[i]) or counts[edge_sets[i]] > 1]
    iters = 0
    max_iters = min(200000, max(2000, 100 * m))
    while m > 1 and bad and iters < max_iters:
        iters += 1
        i = bad.pop()
        if not has_dup(edges[i]) and counts[edge_sets[i]] == 1:
            continue
        row = edges[i]
        seen = set()
        col = int(rng.integers(0, k))
        for idx_c, v in enumerate(row):
            iv = int(v)
            if iv in seen:
                col = idx_c
                break
            seen.add(iv)
        lo, hi = next((a, b) for (a, b) in col_groups if a <= col < b)
        j = int(rng.integers(0, m - 1))
        if j >= i:
            j += 1
        col2 = int(rng.integers(lo, hi))
        if edges[i, col] == edges[j, col2]:
            bad.append(i)
            continue
        old_si, old_sj = edge_sets[i], edge_sets[j]
        edges[i, col], edges[j, col2] = edges[j, col2], edges[i, col]
        new_si = frozenset(edges[i].tolist())
        new_sj = frozenset(edges[j].tolist())
        if len(new_sj) == k and len(new_si) >= len(old_si):
            counts[old_si] -= 1
            counts[old_sj] -= 1
            counts[new_si] += 1
            counts[new_sj] += 1
            edge_sets[i], edge_sets[j] = new_si, new_sj
            if len(new_si) < k or counts[new_si] > 1:
                bad.append(i)
            if counts[new_sj] > 1:
                bad.append(j)
        else:
            edges[i, col], edges[j, col2] = edges[j, col2], edges[i, col]
            bad.append(i)

    # Guarantee simple, distinct edges even if swap loop stalled on tiny n or m == 1
    unique_sets: set[frozenset[int]] = set()
    for i in range(m):
        es = frozenset(edges[i].tolist())
        if len(es) < k or es in unique_sets:
            exact_regular = False
            for _ in range(1000):
                cand = rng.choice(n, size=k, replace=False).astype(np.int32)
                cs = frozenset(cand.tolist())
                if cs not in unique_sets:
                    edges[i] = cand
                    es = cs
                    break
            else:
                raise ValueError("Failed to sample distinct simple hyperedges")
        unique_sets.add(es)

    return edges, exact_regular


def _wl_refine(edges: np.ndarray, var_to_edges: list[list[int]], init_v_col: list[int], rounds: int = 6) -> list[int]:
    n = len(init_v_col)
    m = len(edges)
    v_col = list(init_v_col)
    for _ in range(rounds):
        new_e = [tuple(sorted(v_col[int(v)] for v in edges[a])) for a in range(m)]
        e_map = {sig: i for i, sig in enumerate(sorted(set(new_e)))}
        e_col = [e_map[sig] for sig in new_e]
        new_v = [(v_col[v], tuple(sorted(e_col[a] for a in var_to_edges[v]))) for v in range(n)]
        v_map = {sig: i for i, sig in enumerate(sorted(set(new_v)))}
        v_col = [v_map[sig] for sig in new_v]
        if len(v_map) == n:
            break
    return v_col


def _individualize_and_refine_aut(edges: np.ndarray, var_to_edges: list[list[int]], n: int) -> dict:
    """Fix 1-WL regular-graph blind spot via Individualize-and-Refine (I&R)."""
    # First check stabilizer of vertex 0: pin v0 to color 1, others 0, run WL.
    init0 = [1 if v == 0 else 0 for v in range(n)]
    col0 = _wl_refine(edges, var_to_edges, init0, rounds=5)
    stab_unique = len(set(col0))
    stab_trivial = (stab_unique == n)

    # For n <= 40, also verify no other vertex v != 0 shares v0's individualized signature
    # (proving Aut(G) = {id} rigorously rather than only Stab(v0) = {id}!).
    aut_proved = False
    if stab_trivial and n <= 40:
        edge_sig0 = sorted(tuple(sorted(col0[int(u)] for u in e)) for e in edges)
        all_discrete_and_distinct = True
        for v_seed in range(1, n):
            init_v = [1 if v == v_seed else 0 for v in range(n)]
            col_v = _wl_refine(edges, var_to_edges, init_v, rounds=5)
            if len(set(col_v)) != n:
                all_discrete_and_distinct = False
                break
            # Compare edge-structure canonically via color-id order
            edge_sigv = sorted(tuple(sorted(col_v[int(u)] for u in e)) for e in edges)
            if edge_sig0 == edge_sigv:
                all_discrete_and_distinct = False
                break
        aut_proved = all_discrete_and_distinct

    return {
        "ir_stabilizer_unique": f"{stab_unique}/{n}",
        "ir_stabilizer_trivial": stab_trivial,
        "aut_trivial_proved": aut_proved,
        "aut_check_note": (
            "Aut(G)={id} rigorously proved via full I&R"
            if aut_proved
            else (
                "Stab_Aut(v0)={id} verified via I&R (full Aut proof runs for n<=40)"
                if stab_trivial
                else "Symmetry not ruled out by 1-point I&R"
            )
        ),
    }


def audit_expander(edges: np.ndarray, n: int, rng: np.random.Generator) -> dict:
    """Fixed expander audit: degree check, overlap/4-cycles, greedy expansion, SVD gap, I&R, Graph-Schur."""
    m, k = edges.shape
    degs = np.bincount(edges.ravel(), minlength=n)
    hub_ok = bool(degs.min() == degs.max())

    var_to_edges: list[list[int]] = [[] for _ in range(n)]
    for a in range(m):
        for v in edges[a]:
            var_to_edges[int(v)].append(a)

    overlap_ge2 = 0
    four_cycles = 0
    max_ov = 0
    for a in range(m):
        ov: Counter[int] = Counter()
        for v in edges[a]:
            for b in var_to_edges[int(v)]:
                if b > a:
                    ov[b] += 1
        for cnt in ov.values():
            if cnt >= 2:
                overlap_ge2 += 1
                four_cycles += cnt * (cnt - 1) // 2
            if cnt > max_ov:
                max_ov = cnt

    # Fixed label: C(m,2) * C(k,2)*C(n-2,k-2)/C(n,k) is the exact expected 4-CYCLE count,
    # NOT the expected count of pairs with overlap >= 2!
    expected_4cyc = (
        (m * (m - 1) / 2.0) * (math.comb(k, 2) * math.comb(n - 2, k - 2) / math.comb(n, k))
        if n >= k >= 2
        else 0.0
    )

    # Greedy adversarial small-set expansion
    edge_sets = [set(int(v) for v in edges[a]) for a in range(m)]
    sizes = sorted({s for s in (2, 5, 10, max(12, n // 20)) if s < m})
    min_v_exp = {s: float("inf") for s in sizes}
    min_b_exp = {s: float("inf") for s in sizes}
    max_s = max(sizes) if sizes else 0
    for _ in range(min(25, m)):
        seed_e = int(rng.integers(0, m))
        T = {seed_e}
        vcount = Counter(edge_sets[seed_e])
        for step in range(2, max_s + 1):
            cands = set()
            for v in vcount:
                for e in var_to_edges[v]:
                    if e not in T:
                        cands.add(e)
            if not cands:
                break
            best_e = max(cands, key=lambda e: sum(1 for v in edge_sets[e] if vcount[v] > 0))
            T.add(best_e)
            for v in edge_sets[best_e]:
                vcount[v] += 1
            if step in min_v_exp:
                min_v_exp[step] = min(min_v_exp[step], len(vcount) / step)
                min_b_exp[step] = min(min_b_exp[step], sum(1 for cv in vcount.values() if cv == 1) / step)

    # Spectral gap via SVD of m x n incidence matrix
    B = np.zeros((m, n), dtype=np.float64)
    for a in range(m):
        B[a, edges[a]] = 1.0
    svals = np.linalg.svd(B, compute_uv=False)
    spec_gap = float(1.0 - (svals[1] / svals[0])) if len(svals) > 1 and svals[0] > 0 else 0.0

    # Fixed Aut(G) check via Individualize-and-Refine
    ir = _individualize_and_refine_aut(edges, var_to_edges, n)

    # Hypergraph generator code Schur-Square rank
    col_masks = [0] * n
    for a in range(m):
        bit = 1 << a
        for v in edges[a]:
            col_masks[int(v)] |= bit
    pivs: dict[int, int] = {}

    def insert_basis(val: int) -> None:
        while val:
            msb = val.bit_length() - 1
            if msb in pivs:
                val ^= pivs[msb]
            else:
                pivs[msb] = val
                return

    for i in range(n):
        insert_basis(col_masks[i])
    schur_deadline = time.monotonic() + 2.0
    schur_truncated = False
    for i in range(n):
        if len(pivs) == m:
            break
        if time.monotonic() > schur_deadline:
            schur_truncated = True
            break
        ci = col_masks[i]
        for j in range(i + 1, n):
            if (j & 63) == 0 and time.monotonic() > schur_deadline:
                schur_truncated = True
                break
            prod = ci & col_masks[j]
            if prod:
                insert_basis(prod)
                if len(pivs) == m:
                    break
        if schur_truncated:
            break

    return {
        "hub_ok": hub_ok,
        "deg_min": int(degs.min()),
        "deg_max": int(degs.max()),
        "ov_ge2": int(overlap_ge2),
        "four_cycles": int(four_cycles),
        "expected_4cyc": round(float(expected_4cyc), 1),
        "max_ov": int(max_ov),
        "min_v_exp": {str(k_): round(float(v_), 2) for k_, v_ in min_v_exp.items()},
        "min_b_exp": {str(k_): round(float(v_), 2) for k_, v_ in min_b_exp.items()},
        "boundary_half_k_pass": bool(
            min_b_exp.get(10, 0.0) > (k / 2.0) if 10 in min_b_exp else False
        ),
        "spec_gap": round(spec_gap, 4),
        "schur_graph_ratio": round(len(pivs) / max(m, 1), 4),
        "schur_truncated": schur_truncated,
        **ir,
    }
