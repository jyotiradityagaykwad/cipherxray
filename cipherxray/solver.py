"""SolverCore: Closed-loop u<=4 affine-hull peeler, blind DPLL, birthday O(n^3), and Hybrid DPLL+GF(2)."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np

from .hypergraph import audit_expander, generate_regular_hypergraph
from .linalg import GF2RREF, ParityUF, gf2_solve_system


class ClosedLoopSolver:
    """Exact closed-loop solver with u=0..max_u_peel affine-hull peeling and tail-hash RREF."""

    def __init__(
        self,
        edges: np.ndarray,
        y: np.ndarray,
        tt: np.ndarray,
        k: int,
        n: int,
        max_u_peel: int = 3,
        use_tail_hash: bool = True,
        greedy: bool = True,
    ):
        self.edges = edges
        self.y = y
        self.tt = tt
        self.k = k
        self.n = n
        self.m = len(edges)
        self.max_u_peel = max(1, min(4, int(max_u_peel)))
        self.use_tail_hash = bool(use_tail_hash)
        self.greedy = bool(greedy)
        self.var_to_clauses: list[list[int]] = [[] for _ in range(n)]
        for a in range(self.m):
            for v in edges[a]:
                self.var_to_clauses[int(v)].append(a)
        self.rref = GF2RREF(n) if self.use_tail_hash else _PlainGF2RREF(n)
        self.uf = ParityUF(n)
        self.active = [True] * self.m
        self.clause_u = [k] * self.m
        self.unsat = False
        self.alias_merges = 0
        self.peeled_units = 0
        self._bit_tables: dict[int, np.ndarray] = {}

    def clone(self) -> "ClosedLoopSolver":
        c = ClosedLoopSolver.__new__(ClosedLoopSolver)
        c.edges = self.edges
        c.y = self.y
        c.tt = self.tt
        c.k = self.k
        c.n = self.n
        c.m = self.m
        c.max_u_peel = self.max_u_peel
        c.use_tail_hash = self.use_tail_hash
        c.greedy = self.greedy
        c.var_to_clauses = self.var_to_clauses
        c.rref = self.rref.clone()
        c.uf = self.uf.clone()
        c.active = self.active.copy()
        c.clause_u = self.clause_u.copy()
        c.unsat = self.unsat
        c.alias_merges = self.alias_merges
        c.peeled_units = self.peeled_units
        c._bit_tables = self._bit_tables
        return c

    def _analyze_clause(self, a: int) -> tuple[str, list[tuple[int, int]]]:
        row = self.edges[a]
        ya = int(self.y[a])
        base_mask = 0
        root_slot_masks: dict[int, int] = {}
        for s in range(self.k):
            v = int(row[s])
            r, p = self.uf.find(v)
            fv = self.uf.fixed[r]
            if fv is not None:
                if (fv ^ p) & 1:
                    base_mask |= 1 << s
            else:
                if p:
                    base_mask |= 1 << s
                root_slot_masks[r] = root_slot_masks.get(r, 0) | (1 << s)

        roots = list(root_slot_masks.keys())
        u = len(roots)
        self.clause_u[a] = u
        tt = self.tt

        if u == 0:
            return ("UNSAT", []) if int(tt[base_mask]) != ya else ("RETIRED", [])

        slot_masks = [root_slot_masks[r] for r in roots]

        # Exact subset affine-hull peeling for u <= max_u_peel (supports u=1,2,3,4!)
        if u <= self.max_u_peel:
            valid: list[int] = []
            for z in range(1 << u):
                idx = base_mask
                for t in range(u):
                    if (z >> t) & 1:
                        idx ^= slot_masks[t]
                if int(tt[idx]) == ya:
                    valid.append(z)
            if not valid:
                return "UNSAT", []

            eqs: list[tuple[int, int]] = []
            local_pivs: dict[int, int] = {}
            v0 = valid[0]
            for M in range(1, 1 << u):
                b0 = (v0 & M).bit_count() & 1
                if all(((z & M).bit_count() & 1) == b0 for z in valid[1:]):
                    red = M
                    while red:
                        msb = red.bit_length() - 1
                        if msb in local_pivs:
                            red ^= local_pivs[msb]
                        else:
                            local_pivs[msb] = red
                            gmask = 0
                            for t in range(u):
                                if (M >> t) & 1:
                                    gmask |= 1 << roots[t]
                            eqs.append((gmask, b0))
                            break
            if len(valid) == (1 << (u - len(local_pivs))):
                return "RETIRED", eqs
            return "KEEP", eqs

        # u > max_u_peel: fast-reject nonlinearity, then exhaustive 2^u affinity verification
        c0 = int(tt[base_mask])
        lin_coeffs = [int(tt[base_mask ^ slot_masks[t]]) ^ c0 for t in range(u)]
        for t1 in range(u):
            m1 = base_mask ^ slot_masks[t1]
            c1 = c0 ^ lin_coeffs[t1]
            for t2 in range(t1 + 1, u):
                if int(tt[m1 ^ slot_masks[t2]]) != (c1 ^ lin_coeffs[t2]):
                    return "KEEP", []

        bits = self._bit_tables.get(u)
        if bits is None:
            bits = np.array([[(z >> t) & 1 for t in range(u)] for z in range(1 << u)], dtype=np.uint8)
            self._bit_tables[u] = bits
        sm_arr = np.array(slot_masks, dtype=np.uint32)
        idxs = np.full(1 << u, base_mask, dtype=np.uint32)
        pred_lin = np.full(1 << u, c0, dtype=np.uint8)
        for t in range(u):
            col = bits[:, t]
            idxs ^= col * sm_arr[t]
            if lin_coeffs[t]:
                pred_lin ^= col
        if np.any(tt[idxs] != pred_lin):
            return "KEEP", []

        gmask = 0
        for t in range(u):
            if lin_coeffs[t]:
                gmask |= 1 << roots[t]
        rhs = ya ^ c0
        if gmask == 0:
            return ("RETIRED", []) if rhs == 0 else ("UNSAT", [])
        return "RETIRED", [(gmask, rhs)]

    def propagate(
        self,
        initial_eqs: list[tuple[int, int]] | None = None,
        scan_all: bool = False,
        deadline: float | None = None,
    ) -> bool:
        eq_q = deque(initial_eqs or [])
        clause_q = deque(range(self.m)) if scan_all else deque()
        in_cq = set(clause_q)

        while eq_q or clause_q:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("Solver deadline exceeded")
            while eq_q:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("Solver deadline exceeded")
                mask, rhs = eq_q.popleft()
                ok, pinned, aliases = self.rref.add_equation(mask, rhs)
                if not ok:
                    self.unsat = True
                    return False
                for v, val in pinned:
                    ok2, touched = self.uf.pin(v, val)
                    if not ok2:
                        self.unsat = True
                        return False
                    if touched:
                        self.peeled_units += 1
                    for tv in touched:
                        for a in self.var_to_clauses[tv]:
                            if self.active[a] and a not in in_cq:
                                clause_q.append(a)
                                in_cq.add(a)
                for u_v, w_v, diff in aliases:
                    ok2, touched = self.uf.merge(u_v, w_v, diff)
                    if not ok2:
                        self.unsat = True
                        return False
                    if touched:
                        self.alias_merges += 1
                    for tv in touched:
                        for a in self.var_to_clauses[tv]:
                            if self.active[a] and a not in in_cq:
                                clause_q.append(a)
                                in_cq.add(a)

            if clause_q:
                a = clause_q.popleft()
                in_cq.discard(a)
                if not self.active[a]:
                    continue
                status, new_eqs = self._analyze_clause(a)
                if status == "UNSAT":
                    self.unsat = True
                    return False
                if status == "RETIRED":
                    self.active[a] = False
                for eq in new_eqs:
                    eq_q.append(eq)
        return True

    def choose_var(self) -> int | None:
        if self.greedy:
            scores: dict[int, float] = defaultdict(float)
            for a in range(self.m):
                if not self.active[a]:
                    continue
                w = 2.0 ** (-(self.clause_u[a] - 1))
                seen_r = set()
                for v in self.edges[a]:
                    r, _ = self.uf.find(int(v))
                    if self.uf.fixed[r] is None and r not in seen_r:
                        seen_r.add(r)
                        scores[r] += w
            if scores:
                return max(scores.items(), key=lambda kv: kv[1])[0]
        for v in range(self.n):
            r, _ = self.uf.find(v)
            if self.uf.fixed[r] is None:
                return r
        return None

    def verify_solution(self, x_hat: np.ndarray) -> bool:
        idxs = np.zeros(self.m, dtype=np.uint32)
        for s in range(self.k):
            idxs |= x_hat[self.edges[:, s]].astype(np.uint32) << s
        return bool(np.all(self.tt[idxs] == self.y))

    def run_oracle_and_wrong_branches(
        self,
        x_star: np.ndarray,
        rng: np.random.Generator,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        ok = self.propagate(scan_all=True, deadline=deadline)
        if not ok:
            raise RuntimeError("Soundness failure: UNSAT on valid planted instance")

        guesses = 0
        snapshots = []
        while self.rref.rank < self.n:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("Solver deadline exceeded")
            v = self.choose_var()
            if v is None:
                raise RuntimeError("No unpinned variable left while rank < n")
            if guesses in (0, max(1, self.n // 6), max(2, self.n // 3)):
                snapshots.append((guesses, v, self.clone()))
            guesses += 1
            ok = self.propagate(initial_eqs=[(1 << v, int(x_star[v]))], deadline=deadline)
            if not ok:
                raise RuntimeError(f"Soundness failure: UNSAT on true branch at guess {guesses}")

        x_hat = self.rref.decode_full()
        if not np.array_equal(x_hat, x_star) or not self.verify_solution(x_hat):
            raise RuntimeError("Soundness failure: decoded solution does not match planted secret")

        wrong_results = []
        collisions = 0
        for g_depth, v, snap in snapshots:
            ok_w = snap.propagate(initial_eqs=[(1 << v, 1 ^ int(x_star[v]))], deadline=deadline)
            extra = 0
            outcome = "UNSAT_IMMEDIATE" if not ok_w else "EXHAUSTED_NO_VAR"
            while ok_w and snap.rref.rank < self.n:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("Solver deadline exceeded")
                v2 = snap.choose_var()
                if v2 is None:
                    outcome = "EXHAUSTED_NO_VAR"
                    break
                extra += 1
                ok_w = snap.propagate(initial_eqs=[(1 << v2, int(rng.integers(0, 2)))], deadline=deadline)
                if not ok_w:
                    outcome = f"UNSAT_AFTER_{extra}_EXTRA"
                    break
            if ok_w and snap.rref.rank == self.n:
                x_bad = snap.rref.decode_full()
                if snap.verify_solution(x_bad):
                    collisions += 1
                    outcome = "SECOND_NEEDLE_COLLISION"
                else:
                    outcome = f"REJECTED_AT_VERIFY_AFTER_{extra}"
            wrong_results.append({"depth": g_depth, "outcome": outcome})

        return {
            "guesses": guesses,
            "g_over_n": round(guesses / self.n, 6),
            "alias_merges": self.alias_merges,
            "peeled_units": self.peeled_units,
            "wrong_branch_collisions": collisions,
            "wrong_branches": wrong_results,
            "exact_verified": True,
        }


class _PlainGF2RREF(GF2RREF):
    """Variant with tail-hash alias extraction disabled for controlled ablations."""

    def clone(self) -> "_PlainGF2RREF":
        c = _PlainGF2RREF(self.n)
        c.pivots = self.pivots.copy()
        return c

    def _register_row(self, p: int, mask: int, rhs: int, pinned: list, aliases: list) -> None:
        self.pivots[p] = (mask, rhs)
        if (mask ^ (1 << p)) == 0:
            pinned.append((p, rhs))

    def add_equation(self, mask: int, rhs: int) -> tuple[bool, list[tuple[int, int]], list[tuple[int, int, int]]]:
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
            self._register_row(q, qm ^ mask, qr ^ rhs, pinned, aliases)

        self._register_row(p, mask, rhs, pinned, aliases)
        return True, pinned, aliases


def run_closed_loop_experiment(
    tt: np.ndarray,
    k: int,
    n: int,
    c: float,
    seeds: list[int],
    split: tuple[int, int] | None = None,
    max_u_peel: int = 3,
    use_tail_hash: bool = True,
    greedy: bool = True,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run multi-seed closed-loop + wrong-branch + fixed expander verification."""
    if not seeds:
        raise ValueError("seeds must not be empty")
    t0 = time.perf_counter()
    rates: list[float] = []
    aliases_list: list[int] = []
    peeled_list: list[int] = []
    total_collisions = 0
    sample_wrong = []
    exp_report = None
    exact_reg_all = True

    for seed in seeds:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Solver deadline exceeded")
        rng = np.random.default_rng(int(seed) + 1000 * int(n))
        edges, exact_reg = generate_regular_hypergraph(n, c, k, rng, split=split)
        exact_reg_all = exact_reg_all and exact_reg
        if exp_report is None:
            exp_report = audit_expander(edges, n, rng)

        x_star = np.zeros(n, dtype=np.uint8)
        x_star[: n // 2] = 1
        rng.shuffle(x_star)
        m = len(edges)
        idxs = np.zeros(m, dtype=np.uint32)
        for s_i in range(k):
            idxs |= x_star[edges[:, s_i]].astype(np.uint32) << s_i
        y = tt[idxs].copy()

        solver = ClosedLoopSolver(
            edges,
            y,
            tt,
            k,
            n,
            max_u_peel=max_u_peel,
            use_tail_hash=use_tail_hash,
            greedy=greedy,
        )
        res = solver.run_oracle_and_wrong_branches(x_star, rng, deadline=deadline)
        rates.append(res["g_over_n"])
        aliases_list.append(res["alias_merges"])
        peeled_list.append(res["peeled_units"])
        total_collisions += res["wrong_branch_collisions"]
        if not sample_wrong:
            sample_wrong = res["wrong_branches"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_g = float(np.mean(rates))
    return {
        "n": n,
        "c": c,
        "max_u_peel": max_u_peel,
        "use_tail_hash": use_tail_hash,
        "greedy": greedy,
        "seeds": seeds,
        "exact_regular": exact_reg_all,
        "g_over_n_mean": round(mean_g, 5),
        "g_over_n_std": round(float(np.std(rates)), 5),
        "g_over_n_runs": [round(r, 4) for r in rates],
        "avg_alias_merges": round(float(np.mean(aliases_list)), 1),
        "avg_peeled_units": round(float(np.mean(peeled_list)), 1),
        "wrong_branch_collisions": total_collisions,
        "sample_wrong_branches": sample_wrong,
        "ops_at_n128_est": f"2^{mean_g * 128:.1f}",
        "expander": exp_report,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def run_blind_dpll(
    tt: np.ndarray,
    k: int,
    n: int,
    c: float,
    seed: int = 77,
    split: tuple[int, int] | None = None,
    max_u_peel: int = 3,
    max_nodes: int = 30000,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Zero-oracle full blind DPLL tree benchmark with hard node budget."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed) + 1000 * int(n))
    edges, _ = generate_regular_hypergraph(n, c, k, rng, split=split)
    x_star = np.zeros(n, dtype=np.uint8)
    x_star[: n // 2] = 1
    rng.shuffle(x_star)
    idxs = np.zeros(len(edges), dtype=np.uint32)
    for s_i in range(k):
        idxs |= x_star[edges[:, s_i]].astype(np.uint32) << s_i
    y = tt[idxs].copy()

    s0 = ClosedLoopSolver(edges, y, tt, k, n, max_u_peel=max_u_peel, use_tail_hash=True, greedy=True)
    if not s0.propagate(scan_all=True, deadline=deadline):
        raise RuntimeError("Soundness failure on blind DPLL root")

    nodes = 0
    leaves_ok = 0
    capped = False
    found_exact = False

    def dfs(state: ClosedLoopSolver) -> None:
        nonlocal nodes, leaves_ok, capped, found_exact
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Solver deadline exceeded")
        nodes += 1
        if nodes > max_nodes:
            capped = True
            return
        if state.rref.rank == n:
            xh = state.rref.decode_full()
            if state.verify_solution(xh):
                leaves_ok += 1
                if np.array_equal(xh, x_star):
                    found_exact = True
            return
        v = state.choose_var()
        if v is None:
            return
        for val in (0, 1):
            nxt = state.clone()
            if nxt.propagate(initial_eqs=[(1 << v, val)], deadline=deadline):
                dfs(nxt)
                if capped:
                    return

    dfs(s0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    effective_nodes = min(nodes, max_nodes)
    return {
        "n": n,
        "c": c,
        "max_u_peel": max_u_peel,
        "nodes": effective_nodes,
        "brute_force_space": f"2^{n}",
        "log2_nodes_over_n": round(math.log2(max(effective_nodes, 1)) / n, 5),
        "speedup_vs_brute_x": round((2.0 ** n) / max(effective_nodes, 1), 1) if n <= 50 else None,
        "solutions_found": leaves_ok,
        "found_exact_secret": found_exact,
        "hit_node_cap": capped,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def run_p5_birthday_attack(n: int = 32, coeff: float = 2.0, seed: int = 314) -> dict[str, Any]:
    """Live O(n^3) birthday-collision attack on Goldreich P5 at m = coeff * n^1.5."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = int(round(coeff * (n ** 1.5)))
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    x_star = sum(int(bits[i]) << i for i in range(n))

    by_pair: dict[tuple[int, int], list[tuple[tuple[int, ...], int]]] = defaultdict(list)
    eqs = []
    for _ in range(m):
        tup = tuple(int(v) for v in rng.choice(n, size=5, replace=False))
        y = int(bits[tup[0]] ^ bits[tup[1]] ^ bits[tup[2]] ^ (bits[tup[3]] & bits[tup[4]]))
        eqs.append((tup, y))
        pair = (tup[3], tup[4]) if tup[3] < tup[4] else (tup[4], tup[3])
        by_pair[pair].append((tup, y))

    masks: list[int] = []
    rhs: list[int] = []
    for _, lst in by_pair.items():
        if len(lst) >= 2:
            t0_eq, y0 = lst[0]
            m0 = (1 << t0_eq[0]) ^ (1 << t0_eq[1]) ^ (1 << t0_eq[2])
            for t1_eq, y1 in lst[1:]:
                m1 = (1 << t1_eq[0]) ^ (1 << t1_eq[1]) ^ (1 << t1_eq[2])
                masks.append(m0 ^ m1)
                rhs.append(y0 ^ y1)

    ok, rank, free_cols, rref_rows = gf2_solve_system(masks, rhs, n)
    recovered = False
    cand_count = 0
    if ok and len(free_cols) <= 6:
        piv_cols = [c for c in range(n) if c not in set(free_cols)]
        # Decode each candidate in affine kernel (typically {x, ~x} because 1^n is in kernel!)
        for fmask in range(1 << len(free_cols)):
            cand = 0
            for j, fc in enumerate(free_cols):
                if (fmask >> j) & 1:
                    cand |= 1 << fc
            for r_mask, r_val in rref_rows:
                # Find pivot bit of r_mask not in free_cols
                p_bit = -1
                for pc in piv_cols:
                    if (r_mask >> pc) & 1:
                        p_bit = pc
                        break
                if p_bit < 0:
                    continue
                val = r_val ^ (((r_mask ^ (1 << p_bit)) & cand).bit_count() & 1)
                if val:
                    cand |= 1 << p_bit
            cand_count += 1
            if all(
                (((cand >> t[0]) ^ (cand >> t[1]) ^ (cand >> t[2]) ^ (((cand >> t[3]) & (cand >> t[4])))) & 1) == yy
                for t, yy in eqs
            ):
                if cand == x_star:
                    recovered = True
                    break

    all_ones = (1 << n) - 1
    even_parity_kernel = all((mm & all_ones).bit_count() % 2 == 0 for mm in masks)
    return {
        "n": n,
        "m": m,
        "coeff": coeff,
        "collisions": len(masks),
        "rank": rank,
        "free_dims": n - rank,
        "even_parity_1n_kernel": even_parity_kernel,
        "candidates_checked": cand_count,
        "exact_secret_recovered": recovered,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
