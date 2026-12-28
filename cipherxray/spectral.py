"""Spectral, algebraic immunity, syzygy loss, Schur-Square, and S-box DDT/LAT audits."""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np

from .linalg import fwht_int, gf2_nullspace_basis, gf2_rank_and_basis, mobius_anf


def _pack_bool_rows(arr: np.ndarray) -> list[int]:
    pb = np.packbits(arr.astype(bool), axis=1)
    return [int.from_bytes(row.tobytes(), "big") for row in pb]


def exact_ai_mu_syzygy(tt: np.ndarray, k: int) -> dict[str, Any]:
    """Compute exact AI(P), mu_ann(P), mu_ann(1^P), and lifted local syzygy loss (e -> e+1)."""
    n_pts = 1 << k
    idx = np.arange(n_pts, dtype=np.uint32)
    supp1 = idx[tt == 1]
    supp0 = idx[tt == 0]
    max_d = (k + 1) // 2

    if len(supp1) == 0:
        return {"ai": 0, "mu_p": 1, "mu_not_p": 0, "syzygy_loss": 0.0, "syzygy_warning": False, "syzygy_capped": False}
    if len(supp0) == 0:
        return {"ai": 0, "mu_p": 0, "mu_not_p": 1, "syzygy_loss": 0.0, "syzygy_warning": False, "syzygy_capped": False}

    monoms: list[int] = []
    for d in range(max_d + 1):
        for comb in combinations(range(k), d):
            mask = 0
            for c in comb:
                mask |= 1 << c
            monoms.append(mask)
        m_arr = np.array(monoms, dtype=np.uint32)
        rows1 = _pack_bool_rows((supp1[None, :] & m_arr[:, None]) == m_arr[:, None])
        rows0 = _pack_bool_rows((supp0[None, :] & m_arr[:, None]) == m_arr[:, None])
        ns1 = gf2_nullspace_basis(rows1)
        ns0 = gf2_nullspace_basis(rows0)
        if ns1 or ns0:
            if len(ns1) >= len(ns0):
                ns_target = ns1
                supp_comp = supp0
            else:
                ns_target = ns0
                supp_comp = supp1
            # Compute lifted basis only on monomials actually referenced & complementary support
            # (cuts memory/CPU dramatically for k=13, AI=7 and avoids pigeonhole false warnings).
            used_indices: set[int] = set()
            for comb_mask in ns_target:
                tmp = comb_mask
                while tmp:
                    lb = tmp & -tmp
                    used_indices.add(lb.bit_length() - 1)
                    tmp ^= lb
            used_sorted = sorted(used_indices)
            used_arr = np.array([monoms[i] for i in used_sorted], dtype=np.uint32)
            used_packed = {
                mi: row
                for mi, row in zip(
                    used_sorted,
                    _pack_bool_rows((supp_comp[None, :] & used_arr[:, None]) == used_arr[:, None]),
                )
            }
            var_masks = [
                int.from_bytes(np.packbits(((supp_comp >> v) & 1).astype(bool)).tobytes(), "big")
                for v in range(k)
            ]
            ann_tts: list[int] = []
            for comb_mask in ns_target:
                g_tt = 0
                tmp = comb_mask
                while tmp:
                    lb = tmp & -tmp
                    mi = lb.bit_length() - 1
                    tmp ^= lb
                    g_tt ^= used_packed[mi]
                ann_tts.append(g_tt)

            denom = k * len(ann_tts)
            syzygy_capped = denom > len(supp_comp)
            # Early-exit rank computation once complementary support dimension is saturated
            pivs: dict[int, int] = {}
            max_rk = len(supp_comp)
            for g_tt in ann_tts:
                if len(pivs) >= max_rk:
                    break
                for vm in var_masks:
                    cur = g_tt & vm
                    while cur:
                        msb = cur.bit_length() - 1
                        if msb in pivs:
                            cur ^= pivs[msb]
                        else:
                            pivs[msb] = cur
                            break
                    if len(pivs) >= max_rk:
                        break
            lifted_rank = len(pivs)
            syz_loss = (1.0 - lifted_rank / denom) if denom > 0 else 0.0
            return {
                "ai": int(d),
                "mu_p": int(len(ns1)),
                "mu_not_p": int(len(ns0)),
                "syzygy_loss": float(round(syz_loss, 6)),
                "syzygy_warning": bool((not syzygy_capped) and syz_loss > 0.20),
                "syzygy_capped": syzygy_capped,
            }
    return {
        "ai": int(max_d + 1),
        "mu_p": 0,
        "mu_not_p": 0,
        "syzygy_loss": 0.0,
        "syzygy_warning": False,
        "syzygy_capped": False,
    }


def predicate_schur_square(tt: np.ndarray, k: int) -> dict[str, int]:
    """Schur-square dimension of V = span{1, x_0..x_{k-1}, P} in F_2^{2^k}."""
    n_pts = 1 << k
    idx = np.arange(n_pts, dtype=np.uint32)
    vecs = [int.from_bytes(np.packbits(np.ones(n_pts, dtype=bool)).tobytes(), "big")]
    for v in range(k):
        vecs.append(int.from_bytes(np.packbits(((idx >> v) & 1).astype(bool)).tobytes(), "big"))
    vecs.append(int.from_bytes(np.packbits(tt.astype(bool)).tobytes(), "big"))
    prods = [vecs[i] & vecs[j] for i in range(len(vecs)) for j in range(i, len(vecs))]
    rank, _ = gf2_rank_and_basis(prods)
    max_possible = min(n_pts, 1 + k + math.comb(k, 2) + (k + 1))
    return {"rank": int(rank), "max_possible": int(max_possible)}


def analyze_predicate(tt: np.ndarray, k: int) -> dict[str, Any]:
    """Run complete exact Boolean X-Ray (Walsh, resilience, ANF, AI, syzygy, Schur-Square)."""
    n_pts = 1 << k
    if len(tt) != n_pts:
        raise ValueError(f"Expected truth table length {n_pts}, got {len(tt)}")
    tt_u8 = (np.asarray(tt, dtype=np.uint8) & 1)
    pop = np.array([bin(i).count("1") for i in range(n_pts)], dtype=np.int32)

    W = fwht_int(tt_u8)
    balanced = bool(int(W[0]) == 0)
    nz = np.nonzero(W)[0]
    if len(nz) == 0:
        res = -1
        eps_max = 1.0
        eps_lin = 1.0
    else:
        min_w = int(pop[nz].min())
        res = (min_w - 1) if balanced else -1
        eps_max = float(np.max(np.abs(W))) / n_pts
        eps_lin = float(np.max(np.abs(W[1:]))) / n_pts

    anf = mobius_anf(tt_u8)
    anf_nz = np.nonzero(anf)[0]
    deg = int(pop[anf_nz].max()) if len(anf_nz) > 0 else 0
    anf_terms = int(len(anf_nz))
    nonlinearity = int((n_pts - int(np.max(np.abs(W)))) // 2)
    is_constant = bool(len(anf_nz) == 0 or (len(anf_nz) == 1 and int(anf_nz[0]) == 0))

    # Siegenthaler ceiling (res == k-1 allows degree 1 linear parity)
    if res >= 0:
        siegenthaler_max_deg = 1 if res == k - 1 else (k - res - 1)
    else:
        siegenthaler_max_deg = k
    tail_sum = sum(math.comb(k, j) for j in range(max(0, res + 1), k + 1))
    parseval_floor = (tail_sum ** -0.5) if tail_sum > 0 else 0.0
    sm_step = (2.0 ** (res + 2 - k)) if (balanced and res >= 0 and res + 2 - k <= 0) else 0.0

    # Histogram of |Walsh| / 2^k values (compact for UI)
    w_hist = Counter(round(abs(int(val)) / n_pts, 6) for val in W)
    hist_list = [{"abs_bias": float(b), "count": int(c)} for b, c in sorted(w_hist.items())]

    # Walsh energy by Hamming degree
    energy_by_deg = []
    for d in range(k + 1):
        mask = pop == d
        e = float(np.sum((W[mask].astype(np.float64) / n_pts) ** 2))
        energy_by_deg.append({"deg": d, "energy": round(e, 6)})

    ai_info = exact_ai_mu_syzygy(tt_u8, k)
    schur = predicate_schur_square(tt_u8, k)
    q_lin = 0.5 * (1.0 + eps_lin)

    return {
        "k": int(k),
        "balanced": balanced,
        "is_constant": is_constant,
        "resilience": int(res),
        "degree": int(deg),
        "siegenthaler_max_deg": int(siegenthaler_max_deg),
        "anf_terms": anf_terms,
        "nonlinearity": nonlinearity,
        "eps_max": round(eps_max, 6),
        "eps_lin": round(eps_lin, 6),
        "q_lin_star": round(q_lin, 6),
        "parseval_floor": round(parseval_floor, 6),
        "sarkar_maitra_step": round(sm_step, 6),
        "ai": ai_info["ai"],
        "mu_ann_p": ai_info["mu_p"],
        "mu_ann_not_p": ai_info["mu_not_p"],
        "syzygy_loss": ai_info["syzygy_loss"],
        "syzygy_warning": ai_info["syzygy_warning"],
        "syzygy_capped": ai_info["syzygy_capped"],
        "schur_square": schur,
        "walsh_histogram": hist_list,
        "energy_by_deg": energy_by_deg,
    }


def analyze_sbox(table: list[int], bits: int) -> dict[str, Any]:
    """Complete S-box audit: bijectivity, DDT, LAT, differential uniformity, degrees, rotation."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 2 or bits > 8:
        raise ValueError("S-box bits must be an integer in [2, 8]")
    n = 1 << bits
    if len(table) != n:
        raise ValueError(f"S-box for {bits} bits must have {n} entries")
    arr = []
    for v in table:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("S-box entries must be integers")
        if v < 0 or v >= n:
            raise ValueError(f"S-box entries must be in [0, {n - 1}]")
        arr.append(v)
    bijective = (len(set(arr)) == n)
    fixed_points = [x for x in range(n) if arr[x] == x]

    # Difference Distribution Table (DDT)
    ddt = np.zeros((n, n), dtype=np.int32)
    for dx in range(n):
        for x in range(n):
            dy = arr[x] ^ arr[x ^ dx]
            ddt[dx, dy] += 1
    ddt_max = int(np.max(ddt[1:, :])) if n > 1 else n
    ddt_prob = round(ddt_max / n, 6)

    # Linear Approximation Table (LAT): count - n/2
    lat = np.zeros((n, n), dtype=np.int32)
    if bits <= 6:
        idx = np.arange(n, dtype=np.uint32)
        s_arr = np.array(arr, dtype=np.uint32)
        for out_mask in range(n):
            # parity of (out_mask & s_arr)
            p_out = np.array([bin(int(v & out_mask)).count("1") & 1 for v in s_arr], dtype=np.uint8)
            w = fwht_int(p_out)
            # W[a] = sum (-1)^{p_out ^ <a,x>} = 2*count_eq - n
            lat[:, out_mask] = w // 2
        lat_max = int(np.max(np.abs(lat[1:, 1:]))) if n > 1 else 0
    else:
        # For 8-bit S-boxes, sample output masks quickly without allocating huge UI matrix
        s_arr = np.array(arr, dtype=np.uint32)
        lat_max = 0
        for out_mask in range(1, n):
            p_out = np.array([bin(int(v & out_mask)).count("1") & 1 for v in s_arr], dtype=np.uint8)
            w = fwht_int(p_out)
            # Exclude trivial zero input mask w[0] for non-bijective 7/8-bit S-boxes.
            m = int(np.max(np.abs(w[1:]))) // 2
            if m > lat_max:
                lat_max = m
    lat_bias = round(lat_max / n, 6)

    # Per-output-bit ANF degrees
    bit_degrees = []
    for bit_i in range(bits):
        tt_bit = np.array([(v >> bit_i) & 1 for v in arr], dtype=np.uint8)
        anf = mobius_anf(tt_bit)
        nz = np.nonzero(anf)[0]
        d = int(max(bin(int(m)).count("1") for m in nz)) if len(nz) > 0 else 0
        bit_degrees.append(d)

    # Rotational symmetry check: rot(S(x)) == S(rot(x))
    def rotl(v: int, sh: int) -> int:
        mask = n - 1
        return ((v << sh) | (v >> (bits - sh))) & mask

    rot_hits = 0
    for sh in range(1, bits):
        if all(arr[rotl(x, sh)] == rotl(arr[x], sh) for x in range(n)):
            rot_hits += 1

    # Warnings
    warnings = []
    if not bijective:
        warnings.append("Not bijective (output collisions leak entropy).")
    if ddt_max >= n // 2:
        warnings.append(f"High differential uniformity ({ddt_max}/{n}).")
    if max(bit_degrees) <= 1:
        warnings.append("Affine/linear S-box (broken trivially by GF(2) elimination).")
    elif max(bit_degrees) == 2:
        warnings.append("Quadratic S-box (degree 2; check algebraic attacks across rounds).")
    if rot_hits > 0:
        warnings.append(f"Rotational symmetry detected ({rot_hits} shift invariant(s)).")

    return {
        "bits": bits,
        "size": n,
        "bijective": bijective,
        "fixed_points_count": len(fixed_points),
        "fixed_points": fixed_points[:16],
        "ddt_max": ddt_max,
        "ddt_max_prob": ddt_prob,
        "is_apn": bool(ddt_max == 2),
        "lat_max": lat_max,
        "lat_max_bias": lat_bias,
        "bit_degrees": bit_degrees,
        "min_deg": min(bit_degrees),
        "max_deg": max(bit_degrees),
        "rotational_invariants": rot_hits,
        "warnings": warnings,
        # Return full DDT/LAT heatmaps only for <= 4-bit S-boxes (<= 16x16)
        "ddt_matrix": ddt.tolist() if bits <= 4 else None,
        "lat_matrix": lat.tolist() if bits <= 4 else None,
    }
