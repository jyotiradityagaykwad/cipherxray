"""Cryptanalytic & post-quantum estimator suite (ISD, Dumer, Dinur MQ, BFS-XL, E_GPL, sweep)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .linalg import H2, fwht_float


def multi_shadow_dumer_stern(eta: float, c: float) -> float:
    """Exact Multi-Shadow Dumer-Stern exponent subject to finite-stretch lambda(u) <= c - 1."""
    if not math.isfinite(eta) or not math.isfinite(c) or c < 1.0:
        raise ValueError("Invalid finite parameters for Dumer-Stern estimator")
    if eta <= 1e-12:
        return 0.0
    if eta >= 0.5 - 1e-12:
        return 1.0
    best = -math.log2(1.0 - eta)
    for i in range(1, 1000):
        u = eta * i / 1000.0
        hu = H2(u)
        lam = hu / (2.0 - hu)
        if lam > c - 1.0:
            continue
        exp = -lam + (1.0 + lam) * (-u * math.log2(eta) - (1.0 - u) * math.log2(1.0 - eta))
        if exp < best:
            best = exp
    return float(min(1.0, max(0.0, best)))


def sparse_deficit_isd(q: float, c: float, mask_weight: int = 0, n_finite: int = 400) -> dict[str, float | None]:
    """Hypergeometric Prange ISD (asymptotic, finite-n, and blind sparse-row +e^-w deficit)."""
    if n_finite <= 0 or not math.isfinite(q) or not math.isfinite(c):
        raise ValueError("Invalid parameters for sparse_deficit_isd")
    deficit = math.exp(-mask_weight) if mask_weight > 0 else 0.0
    if c <= 1.0 or q <= 0.0 or q > 1.0 or c * q <= 1.0:
        return {
            "asym": None,
            "finite": None,
            "with_sparse_deficit": None,
            "isolated_deficit_add": round(float(deficit), 6),
        }
    asym = c * H2(1.0 / c) - c * q * H2(1.0 / (c * q))
    m = int(round(c * n_finite))
    mc = int(math.floor(c * q * n_finite))
    if mc < n_finite:
        fin = None
    else:
        fin_val = (
            math.lgamma(m + 1)
            - math.lgamma(m - n_finite + 1)
            - math.lgamma(mc + 1)
            + math.lgamma(mc - n_finite + 1)
        ) / (n_finite * math.log(2.0))
        fin = round(float(fin_val), 6)
    return {
        "asym": round(float(asym), 6),
        "finite": fin,
        "with_sparse_deficit": round(float(asym + deficit), 6),
        "isolated_deficit_add": round(float(deficit), 6),
    }


def dinur_mq_ceiling(deg: int) -> float:
    """Itai Dinur (2021) worst-case GF(2) degree-d polynomial system exponent."""
    if deg <= 1:
        return 0.0
    if deg == 2:
        return 0.6943
    return round(1.0 - 1.0 / (2.0 * deg), 6)


def bfs_xl_exponent(alpha: float, e: int) -> tuple[float, float]:
    """Boolean BFS semi-regularity delta_reg and Wiedemann XL exponent 2*H_2(delta_reg)."""
    if e <= 1 or alpha <= 0.0:
        return 0.0, 0.0
    zs = np.linspace(1e-5, 1.0, 20000)
    vals = zs / (1.0 + zs) - (alpha * e * (zs ** e)) / (1.0 + (zs ** e))
    d_reg = float(np.max(vals))
    if d_reg <= 0.0:
        return 0.0, 0.0
    return round(d_reg, 6), round(min(1.0, 2.0 * H2(d_reg)), 6)


def random_restriction_gl_u1_u2(k: int, c: float) -> dict[str, float]:
    """Analytical reference exponents for a random k-local predicate (GL, u=1 GPL, u=1+u=2 GPL)."""

    def pi_opt(a: float) -> float:
        tot = 0.0
        for u in range(k + 1):
            p_lin = 1.0 if u <= 1 else (2.0 ** (u + 1 - (1 << u)))
            tot += math.comb(k, u) * ((1.0 - a) ** u) * (a ** (k - u)) * p_lin
        return tot

    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if c * pi_opt(mid) < 1.0 - mid:
            lo = mid
        else:
            hi = mid
    gl = 0.5 * (lo + hi)

    # u=1 peeling only
    best_u1 = 0.0
    for i in range(1, 1001):
        q = gl * i / 1000.0
        lam1 = c * k * 0.5 * (q ** (k - 1))
        val = 1.0 - (1.0 - q) * math.exp(lam1)
        if val > best_u1:
            best_u1 = val

    # u=1 + u=2 unit peeling (4/16 = 0.25 of planted random 2-var subfunctions pin a given variable v;
    # each variable v participates in c*k clauses on average, each with (k-1) choices for the other unknown).
    best_u12 = 0.0
    for i in range(1, 1001):
        q = gl * i / 1000.0
        lam12 = c * k * 0.5 * (q ** (k - 1)) + c * k * (k - 1) * 0.25 * (q ** (k - 2)) * (1.0 - q)
        val = 1.0 - (1.0 - q) * math.exp(lam12)
        if val > best_u12:
            best_u12 = val

    return {
        "random_gl": round(gl, 6),
        "random_gpl_u1": round(max(0.0, best_u1), 6),
        "random_gpl_u1_u2": round(max(0.0, best_u12), 6),
    }


def weight_sweep(tt: np.ndarray, k: int, c: float) -> list[dict[str, float]]:
    """Evaluate constant bias, linear-shadow bias, MS-Dumer, and Sparse-ISD for p = 0.1..0.9."""
    pop = np.array([bin(i).count("1") for i in range(1 << k)], dtype=np.int32)
    signs = 1.0 - 2.0 * np.asarray(tt, dtype=np.float64)
    out: list[dict[str, float]] = []
    for p_int in range(1, 10):
        p = p_int / 10.0
        w = (p ** pop) * ((1.0 - p) ** (k - pop))
        W = fwht_float(w * signs)
        eps_const = abs(float(W[0]))
        eps_lin = float(np.max(np.abs(W[1:])))
        q_lin = 0.5 * (1.0 + eps_lin)
        hp = H2(p)
        dumer = min(hp, multi_shadow_dumer_stern(1.0 - q_lin, c))
        isd_raw = sparse_deficit_isd(q_lin, c)["asym"]
        isd_v = min(hp, isd_raw) if isd_raw is not None else hp
        out.append(
            {
                "p": p,
                "h2_p": round(hp, 5),
                "eps_const": round(eps_const, 5),
                "eps_lin": round(eps_lin, 5),
                "q_lin": round(q_lin, 5),
                "ms_dumer": round(dumer, 5),
                "sparse_isd": round(isd_v, 5),
            }
        )
    return out


def compute_all_estimators(
    tt: np.ndarray,
    spec: dict[str, Any],
    c: float,
    gates: int,
    n_finite: int = 400,
) -> dict[str, Any]:
    """Compute complete classical + post-quantum estimator bundle for a predicate."""
    k = int(spec["k"])
    q_bal = float(spec["q_lin_star"])
    deg = int(spec["degree"])
    ai = int(spec["ai"])
    res = int(spec["resilience"])
    p1 = float(np.mean(np.asarray(tt, dtype=np.float64) != 0))
    mu_avg = p1 * int(spec["mu_ann_p"]) + (1.0 - p1) * int(spec["mu_ann_not_p"])

    # Find dominant non-empty linear mask weight at p=0.5 (for blind sparse-ISD deficit)
    n_pts = 1 << k
    signs = (1.0 - 2.0 * np.asarray(tt, dtype=np.float64)) / n_pts
    W = fwht_float(signs)
    best_mask = 1 + int(np.argmax(np.abs(W[1:])))
    mask_weight = bin(best_mask).count("1")

    dumer_bal = multi_shadow_dumer_stern(1.0 - q_bal, c)
    isd = sparse_deficit_isd(q_bal, c, mask_weight=mask_weight, n_finite=n_finite)
    dinur = dinur_mq_ceiling(deg)
    d_raw, xl_raw = bfs_xl_exponent(c * mu_avg, ai)
    d_sat, xl_sat = bfs_xl_exponent(c * 1.0, ai)
    rr_ref = random_restriction_gl_u1_u2(k, c)
    sweep = weight_sweep(tt, k, c)

    # Linear-shadow unique-decoding capacity threshold: c >= 1 / (1 - H_2(1 - q_bal))
    cap_denom = 1.0 - H2(1.0 - q_bal)
    lpn_cap_c = round(1.0 / cap_denom, 3) if cap_denom > 1e-9 else float("inf")

    # Best analytical classical exponent (excludes empirical closed-loop until run)
    if gates <= 0:
        raise ValueError("gates must be positive")
    isd_asym_num = isd["asym"] if isd["asym"] is not None else math.inf
    e_analytical = min(dumer_bal, isd_asym_num, dinur, xl_sat, 1.0)
    e_quantum_grover = round(0.5 * e_analytical, 6)
    e_quantum_isd_asym = round(0.5 * dumer_bal, 6)
    dist_stretch = round((res + 1) / 2.0, 2) if res >= 0 else 0.0
    inv_xl_stretch = float(ai)

    return {
        "stretch_c": round(c, 4),
        "dominant_mask_weight": mask_weight,
        "ms_dumer": round(dumer_bal, 6),
        "sparse_isd": isd,
        "dinur_mq": round(dinur, 6),
        "bfs_xl_raw": round(xl_raw, 6),
        "bfs_xl_raw_delta": d_raw,
        "bfs_xl_sat": round(xl_sat, 6),
        "bfs_xl_sat_delta": d_sat,
        "random_ref": rr_ref,
        "lpn_capacity_c": lpn_cap_c if math.isfinite(lpn_cap_c) else None,
        "distinguishing_stretch": f"n^{dist_stretch}",
        "xl_inversion_stretch": f"n^{inv_xl_stretch:g}",
        "e_analytical_best": round(e_analytical, 6),
        "e_3sat_analytical": round(e_analytical / (1.0 + c * gates), 6),
        "post_quantum": {
            "grover_on_analytical": e_quantum_grover,
            "quantum_ms_dumer": e_quantum_isd_asym,
            "kikuchi_quartic_note": (
                "Applies to planted noisy k-XOR at super-linear stretch m = omega(n) "
                "(Schmidhuber et al., PRX 2025); linear stretch m = O(n) stays outside "
                "the poly-time regime."
            ),
            "monotone_common_bias_note": (
                "Verify non-monotonicity: monotone THR-XOR PRGs face n^{-n/a} common-bias "
                "distinguishers (D'Antona-Meaux-Unal 2026), noticeable when threshold arity a = Theta(n)."
            ),
        },
        "weight_sweep": sweep,
    }
