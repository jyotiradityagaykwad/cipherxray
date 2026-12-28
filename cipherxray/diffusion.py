"""Blue-team cipher diffusion (gcd stride), defensive OTP audit, Schur-Square RS, and CJLOSS LLL."""

from __future__ import annotations

import hashlib
import hmac
import math
import random
import secrets
import struct
import time
from fractions import Fraction
from typing import Any

import numpy as np

from .linalg import fwht_int, gf2_rank_and_basis, gf2_solve_system, mobius_anf
from .validation import MAX_LLL_ITERS, MAX_OTP_SAMPLES


# =====================================================================
# 1. r-Round Feistel gcd(stride, w) Diffusion & Half-Space GF(2) Rank
# =====================================================================
def feistel_stride_audit(rounds: int = 5, stride: int = 2, xor_shift: int = 3, seed: int = 42) -> dict[str, Any]:
    """Audit a 12-bit (w=6 half-width) Davies-Meyer toy Feistel for gcd(stride, w) diffusion seams."""
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    rng = np.random.default_rng(seed)
    w = 6
    n = 2 * w
    round_keys = [int(rng.integers(0, 1 << w)) for _ in range(rounds)]
    gcd_val = math.gcd(stride, w)

    def f_round(x: int) -> int:
        L = (x >> w) & 0x3F
        R = x & 0x3F
        for rk in round_keys:
            r_in = R ^ rk
            nl = 0
            for i in range(w):
                a = (r_in >> i) & 1
                b = (r_in >> ((i + stride) % w)) & 1
                c = (r_in >> ((i + xor_shift) % w)) & 1
                nl |= (a & b ^ c) << i
            L, R = R, (L ^ nl) & 0x3F
        return (((L << w) | R) ^ x) & 0xFFF

    # Evaluate full 12-bit output bit 0 (Davies-Meyer) for ANF / Walsh / half-space rank
    n_pts = 1 << n
    outs = np.array([f_round(x) for x in range(n_pts)], dtype=np.uint16)
    tt0 = (outs & 1).astype(np.uint8)
    anf = mobius_anf(tt0)
    nz = np.nonzero(anf)[0]
    anf_deg = int(max(bin(int(m)).count("1") for m in nz)) if len(nz) > 0 else 0
    W = fwht_int(tt0)
    pop = np.array([bin(i).count("1") for i in range(n_pts)], dtype=np.int32)
    low_energy = float(np.sum((W[pop <= 3].astype(np.float64) / n_pts) ** 2))

    # Half-space 64x64 GF(2) rank matrix M[L, R] = out_bit0(L<<6 | R)
    rows_64 = []
    for L in range(64):
        rm = 0
        base = L << 6
        for R in range(64):
            if int(tt0[base | R]):
                rm |= 1 << R
        rows_64.append(rm)
    half_rank, _ = gf2_rank_and_basis(rows_64)

    # Per-round progression curve
    progression = []
    for rr in range(1, rounds + 1):
        sub_outs = np.zeros(n_pts, dtype=np.uint8)
        for x in range(n_pts):
            L = (x >> w) & 0x3F
            R = x & 0x3F
            for rk in round_keys[:rr]:
                r_in = R ^ rk
                nl = 0
                for i in range(w):
                    a = (r_in >> i) & 1
                    b = (r_in >> ((i + stride) % w)) & 1
                    c = (r_in >> ((i + xor_shift) % w)) & 1
                    nl |= (a & b ^ c) << i
                L, R = R, (L ^ nl) & 0x3F
            sub_outs[x] = (((L << w) | R) ^ x) & 1
        r_rows = []
        for L in range(64):
            rm = 0
            base = L << 6
            for R in range(64):
                if int(sub_outs[base | R]):
                    rm |= 1 << R
            r_rows.append(rm)
        hr, _ = gf2_rank_and_basis(r_rows)
        sa = mobius_anf(sub_outs)
        snz = np.nonzero(sa)[0]
        sdeg = int(max(bin(int(m)).count("1") for m in snz)) if len(snz) > 0 else 0
        progression.append({"round": rr, "half_space_rank": hr, "anf_deg": sdeg, "anf_terms": int(len(snz))})

    seam_warning = gcd_val > 1
    return {
        "half_width": w,
        "rounds": rounds,
        "stride": stride,
        "xor_shift": xor_shift,
        "gcd_stride_w": gcd_val,
        "isolated_islands": gcd_val,
        "anf_deg_bit0": anf_deg,
        "anf_terms_bit0": int(len(nz)),
        "low_deg_energy_le3": round(low_energy, 5),
        "half_space_rank_64": half_rank,
        "seam_warning": seam_warning,
        "verdict": (
            f"WEAK DIFFUSION: gcd({stride}, {w})={gcd_val} splits AND ring into {gcd_val} isolated islands!"
            if seam_warning
            else f"UNIFIED RING: gcd({stride}, {w})=1 couples all {w} lanes."
        ),
        "progression": progression,
    }


# =====================================================================
# 2. Defensive 2FA / OTP Compliance Audit (Ephemeral CSPRNG Keys Only!)
# =====================================================================
def _hotp_sha256(key: bytes, counter: int, digits: int = 6) -> int:
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha256).digest()
    offset = digest[-1] & 0x0F
    code = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return code % (10 ** digits)


def run_defensive_otp_audit(samples: int = 120) -> dict[str, Any]:
    """Compare weak deg-1/deg-2 custom OTP toys vs RFC 6238 HMAC-SHA256 using ephemeral CSPRNG keys."""
    if isinstance(samples, bool) or not isinstance(samples, int) or not (1 <= samples <= MAX_OTP_SAMPLES):
        raise ValueError(f"samples must be an integer in [1, {MAX_OTP_SAMPLES}]")
    # Ephemeral CSPRNG secrets generated fresh every run (zero hardcoded keys!)
    key_a = int.from_bytes(secrets.token_bytes(2), "big") & 0x0FFF
    key_b = int.from_bytes(secrets.token_bytes(2), "big") & 0x0FFF
    key_c = secrets.token_bytes(32)

    def otp_a(t: int) -> int:
        # Weak Model A: linear XOR OTP (12-bit)
        return (t ^ key_a) & 0x0FFF

    def otp_b(t: int) -> int:
        # Weak Model B: degree-2 1-AND custom OTP (12-bit)
        return ((t ^ key_b) ^ ((t & key_b) << 1)) & 0x0FFF

    def otp_c(t: int) -> int:
        # Proper Model C: RFC 6238 / HOTP-SHA256 (truncated to 12 bits for ANF/Walsh check)
        return _hotp_sha256(key_c, t, digits=6) & 0x0FFF

    # Test Model A recovery in 1 sample
    t_sample = 0x5A3
    rec_a = otp_a(t_sample) ^ t_sample
    model_a_broken = (rec_a == key_a)

    # Test Model B degree-2 algebraic key recovery over `samples` chosen/observed inputs
    # Variable unknowns: key_b bits k_0..k_11 (12 bits); equation for output bit j:
    #   j=0: t_0 ^ k_0 = y_0  (deg 1!)
    #   j>0: t_j ^ k_j ^ (t_{j-1} & k_{j-1}) = y_j  (linear in k_0..k_11 for known t!)
    masks_b: list[int] = []
    rhs_b: list[int] = []
    rng_t = secrets.SystemRandom()
    for _ in range(samples):
        t_val = rng_t.randrange(1 << 12)
        y_val = otp_b(t_val)
        for j in range(12):
            row = 1 << j
            r = ((y_val >> j) ^ (t_val >> j)) & 1
            if j > 0 and ((t_val >> (j - 1)) & 1):
                row ^= 1 << (j - 1)
            masks_b.append(row)
            rhs_b.append(r)
    ok_b, rank_b, free_b, rows_b = gf2_solve_system(masks_b, rhs_b, 12)
    rec_b = 0
    if ok_b and len(free_b) == 0:
        for rm, rv in rows_b:
            p = rm.bit_length() - 1
            if rv:
                rec_b |= 1 << p
    model_b_broken = (ok_b and len(free_b) == 0 and rec_b == key_b)

    # ANF + Walsh low-degree check on bit 0 of Models A, B, C vs random 12-bit baseline
    n_pts = 1 << 12
    pop = np.array([bin(i).count("1") for i in range(n_pts)], dtype=np.int32)
    results = {}
    for label, fn in [("model_a_xor", otp_a), ("model_b_1and", otp_b), ("model_c_hmac_sha256", otp_c)]:
        tt = np.array([fn(x) & 1 for x in range(n_pts)], dtype=np.uint8)
        anf = mobius_anf(tt)
        nz = np.nonzero(anf)[0]
        deg = int(max(bin(int(m)).count("1") for m in nz)) if len(nz) > 0 else 0
        W = fwht_int(tt)
        low_e = float(np.sum((W[pop <= 3].astype(np.float64) / n_pts) ** 2))
        results[label] = {"anf_deg": deg, "anf_terms": int(len(nz)), "low_deg_energy_le3": round(low_e, 5)}

    rand_tt = np.unpackbits(np.frombuffer(secrets.token_bytes((n_pts + 7) // 8), dtype=np.uint8))[:n_pts]
    r_anf = mobius_anf(rand_tt)
    r_nz = np.nonzero(r_anf)[0]
    r_W = fwht_int(rand_tt)
    rand_ref = {
        "anf_deg": int(max(bin(int(m)).count("1") for m in r_nz)) if len(r_nz) > 0 else 0,
        "anf_terms": int(len(r_nz)),
        "low_deg_energy_le3": round(float(np.sum((r_W[pop <= 3].astype(np.float64) / n_pts) ** 2)), 5),
    }

    # Verify constant-time compare + replay-window rejection on Model C
    valid_counter = 1000
    last_used = -1
    good_code = f"{_hotp_sha256(key_c, valid_counter, 6):06d}"

    def verify_totp(submitted: str, counter: int) -> bool:
        nonlocal last_used
        if counter <= last_used:
            return False
        expected = f"{_hotp_sha256(key_c, counter, 6):06d}"
        if hmac.compare_digest(submitted, expected):
            last_used = counter
            return True
        return False

    first_ok = verify_totp(good_code, valid_counter)
    replay_blocked = not verify_totp(good_code, valid_counter)
    next_expected = f"{_hotp_sha256(key_c, valid_counter + 1, 6):06d}"
    wrong_code = "000000" if next_expected != "000000" else "111111"
    wrong_blocked = not verify_totp(wrong_code, valid_counter + 1)

    return {
        "ephemeral_csprng_used": True,
        "model_a_recovered_1_sample": model_a_broken,
        "model_b_recovered_linearized": model_b_broken,
        "model_b_rank": f"{rank_b}/12",
        "spectral_comparison": results,
        "random_baseline_12bit": rand_ref,
        "model_c_controls": {
            "first_valid_accepted": first_ok,
            "replay_blocked": replay_blocked,
            "wrong_code_blocked": wrong_blocked,
            "constant_time_compare": True,
        },
        "disclaimer": (
            "Synthetic offline compliance test using ephemeral CSPRNG secrets. "
            "No real user credentials or live authentication services are targeted."
        ),
    }


# =====================================================================
# 3. Schur-Square Scrambled Reed-Solomon Code Distinguisher (over GF(257))
# =====================================================================
def _gf_p_rank(mat: list[list[int]], p: int) -> int:
    rows = [r[:] for r in mat]
    nrows = len(rows)
    if nrows == 0:
        return 0
    ncols = len(rows[0])
    r = 0
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if rows[i][c] % p != 0:
                piv = i
                break
        if piv == -1:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c] % p, p - 2, p)
        rows[r] = [(val * inv) % p for val in rows[r]]
        for i in range(nrows):
            if i != r and rows[i][c] % p != 0:
                factor = rows[i][c] % p
                rows[i] = [(rows[i][j] - factor * rows[r][j]) % p for j in range(ncols)]
        r += 1
    return r


def run_schur_square_demo(k_dim: int = 6, n_code: int = 30, seed: int = 2026) -> dict[str, Any]:
    """Show Schur-Square dim(C * C) exposing scrambled Reed-Solomon vs random linear code."""
    p = 257
    if not (1 <= k_dim <= n_code < p):
        raise ValueError(f"Require 1 <= k_dim <= n_code < {p}")
    rng = np.random.default_rng(seed)
    pts = list(range(1, n_code + 1))

    # Plain RS generator matrix (k_dim x n_code): row i = [a^i for a in pts]
    rs_gen = [[pow(a, i, p) for a in pts] for i in range(k_dim)]

    # Scramble columns AND multiply on the left by a random invertible k_dim x k_dim matrix!
    perm = rng.permutation(n_code).tolist()
    while True:
        M = rng.integers(0, p, size=(k_dim, k_dim)).tolist()
        if _gf_p_rank(M, p) == k_dim:
            break
    rs_scr = []
    for i in range(k_dim):
        row = []
        for j in range(n_code):
            col = perm[j]
            val = sum(M[i][t] * rs_gen[t][col] for t in range(k_dim)) % p
            row.append(val)
        rs_scr.append(row)

    # Random dense linear code of same dimensions
    rnd_gen = rng.integers(0, p, size=(k_dim, n_code)).tolist()

    def schur_dim(G: list[list[int]]) -> int:
        prods = []
        for i in range(k_dim):
            for j in range(i, k_dim):
                prods.append([(G[i][c] * G[j][c]) % p for c in range(n_code)])
        return _gf_p_rank(prods, p)

    d_rs = schur_dim(rs_gen)
    d_scr = schur_dim(rs_scr)
    d_rnd = schur_dim(rnd_gen)
    max_sq = min(n_code, k_dim * (k_dim + 1) // 2)
    return {
        "field": f"GF({p})",
        "k": k_dim,
        "n": n_code,
        "max_schur_dim": max_sq,
        "rs_plain_dim": d_rs,
        "rs_scrambled_dim": d_scr,
        "random_code_dim": d_rnd,
        "basis_invariant": bool(d_rs == d_scr),
        "rs_expected_2k_minus_1": min(n_code, 2 * k_dim - 1),
        "detected_hidden_algebraic_code": bool(d_scr < d_rnd and d_scr == 2 * k_dim - 1),
    }


# =====================================================================
# 4. Exact Rational CJLOSS / Kannan LLL Subset-Sum Density Audit
# =====================================================================
def _exact_lll(
    basis: list[list[int]],
    delta: Fraction = Fraction(3, 4),
    max_iters: int = MAX_LLL_ITERS,
    deadline: float | None = None,
) -> tuple[list[list[int]], bool]:
    """Pure-Python exact rational LLL on list of column vectors (stored as rows)."""
    B = [[int(x) for x in v] for v in basis]
    m = len(B)
    if m <= 1:
        return B, False

    def gram_schmidt(vecs):
        ortho = []
        mu = [[Fraction(0)] * m for _ in range(m)]
        norms = []
        for i in range(m):
            w = [Fraction(x) for x in vecs[i]]
            for j in range(i):
                denom = norms[j]
                if denom == 0:
                    mu[i][j] = Fraction(0)
                else:
                    num = sum(Fraction(vecs[i][t]) * ortho[j][t] for t in range(len(w)))
                    mu[i][j] = num / denom
                    w = [w[t] - mu[i][j] * ortho[j][t] for t in range(len(w))]
            ortho.append(w)
            norms.append(sum(x * x for x in w))
        return mu, norms

    k = 1
    iters = 0
    truncated = False
    mu, norms = gram_schmidt(B)
    while k < m:
        if iters >= max_iters:
            truncated = True
            break
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("LLL deadline exceeded")
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = int(round(mu[k][j]))
                B[k] = [B[k][t] - q * B[j][t] for t in range(len(B[k]))]
                mu, norms = gram_schmidt(B)
        if norms[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norms[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norms = gram_schmidt(B)
            k = max(k - 1, 1)
    return B, truncated


def run_cjloss_lll_audit(
    n: int = 8,
    bits: int = 40,
    seed: int = 99,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Audit CJLOSS Kannan lattice short-vector collapse on a Subset-Sum instance."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if bits < 2:
        raise ValueError("bits must be >= 2")
    t0 = time.perf_counter()
    upper = 1 << bits
    prng = random.Random(seed)
    weights = [prng.randrange(upper // 2, upper) for _ in range(n)]
    x_star = [prng.randint(0, 1) for _ in range(n)]
    target = sum(a * x for a, x in zip(weights, x_star))
    density = n / math.log2(max(weights))

    # Build CJLOSS lattice columns (stored as rows for LLL):
    # (2*I_n | 0 | 2*N*a_i) and (-1_n | 1 | -2*N*target)
    N = math.ceil(math.sqrt(n + 1)) * 2
    rows = []
    for i in range(n):
        v = [0] * (n + 2)
        v[i] = 2
        v[n + 1] = 2 * N * weights[i]
        rows.append(v)
    last = [-1] * n + [1, -2 * N * target]
    rows.append(last)

    reduced, lll_truncated = _exact_lll(rows, max_iters=MAX_LLL_ITERS, deadline=deadline)
    target_norm_sq = n + 1
    short_vecs = []
    recovered = False
    for v in reduced:
        norm_sq = sum(x * x for x in v)
        if v[n + 1] == 0 and abs(v[n]) == 1 and all(abs(v[i]) == 1 for i in range(n)):
            short_vecs.append(norm_sq)
            sign = v[n]
            cand = [((sign * v[i]) + 1) // 2 for i in range(n)]
            if cand == x_star:
                recovered = True

    return {
        "n": n,
        "weight_bits": bits,
        "density": round(density, 4),
        "target_norm_sq": target_norm_sq,
        "short_valid_vectors_found": len(short_vecs),
        "shortest_found_norm_sq": min(sum(x * x for x in v) for v in reduced),
        "h_q_pin_note": "Over Q, H_{Q,pin} leaves the slice uncollapsed unless explicit pins or LLL short vectors force coordinates.",
        "lll_recovered_secret": recovered,
        "lll_truncated": lll_truncated,
        "regime": "LOW_DENSITY_VULNERABLE" if recovered else "HIGH_DENSITY_RESISTANT",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
