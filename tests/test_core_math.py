"""Unit tests for GF(2) algebra, ANF, WHT, Zeta/SOS, spectral X-Ray, S-boxes, and estimators."""

import math
import numpy as np
import pytest

from cipherxray.estimators import (
    bfs_xl_exponent,
    compute_all_estimators,
    dinur_mq_ceiling,
    multi_shadow_dumer_stern,
    random_restriction_gl_u1_u2,
    sparse_deficit_isd,
)
from cipherxray.linalg import (
    GF2RREF,
    ParityUF,
    benchmark_zeta_sos,
    fwht_int,
    gf2_solve_system,
    mobius_anf,
    naive_subset_sum,
    zeta_sos_transform,
)
from cipherxray.predicates import (
    BUILTIN_SBOXES,
    build_builtin_predicates,
    parse_boolean_expression,
    parse_truth_table_string,
)
from cipherxray.spectral import analyze_predicate, analyze_sbox


def test_builtin_predicates_match_verified_invariants():
    preds = build_builtin_predicates()

    s_p5 = analyze_predicate(preds["P5"]["tt"], 5)
    assert s_p5["balanced"] is True
    assert s_p5["resilience"] == 2
    assert s_p5["degree"] == 2
    assert s_p5["ai"] == 2
    assert s_p5["mu_ann_p"] == 3
    assert s_p5["eps_max"] == pytest.approx(0.5)

    s_xm5 = analyze_predicate(preds["XM5"]["tt"], 5)
    assert s_xm5["balanced"] is True
    assert s_xm5["resilience"] == 2
    assert s_xm5["degree"] == 2
    assert s_xm5["ai"] == 2
    assert s_xm5["mu_ann_p"] == 3

    s_xm7 = analyze_predicate(preds["XOR6_MAJ7"]["tt"], 13)
    assert s_xm7["balanced"] is True
    assert s_xm7["resilience"] == 6
    assert s_xm7["degree"] == 4
    assert s_xm7["ai"] == 4
    assert s_xm7["mu_ann_p"] == 35
    assert s_xm7["eps_max"] == pytest.approx(0.3125)

    s_mm = analyze_predicate(preds["P13_MM"]["tt"], 13)
    assert s_mm["balanced"] is True
    assert s_mm["resilience"] == 2
    assert s_mm["degree"] == 4
    assert s_mm["ai"] == 3
    assert s_mm["mu_ann_p"] == 4
    assert s_mm["eps_max"] == pytest.approx(0.03125)

    s_ism = analyze_predicate(preds["P13_IS_Maj"]["tt"], 13)
    assert s_ism["balanced"] is True
    assert s_ism["resilience"] == 3
    assert s_ism["degree"] == 7
    assert s_ism["ai"] == 5
    assert s_ism["mu_ann_p"] == 19
    assert s_ism["eps_max"] == pytest.approx(0.078125)

    s_isi = analyze_predicate(preds["P13_IS_Inv"]["tt"], 13)
    assert s_isi["balanced"] is True
    assert s_isi["resilience"] == 2
    assert s_isi["degree"] == 10
    assert s_isi["ai"] == 5
    assert s_isi["mu_ann_p"] == 4
    assert s_isi["eps_max"] == pytest.approx(0.03125)


def test_safe_boolean_parser_equivalence():
    preds = build_builtin_predicates()
    p5_expr = parse_boolean_expression("x1 ^ x2 ^ x3 ^ (x4 & x5)")
    assert np.array_equal(p5_expr["tt"], preds["P5"]["tt"])

    xm5_expr = parse_boolean_expression("x1 ^ x2 ^ MAJ(x3, x4, x5)")
    assert np.array_equal(xm5_expr["tt"], preds["XM5"]["tt"])

    # Truth table round-trip
    bits = "".join(str(int(b)) for b in preds["P5"]["tt"])
    tt_parsed = parse_truth_table_string(bits, gates=4)
    assert np.array_equal(tt_parsed["tt"], preds["P5"]["tt"])


def test_gf2rref_tail_hash_finds_hidden_weight3_aliases():
    # x5 ^ x1 ^ x0 = 1 and x4 ^ x1 ^ x0 = 0 => hidden 2-var alias x5 ^ x4 = 1!
    rref = GF2RREF(6)
    ok, pinned, aliases = rref.add_equation((1 << 5) | (1 << 1) | 1, 1)
    assert ok and not pinned
    ok, pinned, aliases = rref.add_equation((1 << 4) | (1 << 1) | 1, 0)
    assert ok
    assert any({u, v} == {4, 5} and d == 1 for u, v, d in aliases)

    uf = ParityUF(6)
    ok_m, _ = uf.merge(5, 4, 1)
    assert ok_m
    ok_p, _ = uf.pin(4, 1)
    assert ok_p
    r, p = uf.find(5)
    assert (uf.fixed[r] ^ p) == 0
    # Contradictory pin must fail
    ok_bad, _ = uf.pin(5, 1)
    assert ok_bad is False


def test_gf2rref_random_full_system():
    rng = np.random.default_rng(123)
    n = 24
    x = rng.integers(0, 2, size=n, dtype=np.uint8)
    rref = GF2RREF(n)
    for _ in range(120):
        mask = int(rng.integers(1, 1 << n))
        rhs = sum(((mask >> i) & 1) & int(x[i]) for i in range(n)) & 1
        ok, _, _ = rref.add_equation(mask, rhs)
        assert ok
    assert rref.rank == n
    assert np.array_equal(rref.decode_full(), x)


def test_zeta_sos_exact_match_and_bench():
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 10, size=1 << 9, dtype=np.int64)
    assert np.array_equal(zeta_sos_transform(arr), naive_subset_sum(arr))
    bench = benchmark_zeta_sos(10, seed=42)
    assert bench["exact_verified"] is True
    assert bench["speedup_ops_x"] > 10.0


def test_anf_wht_roundtrip_invariants():
    preds = build_builtin_predicates()
    tt = preds["P5"]["tt"]
    # Mobius transform is an involution over GF(2)
    assert np.array_equal(mobius_anf(mobius_anf(tt)), tt)
    # Parseval identity: sum(W^2) == N^2
    W = fwht_int(tt)
    assert int(np.sum(W * W)) == len(tt) ** 2


def test_estimators_match_verified_numbers():
    assert multi_shadow_dumer_stern(0.25, 2.0) == pytest.approx(0.4044, abs=0.002)
    assert multi_shadow_dumer_stern(0.3125, 2.0) == pytest.approx(0.5288, abs=0.002)
    assert multi_shadow_dumer_stern(0.34375, 2.0) == pytest.approx(0.5961, abs=0.002)
    assert sparse_deficit_isd(0.75, 2.0, mask_weight=3)["asym"] == pytest.approx(0.6226, abs=0.001)
    assert sparse_deficit_isd(0.75, 2.0, mask_weight=3)["isolated_deficit_add"] == pytest.approx(math.exp(-3), abs=1e-4)
    assert dinur_mq_ceiling(2) == pytest.approx(0.6943)
    assert dinur_mq_ceiling(4) == pytest.approx(0.875)
    assert dinur_mq_ceiling(10) == pytest.approx(0.95)
    _, xl_p5 = bfs_xl_exponent(6.0, 2)
    assert xl_p5 == pytest.approx(0.2751, abs=0.002)

    preds = build_builtin_predicates()
    sp = analyze_predicate(preds["XOR6_MAJ7"]["tt"], 13)
    est = compute_all_estimators(preds["XOR6_MAJ7"]["tt"], sp, 2.0, 22)
    # Sparse secret p=0.2 must collapse MAJ7
    p02 = next(r for r in est["weight_sweep"] if r["p"] == 0.2)
    assert p02["q_lin"] > 0.95
    assert p02["ms_dumer"] < 0.08


def test_sbox_present_keccak_and_weak_affine():
    pres = analyze_sbox(BUILTIN_SBOXES["PRESENT"]["table"], 4)
    assert pres["bijective"] is True
    assert pres["ddt_max"] == 4
    assert pres["lat_max"] == 4
    assert pres["max_deg"] == 3

    weak = analyze_sbox(BUILTIN_SBOXES["AFFINE_WEAK"]["table"], 4)
    assert weak["max_deg"] == 1
    assert any("Affine/linear" in w for w in weak["warnings"])

    chi5 = analyze_sbox(BUILTIN_SBOXES["KECCAK_CHI5"]["table"], 5)
    assert chi5["bijective"] is True
    assert chi5["max_deg"] == 2
    assert chi5["rotational_invariants"] >= 1


def test_gf2_solve_system_inconsistent():
    ok, _, _, _ = gf2_solve_system([0b11, 0b11], [0, 1], 2)
    assert ok is False


def test_random_gpl_u1_u2_exact_factor_and_unbalanced_xl_weighting():
    r5 = random_restriction_gl_u1_u2(5, 2.0)
    assert r5["random_gpl_u1_u2"] == pytest.approx(0.142557, abs=1e-4)
    r13 = random_restriction_gl_u1_u2(13, 2.0)
    assert r13["random_gpl_u1_u2"] == pytest.approx(0.539364, abs=1e-4)

    # Unbalanced 4-bit AND: P=1 with prob 1/16, P=0 with prob 15/16
    and4 = np.zeros(16, dtype=np.uint8)
    and4[15] = 1
    sp = analyze_predicate(and4, 4)
    est = compute_all_estimators(and4, sp, 2.0, 3)
    p1 = 1.0 / 16.0
    mu_weighted = p1 * sp["mu_ann_p"] + (1.0 - p1) * sp["mu_ann_not_p"]
    _, xl_expected = bfs_xl_exponent(2.0 * mu_weighted, sp["ai"])
    assert est["bfs_xl_raw"] == pytest.approx(xl_expected, abs=1e-6)
