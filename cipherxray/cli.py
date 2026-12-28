"""Command-line interface for CipherXRay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

from . import __version__
from .diffusion import (
    feistel_stride_audit,
    run_cjloss_lll_audit,
    run_defensive_otp_audit,
    run_schur_square_demo,
)
from .estimators import compute_all_estimators
from .linalg import benchmark_zeta_sos
from .predicates import (
    BUILTIN_SBOXES,
    build_builtin_predicates,
    parse_boolean_expression,
    parse_truth_table_string,
)
from .server import serve_app
from .solver import run_blind_dpll, run_closed_loop_experiment, run_p5_birthday_attack
from .spectral import analyze_predicate, analyze_sbox
from .validation import (
    MAX_BLIND_DPLL_N,
    MAX_BLIND_DPLL_NODES,
    MAX_FEISTEL_ROUNDS,
    MAX_SOLVER_M,
    MAX_SOLVER_N,
    MAX_SOLVER_SEEDS,
    MAX_STRETCH_C,
    MAX_SUBSET_N,
    MAX_ZETA_K,
    MIN_FEISTEL_ROUNDS,
    MIN_SOLVER_N,
    MIN_STRETCH_C,
    MIN_SUBSET_N,
    MIN_ZETA_K,
    ValidationError,
    require_int,
)


def _load_predicate(name_or_expr: str, tt_str: str | None = None, gates: int | None = None) -> dict[str, Any]:
    gates_val = require_int(gates, "gates", 1, 2000) if gates is not None else None
    if tt_str is not None:
        return parse_truth_table_string(tt_str, gates=gates_val)
    builtins = build_builtin_predicates()
    if name_or_expr in builtins:
        info = dict(builtins[name_or_expr])
        if gates_val is not None:
            info["gates"] = gates_val
        return info
    info = parse_boolean_expression(name_or_expr)
    if gates_val is not None:
        info["gates"] = gates_val
    return info


def _print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, indent=2, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cipherxray",
        description="CipherXRay — Defensive cryptanalysis, S-box/diffusion & constraint-solver workbench",
    )
    parser.add_argument("--version", action="version", version=f"cipherxray {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Run exact spectral, AI, syzygy, Schur, and estimator audit")
    p_aud.add_argument("target", nargs="?", default="P13_IS_Maj", help="Built-in name or Boolean expression")
    p_aud.add_argument("--tt", default=None, help="Binary truth-table string (power-of-2 length)")
    p_aud.add_argument("--gates", type=int, default=None, help="Override circuit gate count S(P)")
    p_aud.add_argument("--stretch", type=float, default=2.0, help="Stretch c = m/n")
    p_aud.add_argument("--json", action="store_true", help="Emit JSON output")

    p_sol = sub.add_parser("solve", help="Run SolverCore closed-loop + wrong-branch + optional blind DPLL")
    p_sol.add_argument("target", nargs="?", default="P13_IS_Maj")
    p_sol.add_argument("--n", type=int, default=None, help="Variables n (default: 120, or 32 for --birthday)")
    p_sol.add_argument("--stretch", type=float, default=2.0)
    p_sol.add_argument("--max-u", type=int, default=3, choices=[1, 2, 3, 4])
    p_sol.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p_sol.add_argument("--blind-n", type=int, default=0, help="If >0, also run blind DPLL at this n (<=40)")
    p_sol.add_argument("--no-tail-hash", action="store_true")
    p_sol.add_argument("--no-greedy", action="store_true")
    p_sol.add_argument("--birthday", action="store_true", help="Run live P5 O(n^3) birthday demo")
    p_sol.add_argument("--json", action="store_true")

    p_sbx = sub.add_parser("sbox", help="Audit an S-box (DDT, LAT, degrees, rotation)")
    p_sbx.add_argument("name", nargs="?", default="PRESENT", help="PRESENT, KECCAK_CHI4, KECCAK_CHI5, AFFINE_WEAK")
    p_sbx.add_argument("--json", action="store_true")

    p_dif = sub.add_parser("diffusion", help="Run r-round Feistel gcd(stride, w) seam scan")
    p_dif.add_argument("--rounds", type=int, default=5)
    p_dif.add_argument("--stride", type=int, default=2)
    p_dif.add_argument("--xor-shift", type=int, default=3)
    p_dif.add_argument("--json", action="store_true")

    p_zet = sub.add_parser("zeta", help="Run Williams Fast Zeta/SOS speedup benchmark")
    p_zet.add_argument("--k", type=int, default=12)
    p_zet.add_argument("--json", action="store_true")

    p_lc = sub.add_parser("latcode", help="Run Schur-Square scrambled-RS & CJLOSS LLL audit")
    p_lc.add_argument("--n", type=int, default=8)
    p_lc.add_argument("--bits", type=int, default=40)
    p_lc.add_argument("--json", action="store_true")

    p_otp = sub.add_parser("otpaudit", help="Run defensive RFC 6238 vs weak OTP self-test")
    p_otp.add_argument("--json", action="store_true")

    p_srv = sub.add_parser("serve", help="Launch local interactive web workbench (127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8787)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "audit":
            if not (MIN_STRETCH_C <= args.stretch <= MAX_STRETCH_C):
                raise ValidationError(f"stretch must be in [{MIN_STRETCH_C}, {MAX_STRETCH_C}]")
            info = _load_predicate(args.target, tt_str=args.tt, gates=args.gates)
            spec = analyze_predicate(info["tt"], info["k"])
            est = compute_all_estimators(info["tt"], spec, args.stretch, info["gates"])
            out = {"predicate": info["name"], "label": info["label"], "gates": info["gates"], "spectral": spec, "estimators": est}
            if args.json:
                _print_json(out)
            else:
                sparse_asym = est["sparse_isd"]["asym"]
                sparse_txt = f"{sparse_asym:.4f}n" if sparse_asym is not None else "infeasible(c*q<=1)"
                print(f"[{info['name']}] k={spec['k']} S(P)={info['gates']}g | res={spec['resilience']} deg={spec['degree']} "
                      f"AI={spec['ai']} mu=({spec['mu_ann_p']},{spec['mu_ann_not_p']}) eps={spec['eps_max']} syz={spec['syzygy_loss']*100:.1f}%")
                print(f"  MS-Dumer={est['ms_dumer']:.4f}n | Sparse-ISD={sparse_txt} | "
                      f"Dinur-MQ={est['dinur_mq']:.4f}n | BFS-XL raw={est['bfs_xl_raw']:.4f}n (sat={est['bfs_xl_sat']:.4f}n)")
                print(f"  Post-Quantum Grover={est['post_quantum']['grover_on_analytical']:.4f}n | "
                      f"E_3SAT={est['e_3sat_analytical']:.6f}*N_3SAT")
            return 0

        if args.cmd == "solve":
            if args.birthday:
                n_b = 32 if args.n is None else args.n
                if not (12 <= n_b <= 64):
                    raise ValidationError("n for --birthday must be in [12, 64]")
                out = run_p5_birthday_attack(n=n_b)
                _print_json(out)
                return 0
            n_val = 120 if args.n is None else args.n
            if not (MIN_SOLVER_N <= n_val <= MAX_SOLVER_N):
                raise ValidationError(f"n must be in [{MIN_SOLVER_N}, {MAX_SOLVER_N}]")
            if not (MIN_STRETCH_C <= args.stretch <= MAX_STRETCH_C):
                raise ValidationError(f"stretch must be in [{MIN_STRETCH_C}, {MAX_STRETCH_C}]")
            if int(round(args.stretch * n_val)) > MAX_SOLVER_M:
                raise ValidationError(f"Total clauses m=c*n exceeds cap ({MAX_SOLVER_M})")
            if not (1 <= len(args.seeds) <= MAX_SOLVER_SEEDS):
                raise ValidationError(f"seeds count must be in [1, {MAX_SOLVER_SEEDS}]")
            seeds = [require_int(s, "seed", 0, 1_000_000) for s in args.seeds]
            info = _load_predicate(args.target)
            if info["k"] >= n_val:
                raise ValidationError(f"n ({n_val}) must be strictly greater than predicate arity k ({info['k']})")
            m_val = int(round(args.stretch * n_val))
            max_simple = math.comb(n_val, info["k"])
            if m_val > max_simple:
                raise ValidationError(f"Clauses m={m_val} exceed maximum simple {info['k']}-edges C({n_val},{info['k']})={max_simple}")
            if args.blind_n < 0:
                raise ValidationError("blind-n must be non-negative")
            if args.blind_n > 0 and not (info["k"] + 1 <= args.blind_n <= MAX_BLIND_DPLL_N):
                raise ValidationError(f"blind-n must be in [{info['k'] + 1}, {MAX_BLIND_DPLL_N}]")
            if args.blind_n > 0:
                b_m = int(round(args.stretch * args.blind_n))
                b_max = math.comb(args.blind_n, info["k"])
                if b_m > b_max:
                    raise ValidationError(
                        f"Blind DPLL clauses m={b_m} exceed maximum simple {info['k']}-edges C({args.blind_n},{info['k']})={b_max}"
                    )
            res = run_closed_loop_experiment(
                info["tt"], info["k"], n_val, args.stretch, seeds,
                split=info["split"], max_u_peel=args.max_u,
                use_tail_hash=not args.no_tail_hash, greedy=not args.no_greedy,
            )
            out: dict[str, Any] = {"predicate": info["name"], "closed_loop": res}
            if args.blind_n > 0:
                out["blind_dpll"] = run_blind_dpll(
                    info["tt"], info["k"], args.blind_n, args.stretch,
                    split=info["split"], max_u_peel=args.max_u, max_nodes=MAX_BLIND_DPLL_NODES,
                )
            _print_json(out)
            return 0

        if args.cmd == "sbox":
            if args.name not in BUILTIN_SBOXES:
                raise ValidationError(f"Unknown S-box '{args.name}'. Choose: {', '.join(sorted(BUILTIN_SBOXES))}")
            sb = BUILTIN_SBOXES[args.name]
            out = {"name": args.name, "notes": sb["notes"], **analyze_sbox(sb["table"], sb["bits"])}
            _print_json(out)
            return 0

        if args.cmd == "diffusion":
            if not (MIN_FEISTEL_ROUNDS <= args.rounds <= MAX_FEISTEL_ROUNDS):
                raise ValidationError(f"rounds must be in [{MIN_FEISTEL_ROUNDS}, {MAX_FEISTEL_ROUNDS}]")
            if not (1 <= args.stride <= 5) or not (1 <= args.xor_shift <= 5):
                raise ValidationError("stride and xor-shift must be in [1, 5]")
            _print_json(feistel_stride_audit(args.rounds, args.stride, args.xor_shift))
            return 0

        if args.cmd == "zeta":
            if not (MIN_ZETA_K <= args.k <= MAX_ZETA_K):
                raise ValidationError(f"k must be in [{MIN_ZETA_K}, {MAX_ZETA_K}]")
            _print_json(benchmark_zeta_sos(args.k))
            return 0

        if args.cmd == "latcode":
            if not (MIN_SUBSET_N <= args.n <= MAX_SUBSET_N):
                raise ValidationError(f"n must be in [{MIN_SUBSET_N}, {MAX_SUBSET_N}]")
            if not (16 <= args.bits <= 80):
                raise ValidationError("bits must be in [16, 80]")
            _print_json({"schur_square_rs": run_schur_square_demo(), "cjloss_lll": run_cjloss_lll_audit(args.n, args.bits)})
            return 0

        if args.cmd == "otpaudit":
            _print_json(run_defensive_otp_audit())
            return 0

        if args.cmd == "serve":
            if not (1024 <= args.port <= 65535):
                raise ValidationError("port must be in [1024, 65535]")
            serve_app(host="127.0.0.1", port=args.port)
            return 0
    except ValidationError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    return 1
