"""Reproducible paired benchmark: u <= 3 vs u <= 4 affine-hull peeling.

Runs XOR6_MAJ7, P13_MM, P13_IS_Maj, and P13_IS_Inv side-by-side at
n in (200, 400) and c in (1.1, 2.0) on identical hypergraphs and secrets
per seed, saving verified JSON and Markdown tables to benchmarks/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cipherxray.hypergraph import generate_regular_hypergraph
from cipherxray.predicates import build_builtin_predicates
from cipherxray.solver import ClosedLoopSolver


class _InstrumentedSolver(ClosedLoopSolver):
    """Counts exact u = 4 clauses that emit >= 1 affine equation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.u4_partial_hits = 0
        self.u4_retired_hits = 0

    def _analyze_clause(self, a: int) -> tuple[str, list[tuple[int, int]]]:
        status, eqs = super()._analyze_clause(a)
        if self.clause_u[a] == 4 and eqs:
            if status == "RETIRED":
                self.u4_retired_hits += 1
            else:
                self.u4_partial_hits += 1
        return status, eqs


def run_cell(info: dict[str, Any], n: int, c: float, seeds: list[int]) -> dict[str, Any]:
    g3_list: list[float] = []
    g4_list: list[float] = []
    t3_ms = 0.0
    t4_ms = 0.0
    fp3 = 0
    fp4 = 0
    partial_hits = 0
    retired_hits = 0
    exact_reg_all = True

    for seed in seeds:
        rng = np.random.default_rng(int(seed) + 1000 * int(n) + int(round(c * 100)))
        edges, exact_reg = generate_regular_hypergraph(n, c, info["k"], rng, split=info["split"])
        exact_reg_all = exact_reg_all and exact_reg

        x_star = np.zeros(n, dtype=np.uint8)
        x_star[: n // 2] = 1
        rng.shuffle(x_star)
        idxs = np.zeros(len(edges), dtype=np.uint32)
        for s_i in range(info["k"]):
            idxs |= x_star[edges[:, s_i]].astype(np.uint32) << s_i
        y = info["tt"][idxs].copy()

        t0 = time.perf_counter()
        s3 = ClosedLoopSolver(edges, y, info["tt"], info["k"], n, max_u_peel=3)
        r3 = s3.run_oracle_and_wrong_branches(x_star, np.random.default_rng(seed + 7777))
        t3_ms += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        s4 = _InstrumentedSolver(edges, y, info["tt"], info["k"], n, max_u_peel=4)
        r4 = s4.run_oracle_and_wrong_branches(x_star, np.random.default_rng(seed + 7777))
        t4_ms += (time.perf_counter() - t0) * 1000.0

        g3_list.append(r3["g_over_n"])
        g4_list.append(r4["g_over_n"])
        fp3 += r3["wrong_branch_collisions"]
        fp4 += r4["wrong_branch_collisions"]
        partial_hits += s4.u4_partial_hits
        retired_hits += s4.u4_retired_hits

    a3 = np.array(g3_list, dtype=np.float64)
    a4 = np.array(g4_list, dtype=np.float64)
    diff = a4 - a3
    ns = len(seeds)
    m3 = float(np.mean(a3))
    m4 = float(np.mean(a4))
    delta = float(np.mean(diff))
    return {
        "predicate": info["name"],
        "n": n,
        "c": c,
        "seeds": seeds,
        "exact_regular": exact_reg_all,
        "u3_mean": round(m3, 6),
        "u3_std": round(float(np.std(a3)), 6),
        "u3_runs": [round(x, 6) for x in g3_list],
        "u4_mean": round(m4, 6),
        "u4_std": round(float(np.std(a4)), 6),
        "u4_runs": [round(x, 6) for x in g4_list],
        "delta_mean": round(delta, 6),
        "delta_std": round(float(np.std(diff)), 6),
        "wins": int(np.sum(diff < -1e-9)),
        "losses": int(np.sum(diff > 1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "est_bits_saved_n128": round(-delta * 128.0, 2),
        "est_speedup_n128_x": round(2.0 ** (-delta * 128.0), 2),
        "u4_partial_per_seed": round(partial_hits / ns, 2),
        "u4_retired_per_seed": round(retired_hits / ns, 2),
        "wrong_branch_fp_u3": fp3,
        "wrong_branch_fp_u4": fp4,
        "elapsed_ms_u3": round(t3_ms, 1),
        "elapsed_ms_u4": round(t4_ms, 1),
    }


def build_markdown(payload: dict[str, Any]) -> str:
    rows = payload["results"]
    lines = [
        "# Paired `u <= 3` vs `u <= 4` Affine-Hull Peeling Benchmark",
        "",
        f"- **Date (UTC):** {payload['generated_at_utc']}",
        f"- **Seeds per cell:** `{payload['seeds']}` (identical hypergraphs & balanced secrets per seed)",
        "- **Predicates (`k = 13`):** `P13_MM`, `P13_IS_Maj`, `XOR6_MAJ7`, `P13_IS_Inv`",
        "- **Grid:** `n ∈ {200, 400}`, `c ∈ {1.1, 2.0}`",
        "- **Note:** Metrics report oracle-guided closed-loop branching rate `g/n` (not full blind DPLL at `n = 200..400` or an asymptotic proof). Idealized `n = 128` bit/speedup columns simply compute `2^(-delta * 128)`.",
        "",
        "| Predicate | `c` | `n` | `u <= 3` | `u <= 4` | Delta (`u4 - u3`) | W / L / T | `u=4` partial/ret per seed | Idealized Δbits @128 | FP (`u3`/`u4`) | ms (`u3`/`u4`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['predicate']}` | {r['c']:.1f} | {r['n']} | {r['u3_mean']:.4f} | {r['u4_mean']:.4f} | "
            f"{r['delta_mean']:+.4f} | {r['wins']} / {r['losses']} / {r['ties']} | "
            f"{r['u4_partial_per_seed']:.1f} / {r['u4_retired_per_seed']:.1f} | "
            f"{r['est_bits_saved_n128']:+.2f}b ({r['est_speedup_n128_x']:.2f}x) | "
            f"{r['wrong_branch_fp_u3']}/{r['wrong_branch_fp_u4']} | "
            f"{r['elapsed_ms_u3']:.0f}/{r['elapsed_ms_u4']:.0f} |"
        )
    lines.extend(["", "## Per-Predicate Aggregate Summary", ""])
    lines.append("| Predicate | `c = 1.1` W/L/T (avg delta) | `c = 2.0` W/L/T (avg delta) | Total FP |")
    lines.append("| --- | :---: | :---: | ---: |")
    for name in payload["predicates"]:
        c11 = [r for r in rows if r["predicate"] == name and abs(r["c"] - 1.1) < 1e-6]
        c20 = [r for r in rows if r["predicate"] == name and abs(r["c"] - 2.0) < 1e-6]
        w11, l11, t11 = sum(x["wins"] for x in c11), sum(x["losses"] for x in c11), sum(x["ties"] for x in c11)
        w20, l20, t20 = sum(x["wins"] for x in c20), sum(x["losses"] for x in c20), sum(x["ties"] for x in c20)
        d11 = float(np.mean([x["delta_mean"] for x in c11]))
        d20 = float(np.mean([x["delta_mean"] for x in c20]))
        fp = sum(x["wrong_branch_fp_u3"] + x["wrong_branch_fp_u4"] for x in c11 + c20)
        lines.append(
            f"| `{name}` | {w11}/{l11}/{t11} (`{d11:+.4f}`) | {w20}/{l20}/{t20} (`{d20:+.4f}`) | {fp} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    preds = build_builtin_predicates()
    names = ["P13_MM", "P13_IS_Maj", "XOR6_MAJ7", "P13_IS_Inv"]
    sizes = [200, 400]
    stretches = [1.1, 2.0]
    seeds = [11, 22, 33, 44, 55]

    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    print(f"Running paired u<=3 vs u<=4 benchmark (seeds={seeds})", flush=True)
    print(f"{'Pred':<11} {'c':>4} {'n':>4} | {'u<=3':>7} {'u<=4':>7} {'delta':>8} | {'W/L/T':>7} | {'p/r':>9} | {'FP':>3}", flush=True)
    print("-" * 78, flush=True)
    for name in names:
        info = preds[name]
        for c in stretches:
            for n in sizes:
                cell = run_cell(info, n, c, seeds)
                results.append(cell)
                print(
                    f"{name:<11} {c:>4.1f} {n:>4} | {cell['u3_mean']:>7.4f} {cell['u4_mean']:>7.4f} "
                    f"{cell['delta_mean']:>+8.4f} | {cell['wins']}/{cell['losses']}/{cell['ties']:<3} | "
                    f"{cell['u4_partial_per_seed']:>4.1f}/{cell['u4_retired_per_seed']:<4.1f} | "
                    f"{cell['wrong_branch_fp_u3'] + cell['wrong_branch_fp_u4']:>3}",
                    flush=True,
                )

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "predicates": names,
        "sizes": sizes,
        "stretches": stretches,
        "seeds": seeds,
        "results": results,
    }
    json_path = out_dir / "u3_vs_u4_results.json"
    md_path = out_dir / "u3_vs_u4_results.md"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(build_markdown(payload), encoding="utf-8")
    print(f"\nSaved:\n  {json_path}\n  {md_path}", flush=True)


if __name__ == "__main__":
    main()
