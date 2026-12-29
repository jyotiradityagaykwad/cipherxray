# Empirical Scaling of Exact $u \le 4$ Subset Affine-Hull Peeling on 13-Input Local Goldreich-Style Predicates (and Methodological Pitfalls)

**Author:** Jyotiraditya Gaykwad *(draft prepared with automated AI-assisted tooling; verify every equation, script, and reference independently before any public submission)*  
**Artifact / Code:** `CipherXRay` (`benchmarks/u3_vs_u4_benchmark.py`, `benchmarks/u3_vs_u4_results.json`)  
**Date:** December 2026  

---

## Abstract

Local $k$-ary Boolean predicates evaluated on sparse expanding hypergraphs underpin Goldreich-style one-way functions and pseudorandom generators. Static cryptanalytic estimators (linear-shadow Dumer–Stern ISD, sparse-deficit Prange ISD, Dinur MQ bounds, and Boolean BFS-XL) provide asymptotic upper bounds, yet can substantially overestimate empirical solver resistance when low-arity reduced constraints expose hidden affine relations during search.

We present a reproducible empirical study comparing exact $u \le 3$ and $u \le 4$ subset affine-hull peeling coupled with non-pivot tail-hash incremental $\mathbb{F}_2$ reduced row echelon form (RREF) and $2^{-(u-1)}$ peeling-pressure greedy branching across four balanced $k = 13$ predicates (`P13_MM`, `P13_IS_Maj`, `XOR6_MAJ7`, and `P13_IS_Inv`), plus two $k = 5$ baselines (`P5`, `XM5`). Across **160 paired runs** ($n \in \{200, 400\}$, $c = m/n \in \{1.1, 2.0\}$, identical hypergraphs and balanced secrets per seed, **0 wrong-branch false positives**), upgrading from $u \le 3$ to $u \le 4$ yields a **small, consistent edge** on `P13_MM` ($-0.0027$ to $-0.0033$ avg $\Delta g/n$), `P13_IS_Maj` ($-0.0023$ to $-0.0027$), and `P13_IS_Inv` ($-0.0043$ to $-0.0055$), while leaving `XOR6_MAJ7` essentially flat ($0$ partial $u = 4$ peels at $c = 2.0$). An extended $n = 100 \dots 600$ scaling check at $c = 2.0$ (184 paired runs, 0 false positives) confirms that partial $u = 4$ affine constraints grow linearly with $n$ on both Indirect-Sum predicates (`P13_IS_Inv`: $0.4144 \to 0.4011$ at $n = 600$; `P13_IS_Maj`: $0.3872 \to 0.3750$). Finally, we document **seven concrete mathematical and implementation bugs** caught while validating the benchmark harness (including a factor-of-2 error in the random-restriction $u = 2$ reference formula, `1-WL` blindness on regular hypergraphs, and local syzygy loss distorting raw `BFS-XL`).

> **Scope & Limitations:** All large-$n$ measurements ($n \ge 100$) report **oracle-guided closed-loop branching rates** $g/n$, not full blind-DPLL trees at $n = 400$ and **not** an asymptotic complexity proof or $P \ne NP$ claim.

---

## 1. Introduction & Contributions

Evaluating candidate $k$-local predicates $P : \{0,1\}^k \to \{0,1\}$ at linear stretch $m = c n$ requires balancing classical spectral resistance (resilience $t$, maximum non-empty linear bias $\varepsilon_{\text{lin}}$), algebraic resistance (degree $d$, algebraic immunity $\text{AI}(P)$, annihilator counts $\mu_{\text{ann}}$), circuit size $S(P)$ (which governs 3-SAT density), and hypergraph expansion.

This technical note contributes:

1. **A sound, reproducible closed-loop solver** (`CipherXRay` `SolverCore`) combining exact $u \le 4$ subset affine-hull extraction, complete 2-variable alias extraction via non-pivot tail hashing in incremental $\mathbb{F}_2$ RREF, parity Union-Find compression, and automated wrong-branch contradiction checks.
2. **Paired empirical scaling benchmarks** comparing $u \le 3$ and $u \le 4$ across four structurally distinct $k = 13$ predicates at $n \in \{200, 400\}$, $c \in \{1.1, 2.0\}$ (and $n = 100 \dots 600$ at $c = 2.0$), reporting **both** positive improvements and null/reversed cases honestly.
3. **A catalog of seven real methodological and software bugs** discovered and fixed during verification, each backed by automated regression tests.

---

## 2. Evaluated Predicates

Table 1 summarizes the exact Boolean properties verified by `cipherxray.spectral.analyze_predicate` for all six built-in predicates.

| Predicate | $k$ | Gates $S(P)$ | $\text{res}(P)$ | $\deg(P)$ | $\text{AI}(P)$ | $\mu(P, 1 \oplus P)$ | $\varepsilon_{\max}$ | Local Syzygy Loss | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| `P5` | 5 | 4 | 2 | 2 | 2 | 3 / 3 | 0.500000 | 40.0% | Classic $x_1 \oplus x_2 \oplus x_3 \oplus x_4 x_5$; $O(n^3)$ at $m = n^{1.5}$ |
| `XM5` | 5 | 6 | 2 | 2 | 2 | 3 / 3 | 0.500000 | 40.0% | $\text{XOR}_2\text{-MAJ}_3$ baseline |
| `XOR6_MAJ7` | 13 | 22 | 6 | 4 | 4 | 35 / 35 | 0.312500 | 41.8% | $(12, 14)$-biregular direct-sum baseline |
| `P13_MM` | 13 | 25 | 2 | 4 | 3 | 4 / 4 | 0.031250 | 11.5% | Compact Maiorana–McFarland-style construction |
| `P13_IS_Maj` | 13 | 50 | 3 | 7 | 5 | 19 / 19 | 0.078125 | 30.4% | Indirect Sum twisted majority (exact 50 gates) |
| `P13_IS_Inv` | 13 | ~95 | 2 | 10 | 5 | 4 / 4 | 0.031250 | 7.7% | Indirect Sum $\mathbb{F}_{2^8}$ inverse (Tseitin exposes $y \cdot w = 1$) |

On the `P5` baseline, our live birthday-collision test (`python -m cipherxray solve P5 --birthday`) recovers the exact planted 32-bit secret at $m = 2.0 \cdot 32^{1.5} = 362$ clauses in **3.32 ms** (102 collisions, $\mathbb{F}_2$ rank `31/32`, even-parity $1^n$ kernel, 2 candidates checked).

---

## 3. Method: Closed-Loop Affine-Hull Peeling & Tail-Hash RREF

Given a simple $k$-uniform (or biregular) hypergraph $G = ([n], E)$ with $|E| = m = \text{round}(c n)$ and planted balanced secret $x^* \in \{0,1\}^n$ ($\text{wt}(x^*) = \lfloor n/2 \rfloor$), each constraint enforces $P(x_{e_a}) = y_a$.

1. **Exact Subset Affine-Hull Peeling ($u \le u_{\max}$, $u_{\max} \in \{3, 4\}$):**  
   Modulo the current parity Union-Find forest, reduce clause $a$ to its $u$ distinct free roots. For $u \le u_{\max}$, evaluate all $2^u \le 16$ assignments to collect the surviving set $S_a = \{z \in \{0,1\}^u : f_a(z) = y_a\}$. Extract every non-empty mask $M \in \{1, \dots, 2^u - 1\}$ whose parity $\langle M, z \rangle$ is constant across $S_a$, maintaining a local pivot basis. Retire the clause only if $|S_a| = 2^{u - \text{rank}_{\text{local}}}$; otherwise keep it active (**partial peel**).  
   For $u > u_{\max}$, reject nonlinearity quickly via weight-2 probes, then run an exhaustive $2^u$ affinity check and emit a single equation if fully affine.

2. **Complete 2-Variable Alias Extraction via Non-Pivot Tail Hashing:**  
   Maintain $\mathbb{F}_2$ RREF with each row's highest set bit $p_r$ as pivot, fully back-substituting on every insert. Because $p_r$ appears in no other row, any sum of $t$ rows has Hamming weight at least $t$. Therefore:
   - Every unit pin ($x_j = c$) appears explicitly as a single weight-1 row.
   - Every 2-variable alias ($x_a \oplus x_b = c$) comes from either a single weight-2 row or **two rows sharing the exact same non-pivot tail** $\text{tail}_r = \text{mask}_r \oplus 2^{p_r}$.  
   Hashing non-unit rows by $\text{tail}_r$ extracts all 2-variable aliases in $O(1)$ amortized time and merges them in the parity Union-Find.

3. **Branching & Wrong-Branch Soundness Protocol:**  
   Select the unpinned root maximizing peeling pressure $\sum_{a \ni v} 2^{-(u_a - 1)}$. On every seed, the true branch must satisfy `rank == n`, `x_hat == x_star`, and 100% of all $m$ original equations. At early, mid, and late checkpoints ($0$, $\lfloor n/6 \rfloor$, $\lfloor n/3 \rfloor$), clone state, flip the guessed bit ($1 \oplus x^*_v$), and continue propagation/completion to verify zero undetected collisions (`FP = 0`).

---

## 4. Experimental Results

### 4.1 Paired $u \le 3$ vs $u \le 4$ Benchmark (`benchmarks/u3_vs_u4_results.json`)

Seeds `[11, 22, 33, 44, 55]`, identical hypergraphs and balanced secrets per seed, **160 paired runs, 0 wrong-branch false positives**.

| Predicate | $c$ | $n$ | $u \le 3$ | $u \le 4$ | $\Delta$ (`u4 - u3`) | W / L / T | `u=4` partial / ret per seed | ms (`u3`/`u4`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `P13_MM` | 1.1 | 200 | 0.4580 | 0.4520 | -0.0060 | 2 / 0 / 3 | 0.2 / 21.2 | 2418 / 2482 |
| `P13_MM` | 1.1 | 400 | 0.4510 | 0.4515 | +0.0005 | 3 / 1 / 1 | 0.0 / 49.2 | 7486 / 8156 |
| `P13_MM` | 2.0 | 200 | 0.4040 | 0.3990 | -0.0050 | 3 / 0 / 2 | 0.4 / 23.4 | 3599 / 3452 |
| `P13_MM` | 2.0 | 400 | 0.3865 | 0.3850 | -0.0015 | 2 / 2 / 1 | 0.6 / 56.0 | 13054 / 13651 |
| `P13_IS_Maj` | 1.1 | 200 | 0.4560 | 0.4530 | -0.0030 | 3 / 1 / 1 | 6.2 / 16.2 | 2161 / 2676 |
| `P13_IS_Maj` | 1.1 | 400 | 0.4500 | 0.4475 | -0.0025 | 2 / 2 / 1 | 13.6 / 33.2 | 7456 / 8433 |
| `P13_IS_Maj` | 2.0 | 200 | 0.3900 | 0.3870 | -0.0030 | 2 / 1 / 2 | 5.6 / 18.2 | 3146 / 3111 |
| `P13_IS_Maj` | 2.0 | 400 | 0.3835 | 0.3820 | -0.0015 | 3 / 2 / 0 | 13.8 / 40.0 | 9682 / 12612 |
| `XOR6_MAJ7` | 1.1 | 200 | 0.4590 | 0.4590 | +0.0000 | 0 / 0 / 5 | 0.0 / 20.2 | 4336 / 5006 |
| `XOR6_MAJ7` | 1.1 | 400 | 0.4520 | 0.4515 | -0.0005 | 1 / 0 / 4 | 0.4 / 41.0 | 12473 / 13056 |
| `XOR6_MAJ7` | 2.0 | 200 | 0.4010 | 0.4010 | +0.0000 | 0 / 0 / 5 | 0.0 / 18.8 | 4914 / 4945 |
| `XOR6_MAJ7` | 2.0 | 400 | 0.3985 | 0.3985 | +0.0000 | 0 / 0 / 5 | 0.0 / 42.0 | 11808 / 12229 |
| `P13_IS_Inv` | 1.1 | 200 | 0.4800 | 0.4660 | -0.0140 | 4 / 1 / 0 | 7.2 / 10.4 | 1305 / 1328 |
| `P13_IS_Inv` | 1.1 | 400 | 0.4645 | 0.4675 | +0.0030 | 1 / 4 / 0 | 15.2 / 22.8 | 4631 / 5064 |
| `P13_IS_Inv` | 2.0 | 200 | 0.4190 | 0.4130 | -0.0060 | 3 / 0 / 2 | 11.0 / 14.6 | 2116 / 2224 |
| `P13_IS_Inv` | 2.0 | 400 | 0.4165 | 0.4140 | -0.0025 | 3 / 1 / 1 | 19.4 / 28.6 | 7144 / 7677 |

**Per-predicate aggregates:**

- `P13_MM`: `c=1.1` **5/1/4** (avg `-0.0027`), `c=2.0` **5/2/3** (avg `-0.0033`).
- `P13_IS_Maj`: `c=1.1` **5/3/2** (avg `-0.0027`), `c=2.0` **5/3/2** (avg `-0.0023`).
- `XOR6_MAJ7`: `c=1.1` **1/0/9** (avg `-0.0003`), `c=2.0` **0/0/10** (avg `+0.0000`).
- `P13_IS_Inv`: `c=1.1` **5/5/0** (avg `-0.0055`), `c=2.0` **6/1/3** (avg `-0.0043`).

### 4.2 Extended $n = 100 \dots 600$ Scaling Check ($c = 2.0$)

An additional paired run across $n \in \{100, 200, 300, 400\}$ (5 seeds) and $n = 600$ (3 seeds) confirmed the exact same structural separation (184 paired runs, **0 false positives**):

- **`P13_IS_Inv`:** **16 W / 1 L / 6 T**; at $n = 600$, `0.4144 → 0.4011` (`-0.0133`); partial $u = 4$ hits grew linearly (`6.0 → 31.0` per seed).
- **`P13_IS_Maj`:** **16 W / 4 L / 3 T**; at $n = 600$, `0.3872 → 0.3750` (`-0.0122`); partial $u = 4$ hits grew linearly (`3.0 → 21.0` per seed).
- **`P13_MM`:** **11 W / 3 L / 9 T**; at $n = 600$, `0.3872 → 0.3811` (`-0.0061`); `0–1` partial hits per seed (gains come from codimension-$\ge 2$ retired affine slices).
- **`XOR6_MAJ7`:** **3 W / 1 L / 19 T**; at $n = 600$, `0.3983 → 0.3967` (`-0.0017`); `0` partial hits at every size.

**Key takeaway:** $u \le 4$ delivers a **small, real, structurally explained improvement** on Indirect-Sum and `P13_MM` predicates—driven by partial $u = 4$ affine relations scaling linearly with $n$—rather than breaking any $k = 13$ predicate outright. At sparse stretch ($c = 1.1$, $n = 400$), greedy pivot-order variance can mask or invert the single-cell mean (`P13_IS_Inv`: `+0.0030`, 1 W / 4 L).

---

## 5. Methodological Pitfalls & Bugs Caught During Verification

1. **Factor-of-2 error in `random_gpl_u1_u2`:** Our initial Poisson reference used `math.comb(k, 2)` instead of $k(k - 1)$ for the expected $u = 2$ degree per variable. Because the exact planted probability that a uniform random 2-variable subfunction pins a fixed variable $v$ is $0.25$ (verified exhaustively over all $4 \times 16 = 64$ pairs), using `math.comb(k, 2)` underestimated the peeling rate and overestimated the exponent by **+0.0566** at $k = 5$ (`0.1992 → 0.1426`) and **+0.0362** at $k = 13$ (`0.5755 → 0.5394`).
2. **Domain overflow in hypergeometric `sparse_deficit_isd`:** When $c \cdot q_{\text{lin}} \le 1.0$ (e.g., `P13_IS_Inv` at $c = 1.1 \dots 1.9$), returning `float("inf")` caused strict JSON (`allow_nan=False`) HTTP 500 crashes. Fixed to return `None` with explicit null handling in CLI and UI.
3. **Unbalanced `bfs_xl_raw` weighting:** Averaging $(\mu(P), \mu(1 \oplus P))$ 50/50 is exact only for balanced predicates; fixed to weight by true output frequency $p_1 \mu(P) + (1 - p_1)\mu(1 \oplus P)$.
4. **Local lifted syzygy loss:** Computing the exact rank of $\{x_i g\}$ on the complementary support reveals **7.7%–41.8% loss** across our $k = 13$ predicates, flagging when raw `BFS-XL` assumes overly optimistic equation independence (with explicit pigeonhole cap detection `syzygy_capped`).
5. **`1-WL` blindness on regular hypergraphs & mislabeled `expected_ov2`:** Standard 1-WL color refinement cannot distinguish vertices in regular hypergraphs; replaced with Individualize-and-Refine (`I&R`). Likewise, the closed-form pair-overlap formula measures **expected 4-cycles**, not pairs with overlap $\ge 2$.
6. **Missing $m \le \binom{n}{k}$ feasibility checks:** Small-$n$, high-stretch inputs (e.g., $n = 14, c = 8.0$ on $k = 13$) previously bypassed validation and triggered solver errors; now rejected cleanly on both main $n$ and `blind_n`.
7. **Automated security/correctness audit fixes:** Exact single `Host`/`Origin`/`Sec-Fetch-Site` enforcement (blocking `same-site` cross-port requests), `Transfer-Encoding`/nesting/deadline/connection caps, Feistel round-progression operator precedence, non-bijective 7/8-bit `LAT` zero-mask exclusion, and graceful half-close on early HTTP `413` responses.

---

## 6. Reproducibility & Verification

```powershell
cd cipherxray
python -m pip install -e ".[dev]"
python -m compileall -q cipherxray tests benchmarks
python -m pytest -q
python benchmarks/u3_vs_u4_benchmark.py
```

Verified status: **`CipherXRay` 34/34 tests passing** (unit + adversarial security regressions).

---

## 7. Related Work *(Placeholders — Verify Exact Citations Before Submission)*

- Goldreich (2000) — Candidate one-way functions based on expander graphs *(verify exact venue/year)*.
- Palash Sarkar, *arXiv:2510.01720* — Compact resilient Boolean functions (`P13_MM` baseline) *(verify exact title/version)*.
- Itai Dinur (2021) — Improved algorithms for solving polynomial systems over $\mathbb{F}_2$ *(verify exact citation)*.
- Bardet, Faugère, Salvy — Complexity of Gröbner basis computation for semi-regular systems *(verify exact citation)*.
- Carlet — Indirect Sum construction for resilient Boolean functions *(verify exact citation)*.

---

## 8. Limitations & Future Work

- Large-$n$ runs measure **oracle-guided** $g/n$; full blind DPLL verification was run only at small $n$ (e.g., $n = 20$: `P13_IS_Maj`, `1,544` nodes, `679.1×` vs $2^{20}$).
- Sample sizes are small (3–5 seeds per cell); variance-aware multi-seed runs ($s \ge 30$) are needed for tight confidence intervals at sparse stretch ($c = 1.1$).
- Natural next steps: evaluate **$u \le 5$** partial peeling, port the solver hot loop to Rust/C for $20\text{–}50\times$ higher throughput, and test non-uniform/low-expansion hypergraphs.
