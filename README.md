# CipherXRay

**Defensive cryptanalysis, S-box/diffusion auditing, and algebraic constraint-solver workbench.**

CipherXRay is a local-only Python + NumPy research tool (zero npm/CDN bloat, strict CSP) that stress-tests custom Boolean predicates, S-boxes, cipher round wiring, algebraic codes, low-density Subset-Sum lattices, and 2FA/OTP designs against known mathematical shortcuts — with a visual dashboard, scriptable CLI, and 34 automated tests (including adversarial security regressions).

![CipherXRay Command Deck](docs/screenshots/overview.png)

| Predicate X-Ray (`P13_IS_Maj`) | SolverCore Lab (`u <= 3` vs `u <= 4`) |
| --- | --- |
| ![Predicate X-Ray](docs/screenshots/xray.png) | ![SolverCore Lab u<=3 vs u<=4](docs/screenshots/solver-compare.png) |

## What Each Module Does (20-Second Tour)

| Module | What It Checks | Why It Matters |
| --- | --- | --- |
| **Command Deck** | Side-by-side matrix of 6 built-in predicates (`P5` → `P13_IS_Inv`) | Instant overview of spectral, algebraic, and live solver exponents |
| **Predicate X-Ray** | Exact ANF, Walsh–Hadamard, resilience, `AI`, `μ_ann`, lifted syzygy loss, `Schur-Square`, `MS-Dumer` (max single-mask bias), `Sparse-ISD`, `Dinur MQ`, `BFS-XL`, `p=0.1..0.9` weight sweep | Flags weak linear shadows, sparse-secret collapse, and optimistic `BFS-XL` estimates |
| **SolverCore Lab** | Closed-loop `u <= 4` subset affine-hull peeling, tail-hash `GF(2)` RREF, wrong-branch soundness checks, blind `DPLL`, `P5` `O(n³)` birthday demo, `I&R` / `4-cycle` expander audit | Measures actual algebraic peeling power beyond static asymptotic estimates |
| **S-Box & Diffusion** | `DDT`/`LAT` heatmaps, bijectivity, rotation symmetry, and 12-bit Feistel `gcd(stride, w)` seam radar | Catches predictable lookup tables and wiring seams that split rings into isolated islands |
| **Zeta / Codes / LLL** | Williams Fast `Zeta/SOS` (`O(k·2^k)`), `Schur-Square` scrambled Reed–Solomon detector (`GF(257)`), exact rational `CJLOSS LLL` Subset-Sum audit | Demonstrates fast subset transforms and hidden algebraic/lattice weaknesses |
| **Blue-Team 2FA Audit** | Offline `RFC 6238` `HMAC-SHA256` compliance test vs weak `deg-1`/`deg-2` custom OTP toys (ephemeral CSPRNG secrets) | Shows why homemade OTPs break algebraically while standard HMAC-SHA256 + replay checks hold |

## Verified `u <= 3` vs `u <= 4` Benchmark (`k = 13`)

Paired comparison across **identical hypergraphs and balanced secrets** (`seeds = [11, 22, 33, 44, 55]`, `n ∈ {200, 400}`, `c ∈ {1.1, 2.0}`, **0 wrong-branch false positives** across all 160 runs). Full data and script:
- [benchmarks/u3_vs_u4_results.md](benchmarks/u3_vs_u4_results.md)
- [benchmarks/u3_vs_u4_results.json](benchmarks/u3_vs_u4_results.json)
- Reproduce: `python benchmarks/u3_vs_u4_benchmark.py`

| Predicate | `c = 1.1` W/L/T (avg Δ `g/n`) | `c = 2.0` W/L/T (avg Δ `g/n`) | Key Finding |
| --- | :---: | :---: | --- |
| `P13_MM` | 5/1/4 (`-0.0027`) | 5/2/3 (`-0.0033`) | Small gain from codim-≥2 retired `u=4` slices (`0–0.6` partial/seed) |
| `P13_IS_Maj` | 5/3/2 (`-0.0027`) | 5/3/2 (`-0.0023`) | Consistent small edge; partial `u=4` peels scale with `n` (`5.6 → 13.8`/seed) |
| `XOR6_MAJ7` | 1/0/9 (`-0.0003`) | 0/0/10 (`+0.0000`) | Effectively flat (`0` partial `u=4` hits at `c = 2.0`) |
| `P13_IS_Inv` | 5/5/0 (`-0.0055`) | 6/1/3 (`-0.0043`) | Biggest gain at `n = 200`, mixed at sparse `c = 1.1, n = 400` (`+0.0030` noise) |

*Honest interpretation:* `u <= 4` peeling delivers a **small, real edge** (`~0.002–0.006 g/n` average, not a dramatic collapse) on Indirect-Sum and `P13_MM` predicates and almost zero effect on `XOR6_MAJ7`. Values are oracle-guided closed-loop branching rates `g/n`, not blind-DPLL proofs at `n = 400` or asymptotic theorems.

## Install & Run

```powershell
cd C:\reaserch\cipherxray
python -m pip install -e ".[dev]"

# Launch local interactive web workbench (127.0.0.1 only, strict CSP)
python -m cipherxray serve --port 8787
```

### CLI Commands

```powershell
python -m cipherxray audit P13_IS_Maj --stretch 2.0
python -m cipherxray audit "x1 ^ x2 ^ MAJ(x3, x4, x5)" --stretch 2.0 --json
python -m cipherxray solve P13_IS_Maj --n 120 --max-u 3 --blind-n 24 --json
python -m cipherxray solve P5 --birthday
python -m cipherxray sbox PRESENT --json
python -m cipherxray diffusion --rounds 5 --stride 2 --xor-shift 3
python -m cipherxray zeta --k 12
python -m cipherxray latcode --n 8 --bits 48
python -m cipherxray otpaudit
```

## Built-in Verified Predicates

- `P5` (`k=5`, 4 gates): classic Goldreich baseline (`n^1.5` birthday `O(n^3)`).
- `XM5` (`k=5`, 6 gates): `XOR2-MAJ3` (`AI=2`, 3 quadratic annihilators).
- `XOR6_MAJ7` (`k=13`, 22 gates): `(12, 14)`-biregular expander baseline.
- `P13_MM` (`k=13`, 25 gates): Palash Sarkar Eq. 5 (`arXiv:2510.01720`).
- `P13_IS_Maj` (`k=13`, 50 exact gates): Indirect Sum twisted-majority (`res=3, deg=7, AI=5`).
- `P13_IS_Inv` (`k=13`, ~95 gates): Indirect Sum AES-inverse (`res=2, deg=10, eps=0.03125, AI=5`; exposes `y*w=1` under Tseitin compilation).

## Security & Scope Notes

- **Automated audit disclaimer:** Security properties and fixes were verified via automated AI-assisted source-code audits and regression tests — not formal complexity proofs (`P != NP`), cryptographic certifications, or independent external human penetration tests.
- **Out of scope:** Full-round `AES-256`, `SHA-256`, `ChaCha20`, `RSA`, `ECC`, `Argon2`, live network targets, credential attacks, and L3/L4 OS/network defenses (DDoS, firewalls, IDS).
- **Local-only server:** Binds strictly to `127.0.0.1`/`localhost` with single-header `Host`/`Origin` and `Sec-Fetch-Site` (`same-origin`/`none` only) enforcement, strict CSP (`script-src 'self'`, `img-src 'self'`, `object-src 'none'`), `Permissions-Policy`, `128 KiB` body cap, monotonic body/job deadlines, connection/concurrency semaphores, safe zero-`eval` recursive-descent formula parser, and DOM-safe UI (`textContent` / SVG DOM only).
- **Solver & LLL safety caps:** Closed-loop `u <= 4` peeling, blind DPLL, and exact rational `CJLOSS LLL` honor hard node/iteration caps and optional monotonic wall-clock deadlines.
- **Ephemeral CSPRNG secrets:** The defensive 2FA compliance test generates fresh secrets per run via `secrets.token_bytes`.

## Testing

```powershell
python -m compileall -q cipherxray tests benchmarks
python -m pytest
```
