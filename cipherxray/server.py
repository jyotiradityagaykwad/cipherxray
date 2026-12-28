"""Hardened local-only HTTP server (127.0.0.1) serving CipherXRay API & static workbench."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
from .solver import run_blind_dpll, run_closed_loop_experiment, run_p5_birthday_attack
from .spectral import analyze_predicate, analyze_sbox
from .validation import (
    MAX_BLIND_DPLL_N,
    MAX_BLIND_DPLL_NODES,
    MAX_BODY_BYTES,
    MAX_BODY_DEADLINE_SEC,
    MAX_CONCURRENT_JOBS,
    MAX_FEISTEL_ROUNDS,
    MAX_HTTP_CONNS,
    MAX_JOB_DEADLINE_SEC,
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
    require_bool,
    require_choice,
    require_dict,
    require_float,
    require_int,
    require_int_list,
    require_str,
)

WEB_ROOT = (Path(__file__).resolve().parent / "web").resolve()

STRICT_CSP = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self'; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'none'"
)

_STATIC_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}

_POST_ROUTES = frozenset({
    "/api/xray",
    "/api/solve",
    "/api/birthday",
    "/api/sbox",
    "/api/diffusion",
    "/api/zeta",
    "/api/latcode",
    "/api/otpaudit",
})

_GET_ROUTES = frozenset({"/api/health", "/api/presets", "/api/overview"})

_PREDICATE_CACHE = build_builtin_predicates()
_OVERVIEW_CACHE: dict[str, Any] | None = None
_OVERVIEW_LOCK = threading.Lock()
_JOB_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)


def _compute_overview() -> dict[str, Any]:
    global _OVERVIEW_CACHE
    with _OVERVIEW_LOCK:
        if _OVERVIEW_CACHE is not None:
            return _OVERVIEW_CACHE
        rows = []
        for name in ("P5", "XM5", "XOR6_MAJ7", "P13_MM", "P13_IS_Maj", "P13_IS_Inv"):
            info = _PREDICATE_CACHE[name]
            spec = analyze_predicate(info["tt"], info["k"])
            est = compute_all_estimators(info["tt"], spec, 2.0, info["gates"], n_finite=200)
            # Fast n=100 single-seed live closed-loop snapshot so Overview loads in <1s
            cl = run_closed_loop_experiment(
                info["tt"], info["k"], n=100, c=2.0, seeds=[11], split=info["split"], max_u_peel=3
            )
            e_nat = min(cl["g_over_n_mean"], est["e_analytical_best"])
            rows.append(
                {
                    "name": name,
                    "label": info["label"],
                    "notes": info["notes"],
                    "k": spec["k"],
                    "gates": info["gates"],
                    "resilience": spec["resilience"],
                    "degree": spec["degree"],
                    "ai": spec["ai"],
                    "mu_ann": spec["mu_ann_p"],
                    "mu_ann_p": spec["mu_ann_p"],
                    "mu_ann_not_p": spec["mu_ann_not_p"],
                    "syzygy_loss": spec["syzygy_loss"],
                    "eps_max": spec["eps_max"],
                    "ms_dumer": est["ms_dumer"],
                    "dinur_mq": est["dinur_mq"],
                    "bfs_xl_raw": est["bfs_xl_raw"],
                    "closed_loop_n100": cl["g_over_n_mean"],
                    "grover": est["post_quantum"]["grover_on_analytical"],
                    "e_3sat": round(e_nat / (1.0 + 2.0 * info["gates"]), 5),
                }
            )
        _OVERVIEW_CACHE = {"version": __version__, "stretch_c": 2.0, "snapshot_n": 100, "predicates": rows}
        return _OVERVIEW_CACHE


def _resolve_predicate_payload(data: dict[str, Any]) -> dict[str, Any]:
    mode = require_choice(data.get("mode", "preset"), "mode", frozenset({"preset", "expr", "tt"}))
    gates_override = data.get("gates")
    gates_val = None
    if gates_override is not None:
        gates_val = require_int(gates_override, "gates", 1, 2000)

    if mode == "preset":
        name = require_str(data.get("name", "P13_IS_Maj"), "name", 1, 40)
        if name not in _PREDICATE_CACHE:
            raise ValidationError("Unknown predicate preset")
        info = dict(_PREDICATE_CACHE[name])
        if gates_val is not None:
            info["gates"] = gates_val
        return info
    if mode == "expr":
        expr = require_str(data.get("expr", ""), "expr", 1, 512)
        info = parse_boolean_expression(expr)
        if gates_val is not None:
            info["gates"] = gates_val
        return info
    bitstr = require_str(data.get("tt", ""), "tt", 4, 16384)
    return parse_truth_table_string(bitstr, gates=gates_val)


class CipherXRayHandler(BaseHTTPRequestHandler):
    server_version = "CipherXRay"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 15

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy default stdout logs
        return

    def _allowed_hosts(self) -> set[str]:
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        return hosts

    def _check_host_and_origin(self) -> bool:
        host_headers = self.headers.get_all("Host") or []
        if len(host_headers) != 1:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Single Host header required"})
            return False
        host = host_headers[0].strip().lower()
        if host not in self._allowed_hosts():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
            return False

        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-site or cross-port fetch blocked"})
            return False

        origin_headers = self.headers.get_all("Origin") or []
        if len(origin_headers) > 1:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Multiple Origin headers blocked"})
            return False
        if len(origin_headers) == 1:
            origin = origin_headers[0]
            try:
                parsed = urlparse(origin)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed Origin header"})
                return False
            allowed_origins = {f"http://{h}" for h in self._allowed_hosts()}
            if (
                origin != origin.strip()
                or parsed.path != ""
                or parsed.params != ""
                or parsed.query != ""
                or parsed.fragment != ""
                or origin.lower() not in allowed_origins
            ):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request blocked"})
                return False
        return True

    def _apply_security_headers(self) -> None:
        self.send_header("Content-Security-Policy", STRICT_CSP)
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")

    def _send_bytes(self, status: int, body: bytes, content_type: str, head_only: bool = False) -> None:
        self.send_response(status)
        self._apply_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)
        self.wfile.flush()
        # Graceful half-close avoids Windows TCP RST dropping early 413/400 responses
        # before the client finishes sending an oversized request body.
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def _send_json(self, status: int, payload: dict[str, Any], head_only: bool = False) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", head_only=head_only)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        try:
            msg = message or HTTPStatus(code).phrase
        except ValueError:
            msg = "Request error"
        self._send_json(code, {"error": msg})

    def _read_json_body(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValidationError("Transfer-Encoding is not supported")
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise ValidationError("Content-Type must be application/json")
        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) != 1:
            raise ValidationError("Single Content-Length header required")
        cl_raw = cl_headers[0].strip()
        if not cl_raw or not cl_raw.isascii() or not cl_raw.isdigit():
            raise ValidationError("Valid Content-Length required")
        cl = int(cl_raw)
        if cl == 0:
            raise ValidationError("Empty request body")
        if cl > MAX_BODY_BYTES:
            raise _PayloadTooLargeError(f"Request body must be in [1, {MAX_BODY_BYTES}] bytes")

        deadline = time.monotonic() + MAX_BODY_DEADLINE_SEC
        old_timeout = self.connection.gettimeout()
        chunks: list[bytes] = []
        remaining_bytes = cl
        try:
            while remaining_bytes > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise ValidationError("Request body read timed out")
                self.connection.settimeout(min(5.0, left))
                chunk = self.rfile.read1(min(16384, remaining_bytes))
                if not chunk:
                    raise ValidationError("Truncated request body")
                chunks.append(chunk)
                remaining_bytes -= len(chunk)
        except socket.timeout as exc:
            raise ValidationError("Request body read timed out") from exc
        finally:
            try:
                self.connection.settimeout(old_timeout)
            except OSError:
                pass

        raw = b"".join(chunks)
        try:
            parsed = json.loads(
                raw.decode("utf-8"),
                parse_constant=lambda x: (_ for _ in ()).throw(ValidationError("NaN/Inf rejected")),
            )
        except ValidationError:
            raise
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise ValidationError("Malformed JSON payload") from exc
        return require_dict(parsed)

    def _safe_path(self) -> str | None:
        try:
            return urlparse(self.path).path
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed URL"})
            return None

    def do_HEAD(self) -> None:
        if not self._check_host_and_origin():
            return
        path = self._safe_path()
        if path is None:
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__}, head_only=True)
            return
        if path in _GET_ROUTES:
            self._send_json(HTTPStatus.OK, {}, head_only=True)
            return
        if path in _POST_ROUTES:
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"}, head_only=True)
            return
        if path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "API endpoint not found"}, head_only=True)
            return
        self._serve_static(path, head_only=True)

    def do_GET(self) -> None:
        if not self._check_host_and_origin():
            return
        path = self._safe_path()
        if path is None:
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__})
            return
        if path == "/api/presets":
            preds = [
                {
                    "name": k,
                    "label": v["label"],
                    "k": v["k"],
                    "gates": v["gates"],
                    "notes": v["notes"],
                }
                for k, v in _PREDICATE_CACHE.items()
            ]
            sboxes = [
                {"name": k, "bits": v["bits"], "notes": v["notes"]}
                for k, v in BUILTIN_SBOXES.items()
            ]
            self._send_json(HTTPStatus.OK, {"predicates": preds, "sboxes": sboxes})
            return
        if path == "/api/overview":
            if not _JOB_SEMAPHORE.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Server busy; retry shortly"})
                return
            try:
                self._send_json(HTTPStatus.OK, _compute_overview())
            finally:
                _JOB_SEMAPHORE.release()
            return
        if path in _POST_ROUTES:
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed for this API route"})
            return
        if path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "API endpoint not found"})
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        if not self._check_host_and_origin():
            return
        path = self._safe_path()
        if path is None:
            return
        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "POST only allowed on /api/*"})
            return
        if path in _GET_ROUTES:
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed for this API route"})
            return
        if path not in _POST_ROUTES:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "API endpoint not found"})
            return
        try:
            data = self._read_json_body()
        except _PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            return
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if not _JOB_SEMAPHORE.acquire(blocking=False):
            self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Concurrent job cap reached"})
            return
        job_deadline = time.monotonic() + MAX_JOB_DEADLINE_SEC
        try:
            if path == "/api/xray":
                require_dict(data, frozenset({"mode", "name", "expr", "tt", "gates", "stretch"}))
                info = _resolve_predicate_payload(data)
                c = require_float(data.get("stretch", 2.0), "stretch", MIN_STRETCH_C, MAX_STRETCH_C)
                spec = analyze_predicate(info["tt"], info["k"])
                est = compute_all_estimators(info["tt"], spec, c, info["gates"])
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "predicate": info["name"],
                        "label": info["label"],
                        "gates": info["gates"],
                        "notes": info["notes"],
                        "spectral": spec,
                        "estimators": est,
                    },
                )
                return

            if path == "/api/solve":
                require_dict(
                    data,
                    frozenset({"mode", "name", "expr", "tt", "gates", "n", "stretch", "max_u", "seeds", "use_tail_hash", "greedy", "blind_n", "compare_u3_u4"}),
                )
                info = _resolve_predicate_payload(data)
                n = require_int(data.get("n", 100), "n", MIN_SOLVER_N, MAX_SOLVER_N)
                c = require_float(data.get("stretch", 2.0), "stretch", MIN_STRETCH_C, MAX_STRETCH_C)
                if info["k"] >= n:
                    raise ValidationError(f"n ({n}) must be strictly greater than predicate arity k ({info['k']})")
                m_val = int(round(c * n))
                if m_val > MAX_SOLVER_M:
                    raise ValidationError(f"Total clauses m=c*n exceeds cap ({MAX_SOLVER_M})")
                max_simple = math.comb(n, info["k"])
                if m_val > max_simple:
                    raise ValidationError(f"Clauses m={m_val} exceed maximum simple {info['k']}-edges C({n},{info['k']})={max_simple}")
                max_u = require_int(data.get("max_u", 3), "max_u", 1, 4)
                use_tail = require_bool(data.get("use_tail_hash", True), "use_tail_hash")
                greedy = require_bool(data.get("greedy", True), "greedy")
                seeds_raw = data.get("seeds", [11, 22])
                seeds = require_int_list(seeds_raw, "seeds", 1, MAX_SOLVER_SEEDS, 0, 1_000_000)
                compare = require_bool(data.get("compare_u3_u4", False), "compare_u3_u4")

                bn = 0
                if "blind_n" in data and data["blind_n"] is not None:
                    bn = require_int(data["blind_n"], "blind_n", 0, MAX_BLIND_DPLL_N)
                    if bn != 0 and bn <= info["k"]:
                        raise ValidationError(f"blind_n must be 0 or in [{info['k'] + 1}, {MAX_BLIND_DPLL_N}]")
                    if bn != 0:
                        b_m = int(round(c * bn))
                        b_max = math.comb(bn, info["k"])
                        if b_m > b_max:
                            raise ValidationError(
                                f"Blind DPLL clauses m={b_m} exceed maximum simple {info['k']}-edges C({bn},{info['k']})={b_max}"
                            )

                res = run_closed_loop_experiment(
                    info["tt"], info["k"], n, c, seeds,
                    split=info["split"], max_u_peel=max_u,
                    use_tail_hash=use_tail, greedy=greedy,
                    deadline=job_deadline,
                )
                out: dict[str, Any] = {"predicate": info["name"], "closed_loop": res}
                if compare:
                    res_u4 = run_closed_loop_experiment(
                        info["tt"], info["k"], min(n, 200), c, seeds[:2],
                        split=info["split"], max_u_peel=4,
                        use_tail_hash=use_tail, greedy=greedy,
                        deadline=job_deadline,
                    )
                    res_u3 = run_closed_loop_experiment(
                        info["tt"], info["k"], min(n, 200), c, seeds[:2],
                        split=info["split"], max_u_peel=3,
                        use_tail_hash=use_tail, greedy=greedy,
                        deadline=job_deadline,
                    )
                    out["u3_vs_u4"] = {"u3": res_u3, "u4": res_u4}

                if bn > 0:
                    out["blind_dpll"] = run_blind_dpll(
                        info["tt"], info["k"], bn, c,
                        seed=seeds[0], split=info["split"],
                        max_u_peel=max_u, max_nodes=MAX_BLIND_DPLL_NODES,
                        deadline=job_deadline,
                    )
                self._send_json(HTTPStatus.OK, out)
                return

            if path == "/api/birthday":
                require_dict(data, frozenset({"n", "coeff", "seed"}))
                n = require_int(data.get("n", 32), "n", 12, 64)
                coeff = require_float(data.get("coeff", 2.0), "coeff", 1.2, 4.0)
                seed = require_int(data.get("seed", 314), "seed", 0, 1_000_000)
                self._send_json(HTTPStatus.OK, run_p5_birthday_attack(n=n, coeff=coeff, seed=seed))
                return

            if path == "/api/sbox":
                require_dict(data, frozenset({"name", "bits", "table"}))
                if "table" in data:
                    bits = require_int(data.get("bits", 4), "bits", 4, 8)
                    size = 1 << bits
                    table = require_int_list(data["table"], "table", size, size, 0, size - 1)
                    out = {"name": "CUSTOM_SBOX", "notes": "User-supplied S-box lookup table.", **analyze_sbox(table, bits)}
                else:
                    name = require_str(data.get("name", "PRESENT"), "name", 1, 32)
                    if name not in BUILTIN_SBOXES:
                        raise ValidationError("Unknown S-box preset")
                    sb = BUILTIN_SBOXES[name]
                    out = {"name": name, "notes": sb["notes"], **analyze_sbox(sb["table"], sb["bits"])}
                self._send_json(HTTPStatus.OK, out)
                return

            if path == "/api/diffusion":
                require_dict(data, frozenset({"rounds", "stride", "xor_shift", "seed"}))
                rounds = require_int(data.get("rounds", 5), "rounds", MIN_FEISTEL_ROUNDS, MAX_FEISTEL_ROUNDS)
                stride = require_int(data.get("stride", 2), "stride", 1, 5)
                xor_shift = require_int(data.get("xor_shift", 3), "xor_shift", 1, 5)
                seed = require_int(data.get("seed", 42), "seed", 0, 1_000_000)
                self._send_json(HTTPStatus.OK, feistel_stride_audit(rounds, stride, xor_shift, seed))
                return

            if path == "/api/zeta":
                require_dict(data, frozenset({"k", "seed"}))
                k = require_int(data.get("k", 12), "k", MIN_ZETA_K, MAX_ZETA_K)
                seed = require_int(data.get("seed", 1337), "seed", 0, 1_000_000)
                self._send_json(HTTPStatus.OK, benchmark_zeta_sos(k, seed))
                return

            if path == "/api/latcode":
                require_dict(data, frozenset({"n", "bits", "k_dim", "n_code", "seed"}))
                n = require_int(data.get("n", 8), "n", MIN_SUBSET_N, MAX_SUBSET_N)
                bits = require_int(data.get("bits", 40), "bits", 16, 80)
                k_dim = require_int(data.get("k_dim", 6), "k_dim", 3, 8)
                n_code = require_int(data.get("n_code", 30), "n_code", 12, 48)
                seed = require_int(data.get("seed", 2026), "seed", 0, 1_000_000)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "schur_square_rs": run_schur_square_demo(k_dim=k_dim, n_code=n_code, seed=seed),
                        "cjloss_lll": run_cjloss_lll_audit(n=n, bits=bits, seed=seed, deadline=job_deadline),
                    },
                )
                return

            if path == "/api/otpaudit":
                require_dict(data, frozenset({"samples"}))
                samples = require_int(data.get("samples", 64), "samples", 16, 200)
                self._send_json(HTTPStatus.OK, run_defensive_otp_audit(samples=samples))
                return
        except TimeoutError:
            self._send_json(HTTPStatus.GATEWAY_TIMEOUT, {"error": "Computation exceeded time budget"})
        except _PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception:
            # Never leak internal tracebacks or filesystem paths to clients
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal computation error"})
        finally:
            _JOB_SEMAPHORE.release()

    def do_OPTIONS(self) -> None:
        if not self._check_host_and_origin():
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})

    def do_PUT(self) -> None:
        if not self._check_host_and_origin():
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})

    def do_DELETE(self) -> None:
        if not self._check_host_and_origin():
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})

    def do_PATCH(self) -> None:
        if not self._check_host_and_origin():
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})

    def _serve_static(self, raw_path: str, head_only: bool = False) -> None:
        if "\x00" in raw_path or "\\" in raw_path or ".." in raw_path:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path"}, head_only=head_only)
            return
        rel = "index.html" if raw_path in ("/", "") else raw_path.lstrip("/")
        if rel not in ("index.html", "styles.css", "app.js"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"}, head_only=head_only)
            return
        candidate = WEB_ROOT / rel
        if candidate.is_symlink() or not candidate.exists():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"}, head_only=head_only)
            return
        resolved = candidate.resolve()
        if resolved.parent != WEB_ROOT or not resolved.is_file():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"}, head_only=head_only)
            return
        ctype = _STATIC_MIME.get(resolved.suffix.lower(), "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, resolved.read_bytes(), ctype, head_only=head_only)


class _PayloadTooLargeError(ValueError):
    pass


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]):
        super().__init__(server_address, handler_cls)
        self._conn_sem = threading.BoundedSemaphore(MAX_HTTP_CONNS)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


def create_server(host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Refusing to bind outside loopback (127.0.0.1/localhost)")
    return _BoundedThreadingHTTPServer((host, port), CipherXRayHandler)


def serve_app(host: str = "127.0.0.1", port: int = 8787) -> None:
    srv = create_server(host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"CipherXRay workbench listening at http://{host}:{actual_port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
