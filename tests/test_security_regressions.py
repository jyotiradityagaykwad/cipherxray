"""Adversarial security regression tests (parser, validation, HTTP/CSP/CSWSH, DoS caps, XSS)."""

import http.client
import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from cipherxray import cli
from cipherxray.diffusion import feistel_stride_audit, run_cjloss_lll_audit, run_defensive_otp_audit, run_schur_square_demo
from cipherxray.hypergraph import generate_regular_hypergraph
from cipherxray.predicates import build_builtin_predicates, parse_boolean_expression, parse_truth_table_string
from cipherxray.server import create_server
from cipherxray.solver import ClosedLoopSolver, run_blind_dpll, run_closed_loop_experiment
from cipherxray.spectral import analyze_predicate, analyze_sbox
from cipherxray.validation import (
    MAX_BODY_BYTES,
    ValidationError,
    reject_forbidden_keys,
    require_bool,
    require_choice,
    require_float,
    require_int,
    sanitize_csv_cell,
)


@pytest.fixture(scope="module")
def live_server():
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield port
    srv.shutdown()
    srv.server_close()


def _req(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    hdr_map = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdr_map, raw


def test_parser_blocks_code_injection_and_dos():
    payloads = [
        "__import__('os').system('id')",
        "eval('1+1')",
        "open('/etc/passwd')",
        "x1 + x2",
        "x14 ^ x1",
        "x0 ^ x1",
        "x1\x00^x2",
        "(" * 40 + "x1" + ")" * 40,
        "x1 ^ " * 200 + "x2",
        "UNKNOWN(x1, x2)",
        "MAJ(x1, x2)",  # even arity rejected
        "MAJ(x1, x2, x3, x4)",
        "NOT(x1, x2)",
    ]
    for p in payloads:
        with pytest.raises(ValidationError):
            parse_boolean_expression(p)


def test_truth_table_rejects_bad_lengths_and_chars():
    for bad in ["", "010", "0120", "01" * 10000, "0001\x00"]:
        with pytest.raises(ValidationError):
            parse_truth_table_string(bad)


def test_validators_reject_bool_nan_inf_and_prototype_keys():
    with pytest.raises(ValidationError):
        require_int(True, "n", 1, 10)
    with pytest.raises(ValidationError):
        require_int(1.5, "n", 1, 10)
    with pytest.raises(ValidationError):
        require_float(float("nan"), "c", 1.0, 4.0)
    with pytest.raises(ValidationError):
        require_float(float("inf"), "c", 1.0, 4.0)
    with pytest.raises(ValidationError):
        require_bool(1, "flag")
    for key in ("__proto__", "constructor", "prototype", "__class__"):
        with pytest.raises(ValidationError):
            reject_forbidden_keys({key: {"polluted": True}})


def test_csv_formula_neutralization():
    assert sanitize_csv_cell("=CMD|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("+1+1").startswith("'")
    assert sanitize_csv_cell("@SUM(A1)").startswith("'")
    assert sanitize_csv_cell("safe_value") == "safe_value"


def test_server_refuses_non_loopback_bind():
    with pytest.raises(ValueError):
        create_server(host="0.0.0.0", port=0)


def test_security_headers_and_csp_present(live_server):
    status, hdrs, body = _req(live_server, "GET", "/")
    assert status == 200
    assert b"CipherXRay" in body
    csp = hdrs.get("content-security-policy", "")
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "unsafe-inline" not in csp
    assert "unsafe-eval" not in csp
    assert hdrs.get("x-content-type-options") == "nosniff"
    assert hdrs.get("x-frame-options") == "DENY"
    assert hdrs.get("cache-control") == "no-store"


def test_cswsh_host_and_origin_enforcement(live_server):
    st_host, _, _ = _req(live_server, "GET", "/api/health", headers={"Host": "evil.attacker.example"})
    assert st_host == 403
    st_org, _, _ = _req(live_server, "POST", "/api/zeta", body=b'{"k":8,"seed":1}', headers={"Origin": "https://evil.example"})
    assert st_org == 403


def test_http_method_restrictions_and_path_traversal(live_server):
    st_put, _, _ = _req(live_server, "PUT", "/api/zeta", body=b'{"k":8}')
    assert st_put == 405
    st_del, _, _ = _req(live_server, "DELETE", "/api/health")
    assert st_del == 405
    st_post_static, _, _ = _req(live_server, "POST", "/index.html", body=b'{}')
    assert st_post_static == 405
    st_get_api, _, _ = _req(live_server, "GET", "/api/zeta")
    assert st_get_api == 405
    for bad_path in ["/../pyproject.toml", "/..%2fpyproject.toml", "/%2e%2e/pyproject.toml", "/..\\pyproject.toml", "/app.py"]:
        st, _, _ = _req(live_server, "GET", bad_path)
        assert st in (400, 404)


def test_body_size_cap_nan_proto_and_bounds(live_server):
    oversized = b'{"x":"' + b"A" * (MAX_BODY_BYTES + 10) + b'"}'
    st_big, _, _ = _req(live_server, "POST", "/api/xray", body=oversized)
    assert st_big == 413

    st_nan, _, _ = _req(live_server, "POST", "/api/xray", body=b'{"mode":"preset","name":"P5","stretch":NaN}')
    assert st_nan == 400

    st_proto, _, _ = _req(live_server, "POST", "/api/xray", body=b'{"mode":"preset","__proto__":{"a":1}}')
    assert st_proto == 400

    st_bool, _, _ = _req(live_server, "POST", "/api/solve", body=b'{"mode":"preset","name":"P5","n":true}')
    assert st_bool == 400

    st_dos, _, _ = _req(live_server, "POST", "/api/solve", body=b'{"mode":"preset","name":"P5","n":99999}')
    assert st_dos == 400

    st_ctype, _, _ = _req(live_server, "POST", "/api/zeta", body=b'{"k":8}', headers={"Content-Type": "text/plain"})
    assert st_ctype == 400

    st_ok, _, raw = _req(live_server, "POST", "/api/xray", body=json.dumps({"mode": "expr", "expr": "x1^x2^x3^(x4&x5)", "stretch": 2.0}).encode())
    assert st_ok == 200
    assert json.loads(raw)["spectral"]["ai"] == 2

    # Ensure zero stack trace leakage on bad JSON
    st_bad, _, raw_bad = _req(live_server, "POST", "/api/xray", body=b"{not json")
    assert st_bad == 400
    assert b"Traceback" not in raw_bad


def test_frontend_static_xss_and_csp_hygiene():
    web = Path(__file__).resolve().parent.parent / "cipherxray" / "web"
    js = (web / "app.js").read_text(encoding="utf-8")
    html = (web / "index.html").read_text(encoding="utf-8")

    for forbidden in ("innerHTML", "outerHTML", "document.write", "eval(", "new Function", "insertAdjacentHTML"):
        assert forbidden not in js, f"Unsafe DOM sink found in app.js: {forbidden}"
    assert "onclick=" not in html.lower()
    assert "onerror=" not in html.lower()
    assert "http://" not in html.lower() and "https://" not in html.lower()
    assert "URL.revokeObjectURL" in js
    assert "application/octet-stream" in js


def _raw_http_status(port: int, payload: bytes) -> tuple[int, str]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
    text = data.decode("latin-1", errors="replace")
    first_line = text.splitlines()[0] if text else ""
    parts = first_line.split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return code, text


def test_p13_is_inv_low_stretch_no_500_and_null_sparse_isd(live_server):
    body = json.dumps({"mode": "preset", "name": "P13_IS_Inv", "stretch": 1.1}).encode()
    st, _, raw = _req(live_server, "POST", "/api/xray", body=body)
    assert st == 200
    payload = json.loads(raw)
    assert payload["estimators"]["sparse_isd"]["asym"] is None
    assert payload["estimators"]["sparse_isd"]["with_sparse_deficit"] is None


def test_extended_validator_and_csv_regressions():
    with pytest.raises(ValidationError):
        require_float(10 ** 400, "big", 0.0, 1e100)
    with pytest.raises(ValidationError):
        require_choice([], "mode", frozenset({1, "a"}))
    with pytest.raises(ValidationError):
        require_choice(1.0, "mode", frozenset({1, "a"}))
    with pytest.raises(ValidationError):
        require_choice(True, "mode", frozenset({1, "a"}))
    for key in ("__globals__", "__init__", "__subclasses__"):
        with pytest.raises(ValidationError):
            reject_forbidden_keys({key: 1})
    assert sanitize_csv_cell("  =CMD()").startswith("'")
    assert sanitize_csv_cell("\v+1").startswith("'")
    assert sanitize_csv_cell("\f-1").startswith("'")
    assert sanitize_csv_cell("|cmd").startswith("'")


def test_truth_table_gates_and_spectral_edge_cases():
    for bad_gates in (-1, 0, True, 1.5, 2001):
        with pytest.raises(ValidationError):
            parse_truth_table_string("0110", gates=bad_gates)

    ones = np.ones(16, dtype=np.uint8)
    s_const = analyze_predicate(ones, 4)
    assert s_const["is_constant"] is True
    assert s_const["mu_ann_p"] == 0
    assert s_const["mu_ann_not_p"] == 1
    assert s_const["ai"] == 0

    # MAJ_5 on k=5 has AI=3, mu=10, |supp_comp|=16 -> denom=50 > 16 triggers syzygy_capped without false warning
    maj5_tt = np.array([1 if bin(i).count("1") >= 3 else 0 for i in range(32)], dtype=np.uint8)
    s_cap = analyze_predicate(maj5_tt, 5)
    assert s_cap["ai"] == 3
    assert s_cap["mu_ann_p"] == 10
    assert s_cap["syzygy_capped"] is True
    assert s_cap["syzygy_warning"] is False

    # 7-bit constant-zero S-box: LAT max must exclude in_mask == 0 row (gives 0, not 64)
    s_zero = analyze_sbox([0] * 128, 7)
    assert s_zero["lat_max"] == 0
    assert s_zero["bijective"] is False


def test_hypergraph_diffusion_and_solver_boundary_guards():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        generate_regular_hypergraph(5, 3.0, 4, rng)  # m=15 > C(5,4)=5
    edges_one, _ = generate_regular_hypergraph(6, 1.0 / 6.0, 3, rng)
    assert edges_one.shape == (1, 3)
    assert len(set(edges_one[0].tolist())) == 3

    with pytest.raises(ValueError):
        run_schur_square_demo(k_dim=6, n_code=300)
    with pytest.raises(ValueError):
        run_cjloss_lll_audit(n=1, bits=40)
    with pytest.raises(ValueError):
        feistel_stride_audit(rounds=0)

    # Confirm per-round progression matches final output on 1-round Feistel (precedence fix)
    d1 = feistel_stride_audit(rounds=1, stride=2, xor_shift=3, seed=42)
    assert d1["progression"][0]["half_space_rank"] == d1["half_space_rank_64"]
    assert d1["progression"][0]["anf_deg"] == d1["anf_deg_bit0"]

    preds = build_builtin_predicates()
    p5 = preds["P5"]
    with pytest.raises(ValueError):
        run_closed_loop_experiment(p5["tt"], 5, n=20, c=2.0, seeds=[])

    # _PlainGF2RREF ablation path leaves tail_buckets empty and solves cleanly
    res_plain = run_closed_loop_experiment(p5["tt"], 5, n=40, c=2.0, seeds=[11], split=p5["split"], use_tail_hash=False)
    assert res_plain["wrong_branch_collisions"] == 0

    past = time.monotonic() - 1.0
    with pytest.raises(TimeoutError):
        run_closed_loop_experiment(p5["tt"], 5, n=40, c=2.0, seeds=[11], split=p5["split"], deadline=past)
    with pytest.raises(TimeoutError):
        run_blind_dpll(p5["tt"], 5, n=16, c=2.0, seed=7, split=p5["split"], deadline=past)
    with pytest.raises(TimeoutError):
        run_cjloss_lll_audit(n=6, bits=40, seed=99, deadline=past)


def test_http_header_smuggling_origin_routes_and_nesting(live_server):
    # Port-less Host rejected when server is not on port 80
    st, _, _ = _req(live_server, "GET", "/api/health", headers={"Host": "127.0.0.1"})
    assert st == 403

    # Origin spoofing variants
    for bad_origin in (
        f"http://127.0.0.1:{live_server}/evil",
        "http://127.0.0.1",
        f"http://127.0.0.1:{live_server} ",
    ):
        st, _, _ = _req(live_server, "POST", "/api/zeta", body=b'{"k":8}', headers={"Origin": bad_origin})
        assert st == 403
    st_ip6, _, _ = _req(live_server, "POST", "/api/zeta", body=b'{"k":8}', headers={"Origin": "http://[::1"})
    assert st_ip6 == 400

    # Sec-Fetch-Site cross-site AND same-site (cross-port localhost) rejected; same-origin/none allowed
    st_sfs, _, _ = _req(live_server, "GET", "/api/health", headers={"Sec-Fetch-Site": "cross-site"})
    assert st_sfs == 403
    st_ss, _, _ = _req(live_server, "GET", "/api/health", headers={"Sec-Fetch-Site": "same-site"})
    assert st_ss == 403
    st_so, _, _ = _req(live_server, "GET", "/api/health", headers={"Sec-Fetch-Site": "same-origin"})
    assert st_so == 200
    st_sn, _, _ = _req(live_server, "GET", "/api/health", headers={"Sec-Fetch-Site": "none"})
    assert st_sn == 200

    # Overview includes both mu_ann_p and mu_ann_not_p
    st_ov, _, raw_ov = _req(live_server, "GET", "/api/overview")
    assert st_ov == 200
    ov_row = json.loads(raw_ov)["predicates"][0]
    assert "mu_ann_p" in ov_row and "mu_ann_not_p" in ov_row

    # Infeasible m > C(n, k) returns 400 (not 500) on both main n and blind_n
    body_m_big = json.dumps({"mode": "preset", "name": "P13_IS_Maj", "n": 14, "stretch": 8.0}).encode()
    st_mb, _, _ = _req(live_server, "POST", "/api/solve", body=body_m_big)
    assert st_mb == 400
    body_bm_big = json.dumps({"mode": "preset", "name": "P13_IS_Maj", "n": 100, "stretch": 8.0, "blind_n": 14}).encode()
    st_bmb, _, _ = _req(live_server, "POST", "/api/solve", body=body_bm_big)
    assert st_bmb == 400

    # Unknown API routes return 404 (not 405)
    st_g404, _, _ = _req(live_server, "GET", "/api/nope")
    assert st_g404 == 404
    st_p404, _, _ = _req(live_server, "POST", "/api/nope", body=b"{}")
    assert st_p404 == 404

    # HEAD & OPTIONS carry strict security headers; JS MIME + CSP img-src 'self'
    st_head, h_head, b_head = _req(live_server, "HEAD", "/")
    assert st_head == 200 and b_head == b""
    assert "img-src 'self';" in h_head.get("content-security-policy", "")
    assert "data:" not in h_head.get("content-security-policy", "")
    assert "permissions-policy" in h_head
    st_opt, h_opt, _ = _req(live_server, "OPTIONS", "/api/zeta")
    assert st_opt == 405 and "content-security-policy" in h_opt
    st_js, h_js, _ = _req(live_server, "GET", "/app.js")
    assert st_js == 200 and h_js.get("content-type", "").startswith("text/javascript")

    # Transfer-Encoding, duplicate Host, duplicate Content-Length, Unicode Content-Length, empty body
    code_te, _ = _raw_http_status(
        live_server,
        f"POST /api/zeta HTTP/1.1\r\nHost: 127.0.0.1:{live_server}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".encode("latin-1"),
    )
    assert code_te == 400
    code_dh, _ = _raw_http_status(
        live_server,
        f"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{live_server}\r\nHost: 127.0.0.1:{live_server}\r\n\r\n".encode("latin-1"),
    )
    assert code_dh == 403
    code_dcl, _ = _raw_http_status(
        live_server,
        f"POST /api/zeta HTTP/1.1\r\nHost: 127.0.0.1:{live_server}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{{}}".encode("latin-1"),
    )
    assert code_dcl == 400
    code_uni, _ = _raw_http_status(
        live_server,
        f"POST /api/zeta HTTP/1.1\r\nHost: 127.0.0.1:{live_server}\r\nContent-Type: application/json\r\nContent-Length: \xb2\r\n\r\n{{}}".encode("latin-1"),
    )
    assert code_uni == 400
    code_empty, _ = _raw_http_status(
        live_server,
        f"POST /api/zeta HTTP/1.1\r\nHost: 127.0.0.1:{live_server}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n".encode("latin-1"),
    )
    assert code_empty == 400

    # Deeply nested JSON -> 400 (RecursionError caught)
    deep = ("[" * 2000 + "]" * 2000).encode("ascii")
    st_deep, _, _ = _req(live_server, "POST", "/api/xray", body=deep)
    assert st_deep == 400

    # Strict blind_n and sbox table: null
    for bad_bn in (False, "", 0.0, []):
        body = json.dumps({"mode": "preset", "name": "P5", "n": 20, "blind_n": bad_bn}).encode()
        st_bn, _, _ = _req(live_server, "POST", "/api/solve", body=body)
        assert st_bn == 400
    st_tbn, _, _ = _req(live_server, "POST", "/api/sbox", body=b'{"table": null}')
    assert st_tbn == 400


def test_cli_validation_and_low_stretch_audit():
    assert cli.main(["audit", "P5", "--gates", "-1"]) == 2
    assert cli.main(["solve", "P13_IS_Maj", "--n", "10"]) == 2
    assert cli.main(["solve", "P13_IS_Maj", "--n", "20", "--blind-n", "-1"]) == 2
    assert cli.main(["solve", "P5", "--n", "400", "--stretch", "8.0"]) == 2
    assert cli.main(["solve", "P5", "--n", "20", "--seeds", "-5"]) == 2
    assert cli.main(["solve", "P5", "--birthday", "--n", "8"]) == 2
    assert cli.main(["solve", "P5", "--birthday"]) == 0
    assert cli.main(["solve", "P13_IS_Maj", "--n", "14", "--stretch", "8.0"]) == 2
    assert cli.main(["solve", "P13_IS_Maj", "--n", "100", "--stretch", "8.0", "--blind-n", "14"]) == 2
    assert cli.main(["audit", "P13_IS_Inv", "--stretch", "1.1"]) == 0
    with pytest.raises(ValueError):
        run_defensive_otp_audit(samples=0)
    with pytest.raises(ValueError):
        run_defensive_otp_audit(samples=999)
    assert run_defensive_otp_audit(samples=80)["model_b_recovered_linearized"] is True
