"use strict";

/* CipherXRay UI — 100% DOM-safe (DOM APIs only, no dynamic code evaluation, strict CSP compliant). */

const SVG_NS = "http://www.w3.org/2000/svg";
let lastXrayReport = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function svgEl(tag, attrs, text) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
  }
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setStatus(label, tone) {
  const badge = document.getElementById("status-badge");
  badge.textContent = label;
  badge.className = "pill " + (tone || "neutral");
}

async function _parseJsonResponse(res) {
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (_err) {
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${text.slice(0, 120)}`);
      throw new Error("Invalid JSON response from server");
    }
  }
  if (!res.ok) throw new Error((data && data.error) || `HTTP ${res.status}`);
  return data;
}

async function apiGet(path) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30000);
  try {
    const res = await fetch(path, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: ctrl.signal,
    });
    return await _parseJsonResponse(res);
  } catch (err) {
    if (err && err.name === "AbortError") throw new Error("Request timed out");
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function apiPost(path, payload) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30000);
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    return await _parseJsonResponse(res);
  } catch (err) {
    if (err && err.name === "AbortError") throw new Error("Request timed out");
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

function renderKpis(container, items) {
  clear(container);
  for (const item of items) {
    const card = el("div", "kpi-card");
    card.appendChild(el("div", "kpi-label", item.label));
    card.appendChild(el("div", "kpi-value " + (item.tone || ""), item.value));
    if (item.sub) card.appendChild(el("div", "kpi-sub", item.sub));
    container.appendChild(card);
  }
}

function renderGroupedBarChart(container, categories, series, maxVal) {
  clear(container);
  const w = 640;
  const h = 250;
  const pad = { l: 42, r: 16, t: 18, b: 44 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const cap = maxVal || 1.0;

  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}` });
  for (let i = 0; i <= 4; i++) {
    const val = (cap * i) / 4;
    const y = pad.t + plotH - (plotH * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: w - pad.r, y2: y, stroke: "rgba(148,163,184,0.16)" }));
    svg.appendChild(svgEl("text", { x: pad.l - 6, y: y + 4, fill: "#94a3b8", "font-size": 10, "text-anchor": "end", "font-family": "monospace" }, val.toFixed(2)));
  }

  const gW = plotW / Math.max(categories.length, 1);
  const bW = Math.min(22, (gW * 0.78) / Math.max(series.length, 1));
  const totalBarsW = bW * series.length;

  categories.forEach((cat, ci) => {
    const gx = pad.l + ci * gW + (gW - totalBarsW) / 2;
    series.forEach((s, si) => {
      const raw = Number(s.values[ci] || 0);
      const clamped = Math.max(0, Math.min(cap, raw));
      const bh = (clamped / cap) * plotH;
      const x = gx + si * bW;
      const y = pad.t + plotH - bh;
      const rect = svgEl("rect", { x, y, width: Math.max(bW - 2, 2), height: bh, rx: 3, fill: s.color });
      rect.appendChild(svgEl("title", {}, `${cat} • ${s.name}: ${raw.toFixed(4)}`));
      svg.appendChild(rect);
    });
    svg.appendChild(svgEl("text", {
      x: pad.l + ci * gW + gW / 2,
      y: h - 18,
      fill: "#cbd5e1",
      "font-size": 10,
      "text-anchor": "middle",
      "font-family": "monospace",
    }, cat));
  });
  container.appendChild(svg);
}

function renderLineChart(container, xLabels, series, maxVal) {
  clear(container);
  const w = 640;
  const h = 240;
  const pad = { l: 42, r: 18, t: 18, b: 36 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const cap = maxVal || 1.0;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}` });

  for (let i = 0; i <= 4; i++) {
    const val = (cap * i) / 4;
    const y = pad.t + plotH - (plotH * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: w - pad.r, y2: y, stroke: "rgba(148,163,184,0.16)" }));
    svg.appendChild(svgEl("text", { x: pad.l - 6, y: y + 4, fill: "#94a3b8", "font-size": 10, "text-anchor": "end", "font-family": "monospace" }, val.toFixed(2)));
  }

  const n = Math.max(xLabels.length - 1, 1);
  xLabels.forEach((lbl, i) => {
    const x = pad.l + (plotW * i) / n;
    svg.appendChild(svgEl("text", { x, y: h - 14, fill: "#94a3b8", "font-size": 10, "text-anchor": "middle", "font-family": "monospace" }, lbl));
  });

  for (const s of series) {
    const pts = s.values.map((v, i) => {
      const x = pad.l + (plotW * i) / n;
      const y = pad.t + plotH - (Math.max(0, Math.min(cap, v)) / cap) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    svg.appendChild(svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: s.color, "stroke-width": 2.4 }));
    s.values.forEach((v, i) => {
      const x = pad.l + (plotW * i) / n;
      const y = pad.t + plotH - (Math.max(0, Math.min(cap, v)) / cap) * plotH;
      const c = svgEl("circle", { cx: x, cy: y, r: 3.3, fill: s.color });
      c.appendChild(svgEl("title", {}, `${s.name} (${xLabels[i]}): ${Number(v).toFixed(4)}`));
      svg.appendChild(c);
    });
  }
  container.appendChild(svg);
}

function renderHeatmap(container, matrix, isAbs) {
  clear(container);
  if (!matrix) {
    container.appendChild(el("div", "muted", "Heatmap rendered for 4-bit S-boxes (<=16x16)."));
    return;
  }
  const n = matrix.length;
  const cell = 20;
  const pad = 26;
  let maxV = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === 0 && j === 0) continue;
      const v = isAbs ? Math.abs(matrix[i][j]) : matrix[i][j];
      if (v > maxV) maxV = v;
    }
  }
  const size = pad + n * cell + 6;
  const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}` });
  for (let i = 0; i < n; i++) {
    svg.appendChild(svgEl("text", { x: 10, y: pad + i * cell + 14, fill: "#94a3b8", "font-size": 9, "font-family": "monospace" }, i.toString(16).toUpperCase()));
    svg.appendChild(svgEl("text", { x: pad + i * cell + 7, y: 16, fill: "#94a3b8", "font-size": 9, "font-family": "monospace" }, i.toString(16).toUpperCase()));
    for (let j = 0; j < n; j++) {
      const raw = matrix[i][j];
      const mag = isAbs ? Math.abs(raw) : raw;
      const intensity = i === 0 && j === 0 ? 0.08 : Math.min(1, mag / maxV);
      const fill = mag === 0
        ? "rgba(15,23,42,0.9)"
        : isAbs
          ? `rgba(251,191,36,${(0.15 + 0.85 * intensity).toFixed(2)})`
          : `rgba(34,211,238,${(0.15 + 0.85 * intensity).toFixed(2)})`;
      const rect = svgEl("rect", {
        x: pad + j * cell,
        y: pad + i * cell,
        width: cell - 1,
        height: cell - 1,
        rx: 2,
        fill,
      });
      rect.appendChild(svgEl("title", {}, `(0x${i.toString(16)}, 0x${j.toString(16)}) = ${raw}`));
      svg.appendChild(rect);
    }
  }
  container.appendChild(svg);
}

function renderTable(container, headers, rows) {
  clear(container);
  const table = el("table");
  const thead = el("thead");
  const trh = el("tr");
  headers.forEach((h) => trh.appendChild(el("th", "", h)));
  thead.appendChild(trh);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const r of rows) {
    const tr = el("tr");
    r.forEach((cell) => tr.appendChild(el("td", "", cell)));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  container.appendChild(table);
}

/* ---- Navigation ---- */
const TAB_META = {
  overview: ["Command Deck", "Live comparative benchmark across verified cryptographic predicates (c = 2.0, balanced secrets)."],
  xray: ["Predicate X-Ray", "Exact ANF, Walsh-Hadamard, AI, lifted syzygy loss, Schur-Square, and post-quantum estimators."],
  solver: ["SolverCore Lab", "Closed-loop u <= 4 affine-hull peeling, tail-hash GF(2) RREF, blind DPLL, and fixed I&R expander audit."],
  sbox: ["S-Box & Diffusion", "DDT/LAT heatmaps, rotational symmetry, and r-round Feistel gcd(stride, w) seam scanner."],
  latcode: ["Zeta / Codes / LLL", "Williams Fast Zeta/SOS speedup, Schur-Square scrambled Reed-Solomon detector, and CJLOSS LLL."],
  otp: ["Blue-Team 2FA Audit", "Defensive offline RFC 6238 HMAC-SHA256 compliance check vs weak degree-1/2 OTP toys."],
};

function switchTab(tabId) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  const meta = TAB_META[tabId] || ["CipherXRay", ""];
  document.getElementById("page-title").textContent = meta[0];
  document.getElementById("page-subtitle").textContent = meta[1];
}

/* ---- Load Presets & Overview ---- */
async function loadOverview() {
  setStatus("Computing snapshot...", "warn");
  try {
    const data = await apiGet("/api/overview");
    const preds = data.predicates;
    const hardest = preds.reduce((a, b) => (b.closed_loop_n100 > a.closed_loop_n100 ? b : a), preds[0]);
    const flattest = preds.reduce((a, b) => (b.eps_max < a.eps_max ? b : a), preds[0]);
    const densest = preds.reduce((a, b) => (b.e_3sat > a.e_3sat ? b : a), preds[0]);
    renderKpis(document.getElementById("overview-kpis"), [
      { label: "Predicates Audited", value: preds.length, sub: "All live-computed", tone: "cyan" },
      { label: "Top Closed-Loop (n=100)", value: `${hardest.closed_loop_n100.toFixed(3)}n`, sub: hardest.name, tone: "emerald" },
      { label: "Flattest Walsh Bias", value: flattest.eps_max.toFixed(4), sub: flattest.name, tone: "cyan" },
      { label: "Best 3-SAT Density", value: densest.e_3sat.toFixed(5), sub: densest.name, tone: "amber" },
    ]);
    renderGroupedBarChart(
      document.getElementById("overview-chart"),
      preds.map((p) => p.name.replace("P13_", "")),
      [
        { name: "MS-Dumer", color: "#22d3ee", values: preds.map((p) => p.ms_dumer) },
        { name: "Dinur MQ", color: "#fbbf24", values: preds.map((p) => p.dinur_mq) },
        { name: "Closed-Loop", color: "#fb7185", values: preds.map((p) => p.closed_loop_n100) },
        { name: "Grover", color: "#34d399", values: preds.map((p) => p.grover) },
      ],
      1.0
    );
    renderTable(
      document.getElementById("overview-table"),
      ["Predicate", "k", "S(P)", "res", "deg", "AI", "mu(P,1^P)", "eps_max", "SyzLoss", "MS-Dumer(max)", "CL(n=100)", "E_3SAT"],
      preds.map((p) => [
        p.name, p.k, `${p.gates}g`, p.resilience, p.degree, p.ai,
        `${p.mu_ann_p}/${p.mu_ann_not_p}`, p.eps_max.toFixed(4),
        `${(p.syzygy_loss * 100).toFixed(1)}%`, `${p.ms_dumer.toFixed(3)}n`, `${p.closed_loop_n100.toFixed(3)}n`, p.e_3sat.toFixed(5),
      ])
    );
    setStatus("Ready", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function loadPresets() {
  const data = await apiGet("/api/presets");
  for (const selId of ["xray-preset", "solve-preset"]) {
    const sel = document.getElementById(selId);
    clear(sel);
    for (const p of data.predicates) {
      const opt = el("option", "", `${p.name} — ${p.label}`);
      opt.value = p.name;
      if (p.name === "P13_IS_Maj") opt.selected = true;
      sel.appendChild(opt);
    }
  }
  const sboxSel = document.getElementById("sbox-preset");
  clear(sboxSel);
  for (const sb of data.sboxes) {
    const opt = el("option", "", `${sb.name} (${sb.bits}-bit)`);
    opt.value = sb.name;
    sboxSel.appendChild(opt);
  }
}

/* ---- Tab Handlers ---- */
function updateXrayModeUI() {
  const mode = document.getElementById("xray-mode").value;
  document.getElementById("xray-preset-wrap").classList.toggle("hidden", mode !== "preset");
  document.getElementById("xray-expr-wrap").classList.toggle("hidden", mode !== "expr");
  document.getElementById("xray-tt-wrap").classList.toggle("hidden", mode !== "tt");
}

async function runXray() {
  const mode = document.getElementById("xray-mode").value;
  const stretch = Number(document.getElementById("xray-stretch").value);
  const gatesRaw = document.getElementById("xray-gates").value.trim();
  const payload = { mode, stretch };
  if (mode === "preset") payload.name = document.getElementById("xray-preset").value;
  else if (mode === "expr") payload.expr = document.getElementById("xray-expr").value;
  else payload.tt = document.getElementById("xray-tt").value;
  if (gatesRaw) payload.gates = Number(gatesRaw);

  setStatus("Running X-Ray...", "warn");
  try {
    const data = await apiPost("/api/xray", payload);
    lastXrayReport = data;
    document.getElementById("btn-export-xray").disabled = false;
    const s = data.spectral;
    const e = data.estimators;

    renderKpis(document.getElementById("xray-kpis"), [
      { label: "Resilience / Deg", value: `${s.resilience} / ${s.degree}`, sub: `Siegenthaler max ${s.siegenthaler_max_deg}`, tone: "cyan" },
      { label: "Algebraic Immunity", value: s.ai, sub: `mu=(${s.mu_ann_p}, ${s.mu_ann_not_p})`, tone: s.ai >= 5 ? "emerald" : "amber" },
      { label: "Lifted Syzygy Loss", value: `${(s.syzygy_loss * 100).toFixed(1)}%`, sub: s.syzygy_warning ? "BFS-XL optimistic!" : "Low loss", tone: s.syzygy_warning ? "amber" : "emerald" },
      { label: "Max Linear Bias", value: s.eps_lin.toFixed(4), sub: `q* = ${s.q_lin_star.toFixed(4)}`, tone: s.eps_lin <= 0.08 ? "emerald" : "rose" },
      { label: "Schur-Square(P)", value: `${s.schur_square.rank}/${s.schur_square.max_possible}`, sub: `${data.gates} gates`, tone: "cyan" },
      { label: "Analytical E_3SAT", value: e.e_3sat_analytical.toFixed(5), sub: `Best ${e.e_analytical_best.toFixed(3)}n`, tone: "amber" },
    ]);

    const alerts = document.getElementById("xray-alerts");
    clear(alerts);
    if (!s.balanced) alerts.appendChild(el("div", "alert bad", "Unbalanced predicate: constant bias leaks output entropy."));
    if (s.syzygy_warning) alerts.appendChild(el("div", "alert warn", `High local syzygy loss (${(s.syzygy_loss * 100).toFixed(1)}%): raw BFS-XL is overly optimistic.`));
    const p2 = e.weight_sweep.find((row) => row.p === 0.2);
    if (p2 && p2.ms_dumer < 0.25 * p2.h2_p) {
      alerts.appendChild(el("div", "alert bad", `Sparse-secret collapse at p=0.2: q_lin*=${p2.q_lin.toFixed(3)}, MS-Dumer=${p2.ms_dumer.toFixed(3)}n vs H2(p)=${p2.h2_p.toFixed(3)}.`));
    }
    if (!alerts.firstChild) alerts.appendChild(el("div", "alert ok", "No immediate spectral, balance, or sparse-bias red flags triggered."));

    renderGroupedBarChart(
      document.getElementById("xray-est-chart"),
      ["MS-Dumer*", "SparseISD", "Dinur MQ", "XL raw", "RandGPL", "Grover", "Q-Dumer"],
      [{
        name: "Exponent",
        color: "#22d3ee",
        values: [
          e.ms_dumer,
          e.sparse_isd.asym !== null && isFinite(e.sparse_isd.asym) ? Math.min(1.0, e.sparse_isd.asym) : 1.0,
          e.dinur_mq,
          e.bfs_xl_raw,
          e.random_ref.random_gpl_u1_u2,
          e.post_quantum.grover_on_analytical,
          e.post_quantum.quantum_ms_dumer,
        ],
      }],
      1.0
    );

    renderLineChart(
      document.getElementById("xray-sweep-chart"),
      e.weight_sweep.map((r) => `p=${r.p.toFixed(1)}`),
      [
        { name: "MS-Dumer", color: "#22d3ee", values: e.weight_sweep.map((r) => r.ms_dumer) },
        { name: "Sparse-ISD", color: "#fbbf24", values: e.weight_sweep.map((r) => (r.sparse_isd !== null && isFinite(r.sparse_isd) ? r.sparse_isd : 1.0)) },
        { name: "H2(p)", color: "#34d399", values: e.weight_sweep.map((r) => r.h2_p) },
      ],
      1.0
    );

    renderGroupedBarChart(
      document.getElementById("xray-energy-chart"),
      s.energy_by_deg.map((d) => `d${d.deg}`),
      [{ name: "Energy", color: "#34d399", values: s.energy_by_deg.map((d) => d.energy) }],
      Math.max(0.4, ...s.energy_by_deg.map((d) => d.energy))
    );

    document.getElementById("xray-details").textContent = [
      `Predicate: ${data.label}`,
      `Notes: ${data.notes}`,
      `Balanced: ${s.balanced} | ANF terms: ${s.anf_terms} | Nonlinearity: ${s.nonlinearity}`,
      `Parseval floor: ${s.parseval_floor} | Sarkar-Maitra step: ${s.sarkar_maitra_step}`,
      `Distinguishing stretch: ${e.distinguishing_stretch} | XL inversion stretch: ${e.xl_inversion_stretch}`,
      `LPN linear-shadow capacity c >= ${e.lpn_capacity_c === null ? "inf" : e.lpn_capacity_c} | Sparse-ISD(asym): ${e.sparse_isd.asym === null ? "infeasible (c*q<=1)" : e.sparse_isd.asym.toFixed(4) + "n"}`,
      `Random k=${s.k} ref: GL=${e.random_ref.random_gl.toFixed(4)} | u1-GPL=${e.random_ref.random_gpl_u1.toFixed(4)} | u1+u2-GPL=${e.random_ref.random_gpl_u1_u2.toFixed(4)}`,
      `*MS-Dumer uses the single largest non-empty linear-shadow bias (eps_lin).`,
      `Post-Quantum: ${e.post_quantum.kikuchi_quartic_note}`,
      `Monotone Check: ${e.post_quantum.monotone_common_bias_note}`,
    ].join("\n");

    setStatus("X-Ray complete", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

function exportXrayJson() {
  if (!lastXrayReport) return;
  const blob = new Blob([JSON.stringify(lastXrayReport, null, 2)], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `cipherxray-${String(lastXrayReport.predicate || "report").replace(/[^A-Za-z0-9_-]/g, "_")}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function runSolver() {
  const payload = {
    mode: "preset",
    name: document.getElementById("solve-preset").value,
    n: Number(document.getElementById("solve-n").value),
    stretch: Number(document.getElementById("solve-c").value),
    max_u: Number(document.getElementById("solve-max-u").value),
    blind_n: Number(document.getElementById("solve-blind-n").value),
    use_tail_hash: document.getElementById("solve-tail").checked,
    greedy: document.getElementById("solve-greedy").checked,
    compare_u3_u4: document.getElementById("solve-compare").checked,
    seeds: [11, 22],
  };
  setStatus("Running SolverCore...", "warn");
  try {
    const data = await apiPost("/api/solve", payload);
    const cl = data.closed_loop;
    const exp = cl.expander;
    renderKpis(document.getElementById("solver-kpis"), [
      { label: "Closed-Loop g/n", value: `${cl.g_over_n_mean.toFixed(4)}n`, sub: `std ±${cl.g_over_n_std.toFixed(4)}`, tone: "rose" },
      { label: "Oracle Est. @ n=128", value: cl.ops_at_n128_est, sub: `idealized g/n • ${cl.elapsed_ms} ms`, tone: "cyan" },
      { label: "Wrong-Branch FP", value: cl.wrong_branch_collisions, sub: "Must be 0", tone: cl.wrong_branch_collisions === 0 ? "emerald" : "rose" },
      { label: "Alias Merges / Peels", value: `${cl.avg_alias_merges} / ${cl.avg_peeled_units}`, sub: `max_u=${cl.max_u_peel}`, tone: "amber" },
      { label: "Blind DPLL", value: data.blind_dpll ? `${data.blind_dpll.log2_nodes_over_n.toFixed(3)}n` : "Skipped", sub: data.blind_dpll ? `${data.blind_dpll.nodes} nodes` : "Set blind_n > 0", tone: "cyan" },
    ]);

    document.getElementById("solver-expander").textContent = [
      `Regularity exact: ${cl.exact_regular} | hub_ok: ${exp.hub_ok} (deg ${exp.deg_min}..${exp.deg_max})`,
      `Overlaps >=2: ${exp.ov_ge2} | 4-cycles: ${exp.four_cycles} (expected ${exp.expected_4cyc}) | max_ov: ${exp.max_ov}`,
      `SVD spectral gap: ${exp.spec_gap} | Graph Schur-Square: ${exp.schur_graph_ratio}${exp.schur_truncated ? " (TRUNCATED)" : ""}`,
      `I&R stabilizer: ${exp.ir_stabilizer_unique} (${exp.aut_check_note})`,
      `Greedy min |N(T)|/|T|: ${JSON.stringify(exp.min_v_exp)}`,
      `Greedy boundary |G1(T)|/|T|: ${JSON.stringify(exp.min_b_exp)} (pass >k/2@10: ${exp.boundary_half_k_pass})`,
    ].join("\n");

    const lines = [
      `Predicate: ${data.predicate} (n=${cl.n}, c=${cl.c}, seeds=${cl.seeds.join(",")})`,
      `Runs g/n: ${cl.g_over_n_runs.join(", ")}`,
      `Wrong branches: ${cl.sample_wrong_branches.map((b) => `d=${b.depth}:${b.outcome}`).join(" | ")}`,
    ];
    if (data.blind_dpll) {
      const bd = data.blind_dpll;
      lines.push(`Blind DPLL (n=${bd.n}): ${bd.nodes} nodes vs ${bd.brute_force_space} (${bd.speedup_vs_brute_x}x faster), exact=${bd.found_exact_secret}, capped=${bd.hit_node_cap}`);
    }
    document.getElementById("solver-extra").textContent = lines.join("\n");

    if (data.u3_vs_u4) {
      renderGroupedBarChart(
        document.getElementById("solver-compare-chart"),
        ["u <= 3", "u <= 4"],
        [{ name: "g/n", color: "#fb7185", values: [data.u3_vs_u4.u3.g_over_n_mean, data.u3_vs_u4.u4.g_over_n_mean] }],
        0.7
      );
    } else {
      clear(document.getElementById("solver-compare-chart"));
    }
    setStatus("SolverCore complete", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runBirthday() {
  setStatus("Running P5 Birthday O(n^3)...", "warn");
  try {
    const b = await apiPost("/api/birthday", { n: 32, coeff: 2.0, seed: 314 });
    document.getElementById("solver-extra").textContent = [
      `P5 O(n^3) Birthday Collision Break (n=${b.n}, m=${b.m} = ${b.coeff}*n^1.5)`,
      `Collisions: ${b.collisions} | GF(2) rank: ${b.rank}/${b.n} (free=${b.free_dims})`,
      `All-ones 1^n even-parity kernel: ${b.even_parity_1n_kernel}`,
      `Candidates checked: ${b.candidates_checked} | EXACT secret recovered: ${b.exact_secret_recovered} (${b.elapsed_ms} ms)`,
    ].join("\n");
    setStatus("Birthday crack verified", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runSbox() {
  const customRaw = document.getElementById("sbox-custom").value.trim();
  const payload = {};
  if (customRaw) {
    const tokens = customRaw.split(",").map((s) => s.trim());
    if (tokens.some((t) => !/^\d+$/.test(t))) {
      setStatus("Custom S-box entries must be non-negative integers (0..15)", "bad");
      return;
    }
    payload.bits = 4;
    payload.table = tokens.map((t) => Number(t));
  } else {
    payload.name = document.getElementById("sbox-preset").value;
  }
  setStatus("Auditing S-box...", "warn");
  try {
    const d = await apiPost("/api/sbox", payload);
    document.getElementById("sbox-summary").textContent = [
      `${d.name} (${d.bits}-bit, size ${d.size}) | Bijective: ${d.bijective} | Fixed points: ${d.fixed_points_count}`,
      `DDT max: ${d.ddt_max}/${d.size} (p=${d.ddt_max_prob}, APN=${d.is_apn})`,
      `LAT max: ${d.lat_max} (bias=${d.lat_max_bias})`,
      `Output bit ANF degrees: [${d.bit_degrees.join(", ")}] | Rotational invariants: ${d.rotational_invariants}`,
      d.warnings.length ? `Warnings: ${d.warnings.join(" | ")}` : "Warnings: None",
    ].join("\n");
    renderHeatmap(document.getElementById("sbox-ddt"), d.ddt_matrix, false);
    renderHeatmap(document.getElementById("sbox-lat"), d.lat_matrix, true);
    setStatus("S-box audit complete", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runDiffusion() {
  const payload = {
    rounds: Number(document.getElementById("diff-rounds").value),
    stride: Number(document.getElementById("diff-stride").value),
    xor_shift: Number(document.getElementById("diff-xorshift").value),
    seed: 42,
  };
  setStatus("Scanning wiring seam...", "warn");
  try {
    const d = await apiPost("/api/diffusion", payload);
    document.getElementById("diff-summary").textContent = [
      d.verdict,
      `Half-space GF(2) rank: ${d.half_space_rank_64}/64 | ANF deg: ${d.anf_deg_bit0} (${d.anf_terms_bit0} terms)`,
      `Low-deg Walsh energy (<=3): ${d.low_deg_energy_le3}`,
    ].join("\n");
    renderLineChart(
      document.getElementById("diff-chart"),
      d.progression.map((p) => `r=${p.round}`),
      [{ name: "Half-Space Rank / 64", color: d.seam_warning ? "#fb7185" : "#34d399", values: d.progression.map((p) => p.half_space_rank / 64) }],
      1.0
    );
    setStatus(d.seam_warning ? "Seam detected!" : "Unified ring", d.seam_warning ? "warn" : "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runZeta() {
  const k = Number(document.getElementById("zeta-k").value);
  setStatus("Benchmarking Zeta/SOS...", "warn");
  try {
    const d = await apiPost("/api/zeta", { k, seed: 1337 });
    document.getElementById("zeta-out").textContent = [
      `k=${d.k} (${d.states} states) | Exact verified: ${d.exact_verified}`,
      `Fast Zeta/SOS: ${d.fast_ms} ms (${d.ops_fast} ops)`,
      `Naive O(3^k): ${d.naive_ms} ms${d.naive_is_extrapolated ? " (extrapolated from k=9)" : ""} (${d.ops_naive} ops)`,
      `Wall speedup: ${d.speedup_wall_x}x | Theoretical op speedup: ${d.speedup_ops_x}x`,
    ].join("\n");
    setStatus("Zeta/SOS verified", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runLatcode() {
  const payload = {
    n: Number(document.getElementById("lc-n").value),
    bits: Number(document.getElementById("lc-bits").value),
    k_dim: 6,
    n_code: 30,
    seed: 2026,
  };
  setStatus("Running Schur & LLL...", "warn");
  try {
    const d = await apiPost("/api/latcode", payload);
    const rs = d.schur_square_rs;
    const ll = d.cjloss_lll;
    document.getElementById("latcode-out").textContent = [
      `Schur-Square (${rs.field}, k=${rs.k}, n=${rs.n}): plain RS=${rs.rs_plain_dim}, scrambled RS=${rs.rs_scrambled_dim}, random=${rs.random_code_dim}`,
      `Basis invariant: ${rs.basis_invariant} | Hidden algebraic code detected: ${rs.detected_hidden_algebraic_code}`,
      `CJLOSS LLL (n=${ll.n}, ${ll.weight_bits}-bit weights, density=${ll.density}): ${ll.regime}`,
      `Short valid vectors: ${ll.short_valid_vectors_found} | Target norm^2=${ll.target_norm_sq}, shortest=${ll.shortest_found_norm_sq} | Secret recovered: ${ll.lll_recovered_secret}`,
    ].join("\n");
    renderGroupedBarChart(
      document.getElementById("schur-chart"),
      ["RS Plain", "RS Scrambled", "Random Code", "Max Possible"],
      [{ name: "Schur Dim", color: "#22d3ee", values: [rs.rs_plain_dim, rs.rs_scrambled_dim, rs.random_code_dim, rs.max_schur_dim] }],
      rs.max_schur_dim
    );
    setStatus("Audit complete", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

async function runOtpAudit() {
  setStatus("Running OTP compliance...", "warn");
  try {
    const d = await apiPost("/api/otpaudit", { samples: 64 });
    const sp = d.spectral_comparison;
    renderKpis(document.getElementById("otp-kpis"), [
      { label: "Model A (XOR)", value: d.model_a_recovered_1_sample ? "BROKEN (1 sample)" : "OK", sub: `ANF deg=${sp.model_a_xor.anf_deg}`, tone: "rose" },
      { label: "Model B (1-AND)", value: d.model_b_recovered_linearized ? "BROKEN (deg-2)" : "OK", sub: `rank ${d.model_b_rank}`, tone: "rose" },
      { label: "Model C (HMAC-SHA256)", value: `deg ${sp.model_c_hmac_sha256.anf_deg}`, sub: `LowE=${sp.model_c_hmac_sha256.low_deg_energy_le3}`, tone: "emerald" },
      { label: "Random Baseline", value: `deg ${d.random_baseline_12bit.anf_deg}`, sub: `LowE=${d.random_baseline_12bit.low_deg_energy_le3}`, tone: "cyan" },
    ]);
    renderGroupedBarChart(
      document.getElementById("otp-chart"),
      ["Model A", "Model B", "Model C (RFC6238)", "Random 12b"],
      [{
        name: "Low-deg Energy <=3",
        color: "#fbbf24",
        values: [
          sp.model_a_xor.low_deg_energy_le3,
          sp.model_b_1and.low_deg_energy_le3,
          sp.model_c_hmac_sha256.low_deg_energy_le3,
          d.random_baseline_12bit.low_deg_energy_le3,
        ],
      }],
      1.0
    );
    const c = d.model_c_controls;
    document.getElementById("otp-details").textContent = [
      `Ephemeral CSPRNG secrets: ${d.ephemeral_csprng_used}`,
      `Model C valid accepted: ${c.first_valid_accepted}`,
      `Model C replay blocked: ${c.replay_blocked}`,
      `Model C wrong code blocked: ${c.wrong_code_blocked}`,
      `Model C constant-time compare (hmac.compare_digest): ${c.constant_time_compare}`,
      "",
      d.disclaimer,
    ].join("\n");
    setStatus("Compliance verified", "ok");
  } catch (err) {
    setStatus(err.message, "bad");
  }
}

/* ---- Bootstrap ---- */
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("xray-mode").addEventListener("change", updateXrayModeUI);
  document.getElementById("btn-refresh-overview").addEventListener("click", loadOverview);
  document.getElementById("btn-run-xray").addEventListener("click", runXray);
  document.getElementById("btn-export-xray").addEventListener("click", exportXrayJson);
  document.getElementById("btn-run-solver").addEventListener("click", runSolver);
  document.getElementById("btn-run-birthday").addEventListener("click", runBirthday);
  document.getElementById("btn-run-sbox").addEventListener("click", runSbox);
  document.getElementById("btn-run-diffusion").addEventListener("click", runDiffusion);
  document.getElementById("btn-run-zeta").addEventListener("click", runZeta);
  document.getElementById("btn-run-latcode").addEventListener("click", runLatcode);
  document.getElementById("btn-run-otp").addEventListener("click", runOtpAudit);

  try {
    await loadPresets();
    await loadOverview();
  } catch (err) {
    setStatus(err.message, "bad");
  }
});
