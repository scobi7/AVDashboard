/* Trip scoring for the AV Validation Gap MVP: routing on the road network of avgap_route.py and notebook 17's
   disengagement risk per mile read along the way. build_app.py inlines this file into the page; the Node tests
   (tests/test_route.py) load it as a module. Nothing here is a new model: a stretch's multiplier is notebook 17's
   formula on that stretch's feature ratios, under the point parameters or under each of the map's 200 Monte Carlo
   draws (the same draw index for every stretch, so a trip's range is the range of the whole trip). */
(function (root) {
  "use strict";

  /* ---------- unpacking ---------- */
  function b64bytes(s) {
    if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(s, "base64"));
    const bin = atob(s), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  async function gunzip(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const VIEW = { i1: Int8Array, u1: Uint8Array, i2: Int16Array, u2: Uint16Array, i4: Int32Array, u4: Uint32Array, f4: Float32Array };
  async function unpack(R) {
    const buf = await gunzip(b64bytes(R.blob)), A = {};
    for (const [name, dtype, off, length, nbytes] of R.arrays) {
      if (dtype === "utf8") A[name] = length ? new TextDecoder().decode(buf.subarray(off, off + nbytes)).split("\n") : [];
      else A[name] = new VIEW[dtype](buf.buffer, buf.byteOffset + off, length);
    }
    return A;
  }

  /* ---------- the graph ---------- */
  const R_EARTH = 6371008.8, RAD = Math.PI / 180;
  function hav(lon1, lat1, lon2, lat2) {
    const a = Math.sin((lat2 - lat1) * RAD / 2) ** 2 + Math.cos(lat1 * RAD) * Math.cos(lat2 * RAD) * Math.sin((lon2 - lon1) * RAD / 2) ** 2;
    return 2 * R_EARTH * Math.asin(Math.sqrt(a));
  }
  function prefix(a) { const out = new Int32Array(a.length + 1); for (let i = 0; i < a.length; i++) out[i + 1] = out[i] + a[i]; return out; }

  function build(R, A) {
    const q = R.q, [ox, oy] = R.origin, nN = A["node.x"].length, nE = A["edge.u"].length, nP = A["piece.m"].length;
    const lon = new Float64Array(nN), lat = new Float64Array(nN);
    for (let i = 0; i < nN; i++) { lon[i] = (A["node.x"][i] + ox) / q; lat[i] = (A["node.y"][i] + oy) / q; }
    const p0 = prefix(A["edge.pn"]), c0 = prefix(A["piece.cn"]);
    const metres = new Float64Array(nE);
    for (let e = 0; e < nE; e++) for (let p = p0[e]; p < p0[e + 1]; p++) metres[e] += A["piece.m"][p];
    // adjacency (CSR): each edge leaves u; a two-way edge also leaves v (walked backwards)
    const deg = new Int32Array(nN + 1);
    for (let e = 0; e < nE; e++) { deg[A["edge.u"][e] + 1]++; if (!A["edge.oneway"][e]) deg[A["edge.v"][e] + 1]++; }
    for (let i = 0; i < nN; i++) deg[i + 1] += deg[i];
    const adj = new Int32Array(deg[nN]), fill = deg.slice(0, nN);
    for (let e = 0; e < nE; e++) {
      adj[fill[A["edge.u"][e]]++] = e + 1;                               // +e+1: forward, -(e+1): backward
      if (!A["edge.oneway"][e]) adj[fill[A["edge.v"][e]]++] = -(e + 1);
    }
    // the A* heuristic must never overstate an edge's cost (a consistent heuristic keeps A* exact): the top speed is taken
    // over each edge's stored and straight-line length, and the risk term scaled by the smallest stored / straight ratio
    // (pieces are stored to the metre)
    let vmax = 1, ratio = 1;
    for (let e = 0; e < nE; e++) {
      const straight = hav(lon[A["edge.u"][e]], lat[A["edge.u"][e]], lon[A["edge.v"][e]], lat[A["edge.v"][e]]);
      vmax = Math.max(vmax, Math.max(metres[e], straight) / Math.max(A["edge.ds"][e] / 10, 0.1));
      if (straight > 0) ratio = Math.min(ratio, metres[e] / straight);
    }
    // a coarse grid of vertices for snapping a clicked point to the network
    const cell = 0.01, grid = new Map();
    for (let i = 0; i < nN; i++) {
      const k = Math.floor(lon[i] / cell) + ":" + Math.floor(lat[i] / cell);
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(i);
    }
    const G = { R, A, q, ox, oy, nN, nE, nP, lon, lat, p0, c0, metres, deg, adj, vmax, ratio, grid, cell,
                layers: R.layers, situations: R.situations, nS: A["st.fw"].length };
    G.mPoint = multipliers(G, R.point);
    G.edgeRisk = new Float64Array(nE);              // risk-weighted metres of each edge at the point estimate
    for (let e = 0; e < nE; e++) for (let p = p0[e]; p < p0[e + 1]; p++) G.edgeRisk[e] += A["piece.m"][p] * G.mPoint[A["piece.stretch"][p]];
    G.mMin = G.mPoint.reduce((a, b) => Math.min(a, b), Infinity);
    return G;
  }
  async function load(R) { return build(R, await unpack(R)); }

  /* ---------- notebook 17's multiplier of a stretch ---------- */
  // surface stretch: sum over situations of share x (feature ratio ^ beta, or 1 if the situation has no mapped feature);
  // freeway stretch: rho x the same with the freeway shares and freeway layers; both divided by California's normaliser
  function classTerms(G, prm, fw) {
    const cls = fw ? "freeway" : "surface", sh = prm[cls];
    const tied = G.layers.filter(l => l.cls === cls);
    let untied = 0;
    G.situations.forEach((s, j) => { if (!tied.some(l => l.situation === s)) untied += sh[j]; });
    return { untied, tied: tied.map(l => ({ key: l.key, share: sh[G.situations.indexOf(l.situation)], lr: G.A["st.lr:" + l.key] })) };
  }
  function multipliers(G, prm) {
    const out = new Float64Array(G.nS), fw = G.A["st.fw"], b = prm.beta;
    const T = [classTerms(G, prm, 0), classTerms(G, prm, 1)];
    for (let s = 0; s < G.nS; s++) {
      const t = T[fw[s]];
      let m = t.untied;
      for (const l of t.tied) m += l.share * Math.exp(b * l.lr[s] / 1e4);
      out[s] = (fw[s] ? prm.rho * m : m) / prm.norm;
    }
    return out;
  }
  function stretchMultiplier(G, prm, s) {
    const fw = G.A["st.fw"][s], t = classTerms(G, prm, fw);
    let m = t.untied;
    for (const l of t.tied) m += l.share * Math.exp(prm.beta * l.lr[s] / 1e4);
    return (fw ? prm.rho * m : m) / prm.norm;
  }

  /* ---------- snapping and routing ---------- */
  // the closest intersection within maxMetres (grid cells of 0.01 degree, searched 3 deep: ~2.5 km each way)
  function nearestNode(G, lon, lat, maxMetres = 2500) {
    let best = -1, bd = Infinity;
    const cx = Math.floor(lon / G.cell), cy = Math.floor(lat / G.cell);
    for (let dx = -3; dx <= 3; dx++) for (let dy = -3; dy <= 3; dy++) {
      const ids = G.grid.get((cx + dx) + ":" + (cy + dy));
      if (ids) for (const i of ids) { const d = hav(lon, lat, G.lon[i], G.lat[i]); if (d < bd) { bd = d; best = i; } }
    }
    return bd <= maxMetres ? { node: best, metres: bd } : null;
  }

  class Heap {
    constructor() { this.k = []; this.v = []; }
    get size() { return this.k.length; }
    push(key, val) {
      const k = this.k, v = this.v; let i = k.length; k.push(key); v.push(val);
      while (i > 0) { const p = (i - 1) >> 1; if (k[p] <= key) break; k[i] = k[p]; v[i] = v[p]; i = p; }
      k[i] = key; v[i] = val;
    }
    pop() {
      const k = this.k, v = this.v, top = v[0], lk = k.pop(), lv = v.pop(), n = k.length;
      if (n) {
        let i = 0;
        for (;;) { let c = 2 * i + 1; if (c >= n) break; if (c + 1 < n && k[c + 1] < k[c]) c++; if (k[c] >= lk) break; k[i] = k[c]; v[i] = v[c]; i = c; }
        k[i] = lk; v[i] = lv;
      }
      return top;
    }
  }

  // A* from vertex a to vertex b. Edge cost = seconds + lambda x risk-weighted metres (lambda = 0: fastest).
  // The heuristic is a lower bound: straight-line metres at the network's top speed, plus lambda x metres x the lowest multiplier.
  function route(G, a, b, lambda = 0) {
    if (a === b) return { steps: [], cost: 0 };
    const A = G.A, n = G.nN, dist = new Float64Array(n).fill(Infinity), via = new Int32Array(n), done = new Uint8Array(n);
    const hk = 1 / G.vmax + lambda * G.mMin * G.ratio, tl = G.lon[b], ta = G.lat[b];
    const h = i => hav(G.lon[i], G.lat[i], tl, ta) * hk;
    const heap = new Heap();
    dist[a] = 0; heap.push(h(a), a);
    while (heap.size) {
      const x = heap.pop();
      if (done[x]) continue;
      if (x === b) break;
      done[x] = 1;
      for (let j = G.deg[x]; j < G.deg[x + 1]; j++) {
        const s = G.adj[j], e = Math.abs(s) - 1, y = s > 0 ? A["edge.v"][e] : A["edge.u"][e];
        if (done[y]) continue;
        const c = dist[x] + A["edge.ds"][e] / 10 + lambda * G.edgeRisk[e];
        if (c < dist[y]) { dist[y] = c; via[y] = s; heap.push(c + h(y), y); }
      }
    }
    if (!isFinite(dist[b])) return null;
    const steps = [];
    for (let x = b; x !== a;) { const s = via[x], e = Math.abs(s) - 1; steps.push(s); x = s > 0 ? A["edge.u"][e] : A["edge.v"][e]; }
    steps.reverse();
    return { steps, cost: dist[b] };
  }

  /* ---------- a trip: its pieces, geometry and scores ---------- */
  function edgePoints(G, e) {               // [x, y] (1e-5 degree, absolute) of an edge's points, and where each piece ends
    const A = G.A, u = A["edge.u"][e];
    let x = A["node.x"][u] + G.ox, y = A["node.y"][u] + G.oy;
    const pts = [[x, y]], ends = [];
    for (let p = G.p0[e]; p < G.p0[e + 1]; p++) {
      for (let c = G.c0[p]; c < G.c0[p + 1]; c++) { x += A["pt.dx"][c]; y += A["pt.dy"][c]; pts.push([x, y]); }
      ends.push(pts.length - 1);
    }
    return { pts, ends };
  }
  function trip(G, steps) {
    // pieces in travel order: {piece, metres, stretch, tract, pts: [[lon, lat], ...], d0: metres from the start}
    const A = G.A, out = [];
    let d = 0, seconds = 0;
    for (const s of steps) {
      const e = Math.abs(s) - 1, fwd = s > 0, { pts, ends } = edgePoints(G, e);
      seconds += A["edge.ds"][e] / 10;
      const starts = [0, ...ends.slice(0, -1)];
      const order = [...Array(ends.length).keys()];
      if (!fwd) order.reverse();
      for (const k of order) {
        const p = G.p0[e] + k;
        let seg = pts.slice(starts[k], ends[k] + 1).map(([x, y]) => [x / G.q, y / G.q]);
        if (!fwd) seg = seg.reverse();
        out.push({ piece: p, metres: A["piece.m"][p], stretch: A["piece.stretch"][p], tract: A["piece.tract"][p], cls: A["edge.cls"][e],
                   trunk: A["piece.trunk"] ? A["piece.trunk"][p] : 0,
                   street: G.A["streets"][A["st.street"][A["piece.stretch"][p]]] || "", pts: seg, d0: d });
        d += A["piece.m"][p];
      }
    }
    return { pieces: out, metres: d, seconds };
  }
  function quantile(sorted, p) { const i = (sorted.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo); }

  const RISK_BUCKETS = [
    { id: "low", label: "Low risk", min: 0.0, max: 0.8, color: "#2563eb" },
    { id: "typical", label: "Typical risk", min: 0.8, max: 1.2, color: "#16a34a" },
    { id: "elevated", label: "Elevated risk", min: 1.2, max: 1.8, color: "#d97706" },
    { id: "high", label: "High risk", min: 1.8, max: Infinity, color: "#dc2626" }
  ];
  function riskBucket(multiplier) {
    if (multiplier == null || isNaN(multiplier)) return null;
    return RISK_BUCKETS.find(b => multiplier >= b.min && multiplier < b.max) || RISK_BUCKETS[RISK_BUCKETS.length - 1];
  }

  // the trip as notebook 17 would score it: metres-weighted mean multiplier, its 90% range over the draws (5th-95th
  // percentile, numpy's linear rule), risk-weighted miles and the split into road-class baseline + each layer's term
  function score(G, t) {
    const R = G.R, byS = new Map();
    for (const p of t.pieces) byS.set(p.stretch, (byS.get(p.stretch) || 0) + p.metres);
    const S = [...byS.keys()], w = S.map(s => byS.get(s)), tot = w.reduce((a, b) => a + b, 0) || 1;
    const draws = new Float64Array(R.draws.length);
    R.draws.forEach((prm, j) => { let m = 0; S.forEach((s, k) => { m += w[k] * stretchMultiplier(G, prm, s); }); draws[j] = m / tot; });
    const sorted = Array.from(draws).sort((a, b) => a - b);
    let point = 0; S.forEach((s, k) => { point += w[k] * G.mPoint[s]; }); point /= tot;
    // decomposition at the point estimate: road mix (each class's shares sum to 1, to the export's rounding) + one term per layer
    const P = R.point, fwArr = G.A["st.fw"], terms = {}, shareSum = c => P[c].reduce((a, b) => a + b, 0);
    const sumSh = [shareSum("surface"), shareSum("freeway")];
    let base = 0, fwMetres = 0, avgMetres = 0;
    G.layers.forEach(l => { terms[l.key] = 0; });
    S.forEach((s, k) => {
      const fw = fwArr[s], scale = (fw ? P.rho : 1) / P.norm;
      base += w[k] * scale * sumSh[fw]; if (fw) fwMetres += w[k]; if (s < 2) avgMetres += w[k];
      for (const l of G.layers) {
        if (l.cls !== (fw ? "freeway" : "surface")) continue;
        const sh = P[l.cls][G.situations.indexOf(l.situation)];
        terms[l.key] += w[k] * scale * sh * (Math.exp(P.beta * G.A["st.lr:" + l.key][s] / 1e4) - 1);
      }
    });

    const bucket = riskBucket(point);
    const elevated = [];
    S.forEach((s, k) => {
      const mult = G.mPoint[s];
      if (mult >= 1.2 && w[k] >= 100) {
        const street = (G.A["streets"] && G.A["streets"][G.A["st.street"][s]]) || "unnamed stretch";
        elevated.push({ stretch: s, street, metres: w[k], multiplier: mult, bucket: riskBucket(mult).label });
      }
    });
    elevated.sort((a, b) => (b.multiplier * b.metres) - (a.multiplier * a.metres));
    const hotspots = elevated.slice(0, 3);

    return { metres: t.metres, seconds: t.seconds, point, lo: quantile(sorted, 0.05), hi: quantile(sorted, 0.95), draws,
             riskMetres: point * t.metres, baseline: base / tot, terms: Object.fromEntries(Object.entries(terms).map(([k, v]) => [k, v / tot])),
             freewayShare: fwMetres / tot, averageRoadShare: avgMetres / tot, bucket, hotspots };
  }
  // share of draws in which trip b carries fewer risk-weighted miles than trip a (same draw for both)
  function pLower(a, b) {
    let n = 0;
    for (let j = 0; j < a.draws.length; j++) if (b.draws[j] * b.metres < a.draws[j] * a.metres) n++;
    return n / a.draws.length;
  }

  // The fastest route, and a route with fewer risk-weighted miles within `slack` of its time, offered beside it
  // the way eco-friendly routing is. An alternative counts only if it is lower in at least `robust` of the model
  // draws: most of the range comes from the freeway / surface ratio, so trading freeway miles for surface miles
  // (or back) is rarely a clear win, while avoiding busier streets of the same class usually is.
  // Returns {fastest, lower (null if none is clearly lower), closest (the best point-estimate candidate, for the
  // page to say why it was not offered)}.
  const LAMBDAS = [0.01, 0.025, 0.05, 0.1, 0.2, 0.4];
  function plan(G, a, b, slack = 0.10, robust = 0.9) {
    const fast = route(G, a, b, 0);
    if (!fast) return null;
    const tf = trip(G, fast.steps), sf = score(G, tf), seen = new Set([fast.steps.join(",")]);
    const cands = [];
    for (const lam of LAMBDAS) {
      const r = route(G, a, b, lam);
      if (!r) continue;
      const t = trip(G, r.steps);
      if (t.seconds > tf.seconds * (1 + slack)) break;                  // larger lambdas only get slower
      const key = r.steps.join(",");
      if (seen.has(key)) continue;
      seen.add(key);
      const s = score(G, t);
      if (s.riskMetres < sf.riskMetres * 0.99) cands.push({ lambda: lam, steps: r.steps, trip: t, score: s, pLower: pLower(sf, s) });
    }
    const byRisk = (x, y) => x.score.riskMetres - y.score.riskMetres;
    const ok = cands.filter(c => c.pLower >= robust).sort(byRisk);
    return { fastest: { steps: fast.steps, trip: tf, score: sf }, lower: ok[0] || null,
             closest: ok[0] ? null : (cands.sort(byRisk)[0] || null), slack, robust };
  }

  const RouteKit = { unpack, build, load, multipliers, stretchMultiplier, nearestNode, route, trip, score, pLower, plan, hav, edgePoints, LAMBDAS, RISK_BUCKETS, riskBucket };
  if (typeof module !== "undefined" && module.exports) module.exports = RouteKit;
  else root.RouteKit = RouteKit;
})(typeof globalThis !== "undefined" ? globalThis : this);
