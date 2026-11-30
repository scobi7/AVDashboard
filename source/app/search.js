/* Place search for the trip planner: type a start or a destination the way you would in Google Maps.
   avgap_search.py builds the gazetteer from OpenStreetMap (addresses, places, streets, intersections) and the
   Census places (each point's city); build_app.py inlines it and this file; tests/test_search.py loads this
   file in Node. Everything runs in the page: nothing typed is sent anywhere.

   What a query can be:
     "1234 Main St, Santa Monica"   an address: the number placed along that street by interpolating between
                                    OSM's addresses on the same side (within the export's tolerance)
     "Market St & 5th St"           an intersection ("&", "and", "at", "/" or "@" between two streets)
     "Dodger Stadium", "UCLA"       a place: name or other OSM name (short, alternative, official, IATA code)
     "Valencia St", "Koreatown"     a street (one point per city it runs through) or a neighbourhood
     "37.79, -122.39"               coordinates
   A city may follow any of them, with or without a comma. Ranking: how well the text matches, then the kind of
   place, then distance from the bias point (the other end of the trip, or the middle of the map). */
(function (root) {
  "use strict";

  /* ---------- normalising text: the same street words as avgap_search.norm, plus typed shorthands ---------- */
  const ABBR = {
    street: "st", str: "st", avenue: "ave", av: "ave", boulevard: "blvd", blvd: "blvd", blv: "blvd", boul: "blvd",
    drive: "dr", road: "rd", lane: "ln", court: "ct", place: "pl", terrace: "ter", parkway: "pkwy", highway: "hwy",
    freeway: "fwy", circle: "cir", square: "sq", north: "n", south: "s", east: "e", west: "w",
    saint: "st", mount: "mt", fort: "ft", first: "1st", second: "2nd", third: "3rd", fourth: "4th", fifth: "5th",
    sixth: "6th", seventh: "7th", eighth: "8th", ninth: "9th", tenth: "10th",
  };
  const FULL = Object.keys(ABBR);
  // words people add that OSM names leave out ("Mission District" is OSM's "Mission")
  const STOP = new Set(["the", "of", "district", "neighborhood", "neighbourhood", "ca", "california", "usa", "us"]);
  function clean(s) {
    return String(s).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/['’`]/g, "")
      .replace(/[^0-9a-z]+/g, " ").trim();
  }
  function norm(s) { const c = clean(s); return c ? c.split(" ").map(w => ABBR[w] || w) : []; }
  // a word still being typed: itself, its abbreviation, and the abbreviations of the words it begins
  function partialForms(w) {
    const out = new Set([w]);
    if (ABBR[w]) out.add(ABBR[w]);
    if (w.length >= 2) for (const f of FULL) if (f.startsWith(w)) out.add(ABBR[f]);
    return [...out];
  }

  /* ---------- a token index over a list of names ---------- */
  // leading words a name may be typed without: "S Main St" is found as "main st", "The Getty Center" as "getty center"
  const LEAD = new Set(["n", "s", "e", "w", "ne", "nw", "se", "sw", "the"]);
  function lexicon(names) {
    const toks = new Array(names.length), lead = new Uint8Array(names.length), map = new Map();
    for (let i = 0; i < names.length; i++) {
      const t = norm(names[i]); toks[i] = t;
      let k = 0; while (k < t.length - 1 && LEAD.has(t[k])) k++;
      lead[i] = k;
      for (const w of new Set(t)) { let a = map.get(w); if (!a) map.set(w, a = []); a.push(i); }
    }
    const words = [...map.keys()].sort();
    return { toks, lead, map, words, n: names.length };
  }
  function lowerBound(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
  // ids whose names hold a word starting with any of the forms (exact words only when exact)
  function postings(L, forms, exact, mark, out) {
    for (const f of forms) {
      if (exact) { const a = L.map.get(f); if (a) for (const i of a) if (!mark[i]) { mark[i] = 1; out.push(i); } continue; }
      for (let j = lowerBound(L.words, f); j < L.words.length && L.words[j].startsWith(f); j++)
        for (const i of L.map.get(L.words[j])) if (!mark[i]) { mark[i] = 1; out.push(i); }
    }
    return out;
  }
  function postingSize(L, forms, exact) {
    let n = 0;
    for (const f of forms) {
      if (exact) { n += (L.map.get(f) || []).length; continue; }
      for (let j = lowerBound(L.words, f); j < L.words.length && L.words[j].startsWith(f); j++) n += L.map.get(L.words[j]).length;
    }
    return n;
  }
  /* Query tokens -> [{id, q, rest}]: q is the text score (0 the name exactly, 1 the name begins with the query,
     2 the words appear elsewhere in the name; plus small penalties), rest the bit mask of query tokens the name
     did not match (they must then match the place's city). */
  function lookup(L, Q, cap = 4000) {
    const forms = Q.map((t, j) => (j === Q.length - 1 && Q.partial) ? partialForms(t.raw) : [t.w]);
    // candidates: names holding the first token, and names holding the rarest one (a city may come first)
    const sizes = forms.map(f => postingSize(L, f, false));
    let rare = 0; for (let j = 1; j < sizes.length; j++) if (sizes[j] < sizes[rare]) rare = j;
    const mark = new Uint8Array(L.n), cand = [];
    postings(L, forms[0], false, mark, cand);
    if (rare !== 0) postings(L, forms[rare], false, mark, cand);
    const res = [];
    for (const id of cand) {
      const nt = L.toks[id], used = new Uint8Array(nt.length);
      let rest = 0, nameHits = 0, prefixHits = 0, order = true, prev = -1, firstAt = -1, soft = 0;
      for (let j = 0; j < Q.length; j++) {
        const fs = forms[j], last = j === Q.length - 1 && Q.partial;
        let hit = -1, exact = false;
        for (let k = 0; k < nt.length && hit < 0; k++) if (!used[k] && fs.includes(nt[k])) { hit = k; exact = true; }
        if (hit < 0) for (let k = 0; k < nt.length && hit < 0; k++) if (!used[k] && fs.some(f => nt[k].startsWith(f))) hit = k;
        if (hit < 0) { if (STOP.has(Q[j].raw)) soft++; else rest |= 1 << j; continue; }
        used[hit] = 1; nameHits++;
        if (!exact && !last) prefixHits++;
        if (!exact && last && !fs.some(f => nt[hit] === f)) prefixHits += 0.25;
        if (firstAt < 0) firstAt = hit;
        if (hit < prev) order = false;
        prev = hit;
      }
      if (!nameHits) continue;
      const lead = L.lead[id];
      let leadFree = 0; for (let k = 0; k < lead; k++) if (!used[k]) leadFree++;
      const unmatched = nt.length - nameHits - leadFree;
      const starts = order && (firstAt === 0 || (leadFree === lead && firstAt === lead));
      const q = (starts ? (unmatched ? 1 : 0) : 2) + 0.4 * prefixHits + 0.12 * unmatched + 0.05 * leadFree + 0.3 * soft;
      res.push({ id, q, rest });
    }
    res.sort((a, b) => a.q - b.q);
    return res.length > cap ? res.slice(0, cap) : res;
  }
  function tokensOf(text) {
    const c = clean(text);
    const raw = c ? c.split(" ") : [];
    const Q = raw.map(r => ({ raw: r, w: ABBR[r] || r }));
    Q.partial = !/[\s,]$/.test(text);        // the last word may still be being typed
    return Q;
  }

  /* ---------- building the search ---------- */
  function decode(A, p, county, origins, qs) {
    const dx = A[p + ".dx"], dy = A[p + ".dy"], n = dx.length, lon = new Float64Array(n), lat = new Float64Array(n);
    let x = 0, y = 0;
    for (let i = 0; i < n; i++) {
      if (i === 0 || county[i] !== county[i - 1]) { x = origins[county[i]][0]; y = origins[county[i]][1]; }
      x += dx[i]; y += dy[i]; lon[i] = x / qs; lat[i] = y / qs;
    }
    return { lon, lat };
  }
  function build(R, A) {
    const S = { R, A, counties: R.counties };
    const qs = R.qs, O = R.origins;
    S.loc = A.locNames; S.labels = A.labels;
    S.locToks = S.loc.map(norm);
    S.countyToks = R.counties.map(c => [...norm(c + " county"), c === "San Francisco" ? "sf" : c === "Los Angeles" ? "la" : ""]);
    // places (name and other names in one index; an other name points at its place)
    const np = A["pl.name"].length;
    S.pl = { n: np, name: A["pl.name"], label: A["pl.label"], tier: A["pl.tier"], loc: A["pl.loc"], county: A["pl.county"],
             ...decode(A, "pl", A["pl.county"], O, qs) };
    const pnames = A["pl.name"].slice(), powner = Array.from({ length: np }, (_, i) => i);
    A["pl.alt"].forEach((s, i) => { if (s) for (const a of s.split(";")) { const t = a.trim(); if (t) { pnames.push(t); powner.push(i); } } });
    S.LP = lexicon(pnames); S.powner = Int32Array.from(powner);
    // streets: one index over the street names; a name points at its streets (one per city) and intersections
    S.names = A.streetNames;
    S.LS = lexicon(S.names);
    S.st = { k: A["st.k"], loc: A["st.loc"], county: A["st.county"], hr: A["st.hr"], ...decode(A, "st", A["st.county"], O, qs) };
    S.in = { a: A["in.a"], b: A["in.b"], loc: A["in.loc"], county: A["in.county"], ...decode(A, "in", A["in.county"], O, qs) };
    const nk = S.names.length;
    S.stByKey = csr(nk, S.st.k.length, i => [S.st.k[i]]);
    S.inByKey = csr(nk, S.in.a.length, i => [S.in.a[i], S.in.b[i]]);
    // address anchors: groups of (street, city, side), each a run of anchors sorted by number
    const ng = A["ag.k"].length, gstart = new Int32Array(ng + 1);
    for (let g = 0; g < ng; g++) gstart[g + 1] = gstart[g] + A["ag.n"][g];
    const gcounty = new Uint8Array(gstart[ng]);
    for (let g = 0; g < ng; g++) gcounty.fill(A["ag.county"][g], gstart[g], gstart[g + 1]);
    const an = decode(A, "an", gcounty, O, qs), num = new Int32Array(gstart[ng]);
    for (let g = 0; g < ng; g++) for (let i = gstart[g]; i < gstart[g + 1]; i++) num[i] = (i === gstart[g] ? 0 : num[i - 1]) + A["an.dnum"][i];
    S.ag = { k: A["ag.k"], loc: A["ag.loc"], county: A["ag.county"], side: A["ag.side"], start: gstart, num, lon: an.lon, lat: an.lat };
    S.agByKey = csr(nk, ng, g => [S.ag.k[g]]);
    // a grid of intersections and of neighbourhood-level places, for naming a clicked point
    S.cell = 0.004; S.grid = new Map(); S.pgrid = new Map();
    const put = (G, lon, lat, i) => { const key = Math.floor(lon / S.cell) + ":" + Math.floor(lat / S.cell); let a = G.get(key); if (!a) G.set(key, a = []); a.push(i); };
    for (let i = 0; i < S.in.a.length; i++) put(S.grid, S.in.lon[i], S.in.lat[i], i);
    for (let i = 0; i < np; i++) if (S.pl.tier[i] <= 1) put(S.pgrid, S.pl.lon[i], S.pl.lat[i], i);
    return S;
  }
  function csr(n, m, keysOf) {
    const cnt = new Int32Array(n + 1);
    for (let i = 0; i < m; i++) for (const k of keysOf(i)) cnt[k + 1]++;
    for (let k = 0; k < n; k++) cnt[k + 1] += cnt[k];
    const fill = cnt.slice(0, n), ids = new Int32Array(cnt[n]);
    for (let i = 0; i < m; i++) for (const k of keysOf(i)) ids[fill[k]++] = i;
    return { start: cnt, ids, of: k => ids.subarray(cnt[k], cnt[k + 1]) };
  }
  async function load(R, unpack) { return build(R, await unpack(R)); }

  /* ---------- helpers ---------- */
  const RAD = Math.PI / 180;
  function km(lon1, lat1, lon2, lat2) {
    const x = (lon2 - lon1) * Math.cos((lat1 + lat2) / 2 * RAD), y = lat2 - lat1;
    return Math.sqrt(x * x + y * y) * 111.32;
  }
  function placeOf(S, loc, county) { return loc >= 0 ? S.loc[loc] : S.counties[county] + " County"; }
  // query tokens the name left unmatched must all match the city (or the county)
  function cityOk(S, Q, rest, loc, county) {
    if (!rest) return true;
    const lt = loc >= 0 ? S.locToks[loc] : [], ct = S.countyToks[county];
    for (let j = 0; j < Q.length; j++) if (rest & (1 << j)) {
      const fs = (j === Q.length - 1 && Q.partial) ? partialForms(Q[j].raw) : [Q[j].w];
      if (!lt.some(t => fs.some(f => t.startsWith(f))) && !ct.some(t => fs.some(f => t.startsWith(f)))) return false;
    }
    return true;
  }
  /* lower is better: text match (x2), kind of place (x0.5), distance from the bias point (log2(1 + km / 3), at
     most 6: a place 1 km away adds 0.4, 10 km 2.1, 50 km 4.1, the other county 6), and +4 for the wrong county */
  function rank(S, r, opt) {
    let s = 2 * r.q + r.tier * 0.5;
    if (opt.bias) s += Math.min(6, Math.log2(1 + km(opt.bias[0], opt.bias[1], r.lon, r.lat) / 3));
    if (opt.county != null && r.county !== opt.county) s += 4;
    return s;
  }
  const STREET_TIER = [1.5, 1.5, 2, 2.5];     // by road class: a street outranks a shop of the same name

  /* ---------- the searches ---------- */
  function places(S, Q, opt, out) {
    const best = new Map();
    for (const h of lookup(S.LP, Q)) {
      const i = S.powner[h.id];
      if (!cityOk(S, Q, h.rest, S.pl.loc[i], S.pl.county[i])) continue;
      const q = h.q + (h.id >= S.pl.n ? 0.1 : 0), old = best.get(i);
      if (old === undefined || q < old) best.set(i, q);
    }
    for (const [i, q] of best) out.push({ kind: "place", label: S.pl.name[i], sub: S.labels[S.pl.label[i]] + " · " + placeOf(S, S.pl.loc[i], S.pl.county[i]), city: placeOf(S, S.pl.loc[i], S.pl.county[i]),
      lon: S.pl.lon[i], lat: S.pl.lat[i], county: S.pl.county[i], q, tier: S.pl.tier[i] });
  }
  /* A street is one result per city it runs through. Its point is where it comes nearest the bias point (one of
     its intersections in that city), so "Main St" means the Main St near the map or the other end of the trip;
     without a bias, the street node nearest the street's middle. */
  function streets(S, Q, opt, out, limit = 400) {
    for (const h of lookup(S.LS, Q).slice(0, limit)) for (const i of S.stByKey.of(h.id)) {
      const loc = S.st.loc[i], county = S.st.county[i];
      if (!cityOk(S, Q, h.rest, loc, county)) continue;
      let lon = S.st.lon[i], lat = S.st.lat[i];
      if (opt.bias) {
        let bd = km(opt.bias[0], opt.bias[1], lon, lat);
        for (const j of S.inByKey.of(h.id)) {
          if (S.in.loc[j] !== loc || S.in.county[j] !== county) continue;
          const d = km(opt.bias[0], opt.bias[1], S.in.lon[j], S.in.lat[j]);
          if (d < bd) { bd = d; lon = S.in.lon[j]; lat = S.in.lat[j]; }
        }
      }
      const city = placeOf(S, loc, county);
      out.push({ kind: "street", label: S.names[h.id], sub: "Street · " + city, city, lon, lat, county, q: h.q,
        tier: STREET_TIER[S.st.hr[i]] ?? 2.5, key: h.id, loc });
    }
  }
  // the position of a house number on a street in a city, interpolated between anchors on the same side
  function interpolate(S, key, loc, county, n) {
    let best = null;
    for (const g of S.agByKey.of(key)) {
      if (S.ag.loc[g] !== loc || S.ag.county[g] !== county) continue;
      const a = S.ag.start[g], b = S.ag.start[g + 1] - 1, num = S.ag.num, same = S.ag.side[g] === n % 2;
      let lon, lat, off = 0;
      if (n <= num[a]) { off = num[a] - n; lon = S.ag.lon[a]; lat = S.ag.lat[a]; }
      else if (n >= num[b]) { off = n - num[b]; lon = S.ag.lon[b]; lat = S.ag.lat[b]; }
      else {
        let lo = a, hi = b;
        while (hi - lo > 1) { const m = (lo + hi) >> 1; if (num[m] <= n) lo = m; else hi = m; }
        const f = (n - num[lo]) / Math.max(num[hi] - num[lo], 1);
        lon = S.ag.lon[lo] + f * (S.ag.lon[hi] - S.ag.lon[lo]); lat = S.ag.lat[lo] + f * (S.ag.lat[hi] - S.ag.lat[lo]);
      }
      const cost = off + (same ? 0 : 0.5);
      if (off <= 100 && (!best || cost < best.cost)) best = { lon, lat, cost, exact: off === 0 };
    }
    return best;
  }
  function addresses(S, n, Q, opt, out) {
    const st = [], miss = []; streets(S, Q, opt, st, 60);
    const seen = new Set(), n0 = out.length;
    for (const s of st) {
      const k = s.key + ":" + s.loc + ":" + s.county; if (seen.has(k)) continue; seen.add(k);
      const p = interpolate(S, s.key, s.loc, s.county, n);
      if (p) out.push({ kind: "address", label: n + " " + s.label, sub: "Address · " + s.city, city: s.city,
        lon: p.lon, lat: p.lat, county: s.county, q: s.q, tier: 0 });
      else miss.push({ ...s, sub: s.sub + " · no address " + n + " on record", q: s.q + 0.5 });
    }
    // no OSM address near that number on any matching street: offer the streets themselves, marked
    if (out.length === n0) out.push(...miss);
  }
  function intersections(S, QA, QB, opt, out) {
    const A = lookup(S.LS, QA).slice(0, 80), B = new Map();
    for (const h of lookup(S.LS, QB, 20000)) if (!B.has(h.id)) B.set(h.id, h);
    for (const ha of A) for (const i of S.inByKey.of(ha.id)) {
      const other = S.in.a[i] === ha.id ? S.in.b[i] : S.in.a[i], hb = B.get(other);
      if (!hb || !cityOk(S, QA, ha.rest, S.in.loc[i], S.in.county[i]) || !cityOk(S, QB, hb.rest, S.in.loc[i], S.in.county[i])) continue;
      const city = placeOf(S, S.in.loc[i], S.in.county[i]);
      out.push({ kind: "intersection", label: S.names[ha.id] + " & " + S.names[other], sub: "Intersection · " + city, city,
        lon: S.in.lon[i], lat: S.in.lat[i], county: S.in.county[i], q: (ha.q + hb.q) / 2, tier: 0.5 });
    }
  }
  /* text -> up to opt.limit suggestions {kind, label, sub, lon, lat, county}, best first.
     opt.bias: [lon, lat] to prefer nearby places; opt.county: the county a trip must stay in (others rank last). */
  function search(S, text, opt = {}) {
    const limit = opt.limit || 8, t = String(text || "").trim();
    if (!t) return [];
    const ll = t.match(/^(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)$/);
    if (ll && t.includes(".")) {
      let a = +ll[1], b = +ll[2]; if (Math.abs(a) > 90) [a, b] = [b, a];
      if (Math.abs(a) <= 90 && Math.abs(b) <= 180) return [{ kind: "coords", label: a.toFixed(5) + ", " + b.toFixed(5), sub: "Coordinates", lon: b, lat: a, county: null }];
    }
    const out = [];
    const adr = t.match(/^(\d{1,6})[a-z]?(?:\s*[-–/½]\s*\d*[a-z]?)?\s+(.*[a-z].*)$/i);
    if (adr) { const Q = tokensOf(adr[2]); if (Q.length) addresses(S, +adr[1], Q, opt, out); }
    const parts = t.split(/\s*(?:&|@|\/|\band\b|\bat\b)\s*/i).filter(Boolean);
    if (parts.length === 2) {
      const QA = tokensOf(parts[0] + " "), QB = tokensOf(parts[1] + (/[\s,]$/.test(t) ? " " : ""));
      if (QA.length && QB.length) intersections(S, QA, QB, opt, out);
    }
    const Q = tokensOf(t);
    if (Q.length) { places(S, Q, opt, out); streets(S, Q, opt, out); }
    for (const r of out) r.score = rank(S, r, opt);
    out.sort((a, b) => a.score - b.score);
    const seen = new Set(), res = [];
    for (const r of out) {
      const k = r.label.toLowerCase() + "|" + r.sub; if (seen.has(k)) continue; seen.add(k);
      if (opt.county != null && r.county != null && r.county !== opt.county) r.otherCounty = true;
      res.push(r); if (res.length >= limit) break;
    }
    return res;
  }
  /* a clicked point -> "Near A & B" (an intersection within 200 m) or "Near <neighbourhood>" (within 2 km) */
  function nameOf(S, lon, lat) {
    const cx = Math.floor(lon / S.cell), cy = Math.floor(lat / S.cell);
    let best = -1, bd = Infinity;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const i of S.grid.get((cx + dx) + ":" + (cy + dy)) || []) {
      const d = km(lon, lat, S.in.lon[i], S.in.lat[i]); if (d < bd) { bd = d; best = i; }
    }
    if (best >= 0 && bd <= 0.2) return { label: S.names[S.in.a[best]] + " & " + S.names[S.in.b[best]], sub: placeOf(S, S.in.loc[best], S.in.county[best]), metres: bd * 1000 };
    let pb = -1, pd = Infinity;
    const r = Math.ceil(2 / (S.cell * 111));
    for (let dx = -r; dx <= r; dx++) for (let dy = -r; dy <= r; dy++) for (const i of S.pgrid.get((cx + dx) + ":" + (cy + dy)) || []) {
      const d = km(lon, lat, S.pl.lon[i], S.pl.lat[i]); if (d < pd) { pd = d; pb = i; }
    }
    if (pb >= 0 && pd <= 2) return { label: "Near " + S.pl.name[pb], sub: placeOf(S, S.pl.loc[pb], S.pl.county[pb]), metres: pd * 1000 };
    return null;
  }

  const SearchKit = { load, build, search, nameOf, norm, tokensOf, lookup };
  if (typeof module !== "undefined" && module.exports) module.exports = SearchKit;
  else root.SearchKit = SearchKit;
})(typeof globalThis !== "undefined" ? globalThis : this);
