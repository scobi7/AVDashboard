# AV Validation Gap — Dashboard

**Live:** https://av-validation-gap-site.vercel.app

**Data (6 Dec 2026):** this build uses Waymo's September 2026 (2026Q3) CPUC filing: 6,298 listed tracts in 18 counties (June: 1,796), crash map retrained on 2025Q1-2026Q3. The live site until now showed the June build. What moved between the two is in `outputs/COMPARISON_2026Q3.md` (ranking unchanged, Spearman 1.000; Flag 824 -> 53 in SF + LA because Waymo now lists most flagged tracts; decision support: 179 -> 6 tracts clearly above typical with no filing).

UC Berkeley MIDS 210 capstone: where has California authorised driverless service without a
public safety record? Every census tract gets two independent model scores plus a validation
status, statewide (9,129 tracts).

## What's in this repo

- **`index.html`** — the dashboard, self-contained (data embedded as JSON at build time).
- **`findings.html`** — a separate page for the findings, charts and method notes; linked from the map.
- **`avgap_disengage.py`** — the current disengagement-risk-per-mile model (the 2026-10-14
  reframing, notebook 17): freeway/surface ratio from filed miles, LLM-tagged road situations,
  OSM terrain and Caltrans AADT, one risk per mile with a Monte Carlo range. `disengagement_risk.py`
  is the superseded first revision, kept for history.
- **`source/template.html`** — the dashboard template; `source/app/route.js` (trip planner) and
  `source/app/search.js` (address/place search) are loaded alongside it.
- **`source/tests/test_build_app.py`** — the build's checks.
- **`REPORT.md`, `VALIDATION_REPORT.md`, `PROFESSOR_RESPONSE.md`** — the crash-risk model's full
  results, validation, and response to course feedback.

## The two models, in one paragraph each

**Crash risk**: negative binomial regression on Waymo's CPUC 2025–26 collision filings, 13 census-
tract features. Held-out deviance 39–44% across region splits; the top tenth of listed road km by
this model holds most of Waymo's 2025–26 collisions (see `VALIDATION_REPORT.md` for the current
figure). Checked out-of-time against DMV 2019–24 autonomous-mode crashes it never saw (Spearman
0.46 per km of road within county).

**Disengagement risk per mile**: a composite of the freeway/surface rate ratio (simulation-
calibrated from filed miles, not trained) and specialised situation models (signals, junctions,
crosswalks, bikes, merges, curbside activity, curves, ramps, freeway traffic) tagged by zero-shot
LLMs reading the report narratives, blended by Monte Carlo. No crash data used to build it; checked
afterward against located AV and police-reported crashes. Treat it as a relative index with a 90%
range, not a collision forecast.
