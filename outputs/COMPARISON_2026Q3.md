# Rebuilt on the 2026Q3 filing vs the published 2026Q2 results

Made 2026-12-06 by `python avgap_filing.py compare`. **Old** = `outputs/` as published (trained on Waymo's filings through 2026Q2; copy kept 2026-12-04T12:11:57). **New** = the same pipeline retrained with the 2026Q3 filing added. How the run works: TRAINING_FLOW.md.

**Pre-registration files unchanged: yes.**

Two things change at once, and the sections below separate them:

1. **More training data.** One more quarter of collisions for every model (section 1: the training panel, the final model's coefficients, and how the old-data model forecast the new quarter).
2. **A bigger listing.** 'Listed', the map's status, and the reference the risk index is measured against (the median listed tract) all follow the latest filing (section 2).

## 1. What the models were trained on

The crash map's training panel (notebook 06; notebooks 05, 07, 13, 14, 22, 25, 26 and the simulation build the same panel). Old: through 2026Q2, 10,050 tract-quarters, 1,330 collisions. New: through 2026Q3, 16,271 tract-quarters, 1,536 collisions.

| quarter | tracts | collisions |
| --- | --- | --- |
| 2025Q1 | 1,496 | 133 |
| 2025Q2 | 1,496 | 165 |
| 2025Q3 | 1,796 | 168 |
| 2025Q4 | 1,796 | 266 |
| 2026Q1 | 1,796 | 301 |
| 2026Q2 | 1,796 | 297 |
| 2026Q3 | 6,298 | 206 |

**The final model (NB GLM), fitted on each.** A change of more than about 2 standard errors is a real shift in what the model learned, not noise.

| feature | trained to 2026Q2 | SE (old) | trained to 2026Q3 | SE (new) | change in SEs |
| --- | --- | --- | --- | --- | --- |
| log_density | -0.150 | 0.061 | -0.136 | 0.056 | 0.235 |
| log_land | 0.756 | 0.079 | 0.797 | 0.073 | 0.511 |
| pct_multiunit | 1.766 | 0.183 | 1.744 | 0.167 | -0.122 |
| pct_transit | -0.678 | 0.484 | -0.610 | 0.438 | 0.140 |
| pct_walk_bike | 1.245 | 0.399 | 1.147 | 0.367 | -0.246 |
| pct_no_vehicle | 0.593 | 0.322 | 0.595 | 0.296 | 0.008 |
| log_income | 0.054 | 0.073 | 0.036 | 0.065 | -0.253 |
| log_months_listed | 1.826 | 0.138 | 1.889 | 0.118 | 0.456 |
| log_road_density | 0.213 | 0.180 | 0.232 | 0.165 | 0.109 |
| share_arterial | 0.795 | 0.227 | 0.819 | 0.211 | 0.106 |
| share_freeway | -0.492 | 0.331 | -0.271 | 0.299 | 0.671 |
| log_signal_density | 0.075 | 0.040 | 0.074 | 0.037 | -0.008 |
| log_crossing_density | 0.913 | 0.072 | 0.930 | 0.067 | 0.230 |
| share_bike | -0.741 | 0.208 | -0.770 | 0.192 | -0.136 |
| NB dispersion (alpha) | 0.443 |  | 0.412 |  |  |

**Out-of-time test: the model trained to 2026Q2 on the new quarter, which it never saw.** Ranks are what matter (the level is matched to the quarter's total). 'The tract's own record' is the naive forecast: each tract's average collisions per quarter in 2025-26.

| test on 2026Q3 | tracts | collisions | tracts with a collision | AUC, any collision | AUC within county | Spearman within county | share of collisions in the top 10% | deviance explained (level matched) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all listed tracts: model trained to 2026Q2 | 6,221 | 204 | 156 | 0.955 | 0.900 | 0.222 | 0.877 | 0.563 |
| listed by 2026Q2: model trained to 2026Q2 | 1,775 | 202 | 154 | 0.862 | 0.831 | 0.290 | 0.530 | 0.377 |
| listed by 2026Q2: the tract's own 2025-26 record | 1,775 | 202 | 154 | 0.802 | 0.723 | 0.279 | 0.550 | -1.626 |
| newly listed after 2026Q2: model trained to 2026Q2 | 4,446 | 2 | 2 | 0.545 | 0.463 | 0.002 | 0.500 | -0.096 |

Read the 'listed by' rows. Tracts first listed after June have almost no collisions yet and a low prediction (the model knows they have been listed for under three months), so they inflate the 'all listed tracts' row and say little on their own row.

## 2. The map: listing, status and the risk index

**Listed tracts** (in a CPUC deployment filing in the quarter's last month):

| area | listed (2026Q2) | listed (2026Q3) |
| --- | --- | --- |
| California | 1,796 | 6,298 |
| San Francisco | 241 | 243 |
| Los Angeles | 997 | 2,403 |

**Status on the map, San Francisco + Los Angeles:**

| status | 2026Q2 | 2026Q3 |
| --- | --- | --- |
| Covered | 1,238 | 2,646 |
| Flag | 824 | 53 |
| Watch | 680 | 43 |

**The risk index.** Each run measures it against its own median listed tract, and the new listing adds thousands of mostly suburban tracts, so the numbers move even where the ranking does not.

| measure | value |
| --- | --- |
| rank agreement (Spearman), all tracts | 1.000 |
| rank agreement, San Francisco | 0.999 |
| rank agreement, Los Angeles | 1.000 |
| SF + LA top 10%: share still in the top 10% | 0.970 |
| new index / old index, median | 2.286 |
| new index / old index, lowest | 1.941 |
| new index / old index, highest | 2.771 |
| same, with the 2026Q2 reference held fixed (retraining alone), median | 0.982 |

Largest moves in percentile, San Francisco + Los Angeles:

| GEOID | county | percentile (2026Q2) | percentile (2026Q3) | change |
| --- | --- | --- | --- | --- |
| 06037291220 | Los Angeles | 47 | 50 | 3 |
| 06037540000 | Los Angeles | 39 | 42 | 3 |
| 06037551900 | Los Angeles | 48 | 51 | 3 |
| 06037601600 | Los Angeles | 44 | 47 | 3 |
| 06075025702 | San Francisco | 41 | 44 | 3 |
| 06075061505 | San Francisco | 64 | 60 | -4 |
| 06037265306 | Los Angeles | 74 | 71 | -3 |
| 06037401901 | Los Angeles | 60 | 57 | -3 |
| 06037980019 | Los Angeles | 43 | 40 | -3 |
| 06037101222 | Los Angeles | 29 | 27 | -2 |

## 3. Suggested next steps (decision support)

| next step | San Francisco (2026Q2) | San Francisco (2026Q3) | Los Angeles (2026Q2) | Los Angeles (2026Q3) |
| --- | --- | --- | --- | --- |
| review | 14 | 18 | 15 | 21 |
| evidence_first | 0 | 0 | 22 | 0 |
| ask_lookalikes | 0 | 0 | 157 | 6 |
| monitor | 129 | 142 | 381 | 814 |
| low_unproven | 0 | 0 | 748 | 43 |
| candidate | 0 | 0 | 392 | 27 |
| no_call | 1 | 0 | 150 | 14 |
| routine | 93 | 77 | 588 | 1,528 |
| outside | 0 | 0 | 0 | 0 |
| no_score | 7 | 7 | 45 | 45 |

## 4. The model checks, old vs new

Held-out tests of the crash map and its rivals (notebooks 14, 22, 25, 26). Each run is tested on its own data, so a change mixes the new quarter with the new folds.

**Other model families (notebook 14):**

| model | spatial: deviance reduction (2026Q2) | spatial: deviance reduction (2026Q3) | within-county Spearman (CPUC) (2026Q2) | within-county Spearman (CPUC) (2026Q3) |
| --- | --- | --- | --- | --- |
| NB GLM (product) | 0.414 | 0.470 | 0.336 | 0.350 |
| NB, crossings only | 0.141 | 0.325 | 0.260 | 0.268 |
| GAM (spline NB) | 0.423 | 0.480 | 0.335 | 0.346 |
| Spatial context (SLX) | 0.442 | 0.488 | 0.333 | 0.345 |
| Boosting (scikit-learn) | 0.051 | 0.332 | 0.197 | 0.322 |
| Monotone LightGBM | 0.257 | 0.350 | 0.309 | 0.330 |
| GLM + boosting | 0.437 | 0.483 | 0.326 | 0.335 |
| TabPFN | -0.003 | 0.257 | 0.325 | 0.324 |
| TabPFN, recalibrated | 0.195 | -0.706 | 0.328 | 0.321 |
| Ensemble | 0.443 | 0.479 | 0.335 | 0.350 |

**Tuned boosters and interpretable models (notebook 22):**

| model | deviance reduction, mean (2026Q2) | deviance reduction, mean (2026Q3) | within-county Spearman (2026Q2) | within-county Spearman (2026Q3) |
| --- | --- | --- | --- | --- |
| NB GLM (product) | 0.411 | 0.384 | 0.331 | 0.354 |
| Spatial context (SLX) | 0.432 | 0.447 | 0.332 | 0.346 |
| Monotone LightGBM | 0.247 | 0.304 | 0.285 | 0.323 |
| GLM + boosting | 0.424 | 0.401 | 0.317 | 0.345 |
| Poisson XGBoost (tuned) | 0.086 | 0.281 | 0.191 | 0.301 |
| Poisson XGBoost, monotone (tuned) | -0.054 | 0.222 | 0.163 | 0.315 |
| CatBoost (Poisson) | 0.159 | 0.195 | 0.166 | 0.244 |
| Explainable Boosting Machine | 0.283 | 0.330 | 0.275 | 0.306 |

**AutoML (notebook 26):**

| model | deviance reduction, mean (2026Q2) | deviance reduction, mean (2026Q3) | within-county Spearman (2026Q2) | within-county Spearman (2026Q3) |
| --- | --- | --- | --- | --- |
| NB GLM (product) | 0.411 | 0.384 | 0.331 | 0.354 |
| Spatial context (SLX) | 0.432 | 0.447 | 0.332 | 0.346 |
| Monotone LightGBM | 0.247 | 0.304 | 0.285 | 0.323 |
| GLM + boosting | 0.424 | 0.401 | 0.317 | 0.345 |
| Poisson XGBoost (tuned) | 0.086 | 0.281 | 0.191 | 0.301 |
| Poisson XGBoost, monotone (tuned) | -0.054 | 0.222 | 0.163 | 0.315 |
| CatBoost (Poisson) | 0.159 | 0.195 | 0.166 | 0.244 |
| Explainable Boosting Machine | 0.283 | 0.330 | 0.275 | 0.306 |
| AutoML (FLAML) | 0.414 | 0.229 | 0.326 | 0.275 |

**Capture: share of collisions in the top 10% of listed tracts (notebook 25):**

| group, outcome | captured (2026Q2) | captured (2026Q3) | tracts (2026Q2) | tracts (2026Q3) | events (2026Q2) | events (2026Q3) |
| --- | --- | --- | --- | --- | --- | --- |
| all listed tracts, Waymo CPUC collisions 2025-26 | 0.515 | 0.862 | 1,775 | 6,219 | 1,319.000 | 1,523.000 |
| all listed tracts, DMV autonomous-mode crashes 2019-24 | 0.709 | 0.908 | 1,775 | 6,219 | 318.150 | 327.150 |
| San Francisco, Waymo CPUC collisions 2025-26 | 0.386 | 0.405 | 236 | 237 | 714.000 | 807.000 |
| San Francisco, DMV autonomous-mode crashes 2019-24 | 0.348 | 0.373 | 236 | 237 | 256.170 | 257.170 |
| Los Angeles, Waymo CPUC collisions 2025-26 | 0.367 | 0.632 | 984 | 2,363 | 540.000 | 633.000 |
| Los Angeles, DMV autonomous-mode crashes 2019-24 | 0.389 | 0.667 | 984 | 2,363 | 26.990 | 27.990 |

**Calibration factor C = observed / predicted (notebook 25):**

| unit, kind | tracts (2026Q2) | tracts (2026Q3) | observed (2026Q2) | observed (2026Q3) | predicted (2026Q2) | predicted (2026Q3) | C (2026Q2) | C (2026Q3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all listed tracts, all | 1,775 | 6,221 | 1,319 | 1,523 | 1,774.705 | 1,937.007 | 0.743 | 0.786 |
| Los Angeles, county | 984 | 2,363 | 540 | 633 | 411.882 | 519.112 | 1.311 | 1.219 |
| San Francisco, county | 236 | 237 | 714 | 807 | 1,205.061 | 1,194.183 | 0.593 | 0.676 |
| San Mateo, county | 169 | 171 | 37 | 45 | 59.223 | 72.750 | 0.625 | 0.619 |
| Santa Clara, county | 385 | 385 | 28 | 37 | 98.527 | 148.881 | 0.284 | 0.249 |
| Los Angeles, county, product fit (in sample) | 984 | 2,363 | 540 | 633 | 455.278 | 531.349 | 1.186 | 1.191 |
| San Francisco, county, product fit (in sample) | 236 | 237 | 714 | 807 | 724.532 | 825.277 | 0.985 | 0.978 |
| San Mateo, county, product fit (in sample) | 169 | 171 | 37 | 45 | 54.100 | 64.151 | 0.684 | 0.701 |
| Santa Clara, county, product fit (in sample) | 385 | 385 | 28 | 37 | 80.259 | 95.914 | 0.349 | 0.386 |
| region 0 (Santa Clara), held-out region | 159 |  | 19 |  | 62.896 |  | 0.302 |  |
| region 1 (Los Angeles), held-out region | 369 |  | 266 |  | 243.446 |  | 1.093 |  |
| region 2 (San Francisco), held-out region | 299 |  | 739 |  | 1,219.697 |  | 0.606 |  |
| region 3 (Santa Clara), held-out region | 216 |  | 3 |  | 10.531 |  | 0.285 |  |
| region 4 (San Mateo), held-out region | 117 |  | 18 |  | 69.699 |  | 0.258 |  |
| region 5 (Los Angeles), held-out region | 201 | 738 | 245 | 229 | 94.415 | 97.311 | 2.595 | 2.353 |
| region 6 (Los Angeles), held-out region | 192 |  | 29 |  | 43.126 |  | 0.672 |  |
| region 7 (Los Angeles), held-out region | 222 |  | 0 |  | 30.895 |  | 0.000 |  |
| Alameda, county |  | 373 |  | 0 |  | 0.391 |  | 0.000 |
| Contra Costa, county |  | 240 |  | 0 |  | 0.029 |  | 0.000 |
| Marin, county |  | 61 |  | 0 |  | 0.013 |  | 0.000 |
| Napa, county |  | 39 |  | 0 |  | 0.012 |  | 0.000 |
| Orange, county |  | 612 |  | 0 |  | 0.327 |  | 0.000 |
| Riverside, county |  | 146 |  | 0 |  | 0.089 |  | 0.000 |
| Sacramento, county |  | 361 |  | 0 |  | 0.314 |  | 0.000 |
| San Bernardino, county |  | 167 |  | 0 |  | 0.110 |  | 0.000 |
| San Diego, county |  | 721 |  | 1 |  | 0.593 |  | 1.685 |
| Solano, county |  | 98 |  | 0 |  | 0.038 |  | 0.000 |
| Sonoma, county |  | 121 |  | 0 |  | 0.099 |  | 0.000 |
| Ventura, county |  | 73 |  | 0 |  | 0.016 |  | 0.000 |
| Yolo, county |  | 52 |  | 0 |  | 0.033 |  | 0.000 |
| Alameda, county, product fit (in sample) |  | 373 |  | 0 |  | 0.497 |  | 0.000 |
| Contra Costa, county, product fit (in sample) |  | 240 |  | 0 |  | 0.135 |  | 0.000 |
| Marin, county, product fit (in sample) |  | 61 |  | 0 |  | 0.038 |  | 0.000 |
| Napa, county, product fit (in sample) |  | 39 |  | 0 |  | 0.013 |  | 0.000 |
| Orange, county, product fit (in sample) |  | 612 |  | 0 |  | 0.316 |  | 0.000 |
| Riverside, county, product fit (in sample) |  | 146 |  | 0 |  | 0.087 |  | 0.000 |
| Sacramento, county, product fit (in sample) |  | 361 |  | 0 |  | 0.307 |  | 0.000 |
| San Bernardino, county, product fit (in sample) |  | 167 |  | 0 |  | 0.107 |  | 0.000 |
| San Diego, county, product fit (in sample) |  | 721 |  | 1 |  | 0.606 |  | 1.651 |
| Solano, county, product fit (in sample) |  | 98 |  | 0 |  | 0.095 |  | 0.000 |
| Sonoma, county, product fit (in sample) |  | 121 |  | 0 |  | 0.098 |  | 0.000 |
| Ventura, county, product fit (in sample) |  | 73 |  | 0 |  | 0.020 |  | 0.000 |
| Yolo, county, product fit (in sample) |  | 52 |  | 0 |  | 0.032 |  | 0.000 |
| region 0 (Los Angeles), held-out region |  | 1,584 |  | 404 |  | 421.801 |  | 0.958 |
| region 1 (Alameda), held-out region |  | 949 |  | 841 |  | 1,235.237 |  | 0.681 |
| region 2 (San Diego), held-out region |  | 743 |  | 1 |  | 0.612 |  | 1.635 |
| region 3 (Sacramento), held-out region |  | 439 |  | 0 |  | 0.370 |  | 0.000 |
| region 4 (Orange), held-out region |  | 1,017 |  | 0 |  | 0.524 |  | 0.000 |
| region 6 (Sonoma), held-out region |  | 178 |  | 0 |  | 0.119 |  | 0.000 |
| region 7 (Santa Clara), held-out region |  | 573 |  | 48 |  | 181.034 |  | 0.265 |

## 5. Headline numbers (outputs/numbers.json: every number quoted in REPORT.md and README.md)

35 of 58 changed. The prose that quotes them is not edited until the team decides to switch.

| number | 2026Q2 | 2026Q3 |
| --- | --- | --- |
| assurance_cure_share_outside_pct | 47.500 | 31.900 |
| assurance_dmv_2019_24_crashes | 318.200 | 327.200 |
| assurance_evidence_clearly_above | 716.000 | 996.000 |
| assurance_evidence_clearly_below | 1,641.000 | 1,084.000 |
| assurance_evidence_not_distinguishable | 333.000 | 610.000 |
| assurance_observed_collisions | 1,319.000 | 1,523.000 |
| assurance_predicted_held_out | 1,774.700 | 1,937.000 |
| assurance_tracts | 1,775.000 | 6,221.000 |
| calibration_c_la | 1.310 | 1.220 |
| calibration_c_overall | 0.740 | 0.790 |
| calibration_c_santa_clara | 0.280 | 0.250 |
| calibration_c_santa_clara_in_sample | 0.350 | 0.390 |
| calibration_c_sf | 0.590 | 0.680 |
| calibration_c_sf_in_sample | 0.990 | 0.980 |
| capture_crossings_top_tenth_pct | 65.000 | 89.000 |
| capture_dmv_top_tenth_hi_pct | 85.000 | 97.000 |
| capture_dmv_top_tenth_lo_pct | 75.000 | 93.000 |
| capture_dmv_top_tenth_pct | 80.400 | 95.900 |
| capture_la_ceiling_pct | 73.000 | 100.000 |
| capture_la_top_tenth_pct | 41.000 | 88.000 |
| capture_sf_top_tenth_pct | 41.000 | 40.000 |
| capture_waymo_ceiling_pct | 88.000 | 100.000 |
| capture_waymo_top_tenth_hi_pct | 73.000 | 99.000 |
| capture_waymo_top_tenth_lo_pct | 64.000 | 98.000 |
| capture_waymo_top_tenth_pct | 68.400 | 98.400 |
| coverage_conformal_1plus_pct | 80.200 | 63.600 |
| coverage_conformal_sf_1plus_pct | 73.000 | 54.000 |
| coverage_nb_1plus_pct | 98.500 | 97.700 |
| coverage_poisson_1plus_pct | 74.100 | 78.500 |
| decide_above_unlisted | 179.000 | 6.000 |
| decide_candidates | 392.000 | 27.000 |
| decide_evidence_first | 22.000 | 0.000 |
| decide_low_unproven | 748.000 | 43.000 |
| decide_monitor | 510.000 | 956.000 |
| decide_review_listed | 29.000 | 39.000 |

## 6. Which output files changed

36 changed, 0 new, 47 identical to the published copy. Identical means not rebuilt by this run (the LLM, disengagement and synthetic-data results do not read the CPUC filings) or not affected by it. The pre-registration files must be among them.

Changed:

- assurance.json
- assurance_calibration.csv
- assurance_capture.csv
- assurance_coverage.csv
- assurance_local_calibration.csv
- assurance_local_coverage.csv
- assurance_local_factors.csv
- automl_comparison.csv
- automl_temporal.csv
- booster_comparison.csv
- county_coverage.csv
- county_insights.json
- coverage_series.csv
- disengagement_model.json
- factor_drop_one.csv
- factor_shares_by_model.csv
- model_comparison.csv
- numbers.json
- place_model_explain.json
- place_oof_predictions.csv
- special_case_models.csv
- stack_comparison.csv
- tract_actions.csv
- tract_analogues.csv
- tract_coverage_equity.csv
- tract_explanations.csv
- tract_jobs.csv
- tract_police_crashes.csv
- tract_scores.csv
- tract_scores_disengagement.csv
- tract_scores_dmv_model.csv
- tract_scores_v1.csv
- tract_summaries.csv
- tract_waymo_rates.csv
- waymo_cells_check.csv
- waymo_exposure.json

<details><summary>identical files</summary>

- all_distinct_narratives.csv
- company_risk_forecast.csv
- crash_initiator_check_A.csv
- crash_initiator_check_B.csv
- crash_initiator_check_key.csv
- crash_initiator_check_sheet.csv
- crash_narrative_labels.csv
- disengagement_areas.csv
- disengagement_cells.csv
- disengagement_stretches.csv
- golden_cause_scores.csv
- golden_initiator_scores.csv
- golden_kappa_AB_crosstab.csv
- golden_scores.json
- golden_situation_by_label.csv
- kappa_A.csv
- kappa_B.csv
- kappa_B_labeler.html
- kappa_reconcile.csv
- kappa_sample_key.csv
- kappa_sample_sheet.csv
- llm_adjudication_A.csv
- llm_adjudication_A_remaining.csv
- llm_adjudication_A_sheet20260930.csv
- llm_adjudication_B.csv
- llm_adjudication_key.csv
- llm_adjudication_key_sheet20260930.csv
- llm_adjudication_sheet.csv
- llm_evaluation.csv
- llm_labels.csv
- ol316_regeocoded.csv
- preregistration_2026Q3/coverage_prediction.csv
- preregistration_2026Q3/place_risk_scores.csv
- route_network.json
- route_search.json
- situation_check_A.csv
- situation_check_B.csv
- situation_check_key.csv
- situation_check_sheet.csv
- synthetic_assumptions_vs_real.csv
- synthetic_backtest.csv
- synthetic_data_card.csv
- synthetic_futures.json
- taxonomy_codebook.csv
- tract_crash_history.csv
- tract_scores_disengagement_rev1.csv
- tract_scores_disengagement_rev2.csv

</details>

