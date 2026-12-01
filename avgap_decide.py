"""
Decision support on the map (24 Nov 2026, after Fred & Todd's feedback: "push further with decision support, perhaps
recommendations; highlight key insights; is there a workflow?").

No new model. Each tract's suggested next step comes from a short table of rules over four things the map already
shows, so a reader can check every recommendation against the evidence beside it:

    listed      in a CPUC deployment filing now (an authorised service area, never "tested")
    range       the crash map's 90% range against the typical listed tract (avgap_assurance.evidence_labels):
                clearly above / clearly below / not distinguishable
    record      listed tracts only: reported collisions 2025Q1-26Q2 against the model's expectation (nb 13's shrunk
                ratio and its 90% range): above expected / in line / below expected / none
    like        not-listed tracts only: whether places with a similar built environment are listed (the map's status:
                "Similar places listed" vs "Nothing like it listed"; outside the authorisation the same test is applied)

The rules are ordered; the first that matches gives the tract's action. Every tract gets exactly one (tested in
tests/test_decide.py). None of them says a place is safe: "routine" means nothing in the score or the record stands
out, and the page says so.

    python avgap_decide.py      # outputs/tract_actions.csv and outputs/county_insights.json, plus a summary
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
SCOPE = ["San Francisco", "Los Angeles"]

# (key, group, short label, what to do, why) in rule order. Groups: act = ask for something now, watch = keep an eye
# on it, opportunity = a candidate for the next service area, none = no call from this evidence.
ACTIONS = [
    ("review", "act", "Review with the operator",
     "Ask the operator for the location and circumstances of each collision here: a depot, a busy pick-up zone or one "
     "hard intersection can explain an excess.",
     "It filed more collisions in 2025–26 than the model expects for a place like it, beyond the range one unlucky "
     "quarter would explain."),
    ("evidence_first", "act", "Ask for evidence before service grows here",
     "Ask the operator for its own testing miles and incidents in places like this one before service expands into it.",
     "It ranks clearly above the typical listed tract, and nothing like it is in any filing, so no public record "
     "covers this kind of place yet."),
    ("ask_lookalikes", "act", "Ask for the record in its look-alikes",
     "Ask the operator for its incidents in the closest listed tracts below, which resemble this one.",
     "It ranks clearly above the typical listed tract. Similar places are listed, so a record exists that could "
     "speak to it."),
    ("monitor", "watch", "Monitor",
     "Re-check this tract in each quarterly filing.",
     "It ranks clearly above the typical listed tract, but its collision record so far is in line with the model."),
    ("low_unproven", "watch", "Lower score, no record for places like it",
     "Treat the low score as unconfirmed. A limited pilot or the operator's own testing data would add the record "
     "that is missing.",
     "The model puts it clearly below the typical listed tract, but nothing like it is listed, so no filing backs "
     "the score up yet."),
    ("candidate", "opportunity", "Lower-challenge candidate",
     "A candidate for the next service area: lower challenge than the typical listed tract, with similar places "
     "already listed.",
     "Its whole 90% range is below the typical listed tract, and places with a similar built environment are listed."),
    ("no_call", "none", "No call yet",
     "No recommendation from this evidence. Miles driven per tract, if operators reported them, would narrow the range.",
     "Its 90% range includes the typical listed tract, so the model cannot tell it apart."),
    ("routine", "none", "Routine review",
     "Nothing stands out. Keep it in the regular quarterly review.",
     "It is listed, does not rank clearly above the typical listed tract, and its record is not above what the model "
     "expects. That is not a safety rating."),
    ("outside", "none", "Outside the authorisation",
     "No decision is pending: the county is not in the 14 Aug 2026 authorisation.",
     "Service here would need a new CPUC authorisation first."),
    ("no_score", "none", "No score",
     "No recommendation: census or road data for this tract are missing.",
     "The crash model needs all 13 features."),
]
KEYS = [a[0] for a in ACTIONS]
GROUP = {a[0]: a[1] for a in ACTIONS}


def rule(listed, authorised, rng, record, like):
    """The action for one tract. rng: 'clearly above' / 'clearly below' / 'not distinguishable' / None;
    record: 'above' / 'in line' / 'below' / None; like: True when similar places are listed."""
    if rng is None:
        return "no_score"
    if listed:
        if record == "above":
            return "review"
        if rng == "clearly above":
            return "monitor"
        return "routine"
    if not authorised:
        return "outside"
    if rng == "clearly above":
        return "ask_lookalikes" if like else "evidence_first"
    if rng == "clearly below":
        return "candidate" if like else "low_unproven"
    return "no_call"


def tract_inputs(scores=None):
    """The four inputs of the rules for every tract (statewide), from the committed outputs."""
    from avgap_assurance import evidence_labels
    s, ref = evidence_labels(scores)
    ex = pd.read_csv(os.path.join(OUT, "tract_explanations.csv"), dtype={"GEOID": str},
                     usecols=["GEOID", "cpuc_collisions_2025_26", "expected_2025_26", "excess", "excess_lo",
                              "excess_hi"]).set_index("GEOID")
    s = s.join(ex, on="GEOID")
    s["listed"] = s.served_now.fillna(False).astype(bool)
    s["record"] = np.where(s.excess_lo > 1, "above", np.where(s.excess_hi < 1, "below", "in line"))
    s.loc[s.cpuc_collisions_2025_26.isna() | ~s.listed, "record"] = None
    # the map's analogue test (build_app / the page's wouldBe): fewer than 10% of 25 look-alikes listed, or far from
    # any listed tract, means nothing like it is listed; it is the Watch / Flag split for authorised tracts
    unlike = s.analogue_coverage.isna() | s.ood_distance.isna() | (s.analogue_coverage < 0.1) | (s.ood_distance > 2)
    auth_status = s.status.isin(["Watch", "Flag"])
    s["like"] = np.where(auth_status, s.status.eq("Watch"), ~unlike)
    s["evidence"] = s.evidence.where(s.risk_index.notna(), None)
    return s, ref


def actions(scores=None):
    s, ref = tract_inputs(scores)
    s["action"] = [rule(l, bool(a), (None if pd.isna(r) else r), rec, bool(k))
                   for l, a, r, rec, k in zip(s.listed, s.authorised_2026, s.evidence, s.record, s.like)]
    s["group"] = s.action.map(GROUP)
    return s, ref


def _families():
    meta = json.load(open(os.path.join(OUT, "place_model_explain.json"), encoding="utf-8"))
    return meta


def top_family(geoids):
    """For each tract, the factor family that raises its score most against the typical listed tract (nb 13's exact
    log-linear split), or None when no family raises it."""
    meta = _families()
    F, coef, ref = meta["features"], pd.Series(meta["coef"]), pd.Series(meta["reference"])
    ex = pd.read_csv(os.path.join(OUT, "tract_explanations.csv"), dtype={"GEOID": str}).set_index("GEOID").reindex(geoids)
    c = (ex[F] - ref[F]) * coef[F]
    fam = pd.DataFrame({name: c[feats].sum(axis=1, min_count=len(feats)) for name, feats in meta["families"].items()})
    best = fam.idxmax(axis=1, skipna=True)
    return best.where(fam.max(axis=1) > 0)


def insights(s=None):
    """Per county on the map: the counts behind its key-facts strip."""
    if s is None:
        s, _ = actions()
    out = {}
    for county in SCOPE:
        c = s[s.county == county]
        n = c.action.value_counts()
        pop = c.groupby("action").population.sum()
        above_unlisted = c[c.action.isin(["evidence_first", "ask_lookalikes"])]
        fam = top_family(c[c.evidence.eq("clearly above")].GEOID.tolist()).value_counts()
        out[county] = {
            "tracts": int(len(c)), "listed": int(c.listed.sum()),
            "actions": {k: int(n.get(k, 0)) for k in KEYS},
            "residents": {k: int(pop.get(k, 0)) for k in KEYS},
            "above_unlisted": int(len(above_unlisted)),
            "above_unlisted_residents": int(above_unlisted.population.sum()),
            "listed_with_record": int(c.record.notna().sum()),
            "top_family": None if fam.empty else fam.index[0],
            "top_family_tracts": None if fam.empty else int(fam.iloc[0]),
            "clearly_above": int(c.evidence.eq("clearly above").sum()),
        }
    return out


def run(write=True):
    s, ref = actions()
    ins = insights(s)
    if write:
        cols = ["GEOID", "county", "listed", "evidence", "record", "like", "action", "group"]
        s[cols].to_csv(os.path.join(OUT, "tract_actions.csv"), index=False)
        with open(os.path.join(OUT, "county_insights.json"), "w", encoding="utf-8") as fh:
            json.dump({"reference_index": ref, "counties": ins,
                       "rules": [{"key": k, "group": g, "label": lab} for k, g, lab, _, _ in ACTIONS]}, fh, indent=1)
    return s, ins


if __name__ == "__main__":
    s, ins = run()
    scope = s[s.county.isin(SCOPE)]
    print(pd.crosstab(scope.action, scope.county).reindex(KEYS).fillna(0).astype(int).to_string())
    for c, v in ins.items():
        print(f"{c}: {v['above_unlisted']} tracts clearly above typical and in no filing "
              f"({v['above_unlisted_residents']:,} residents); {v['actions']['review']} listed tracts above expected; "
              f"top driver among clearly-above tracts: {v['top_family']} ({v['top_family_tracts']} of {v['clearly_above']})")
