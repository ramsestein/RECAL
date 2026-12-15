"""Selection analyses on stored runs (Amendment B2; not part of the preregistered endpoints).

From the selection table (CV log-loss and SE of every candidate) and the held-out metrics of
every candidate (comparators K_<transform>+<calibration>) stored in each run, without
refitting anything:

1. choice frequencies of RECAL's actual rule (frozen simplicity order + 1-SE);
2. ablation: the same rule restricted to the four recalibration-only candidates
   (identity + none / intercept / logistic / isotonic);
3. sensitivity of the simplicity order: an order by number of fitted parameters
   (identity first, recalibrations by number of output parameters, then designed
   transformations) and no 1-SE rule (argmin);
4. stability of the nested estimate: share of outer folds that chose the final candidate.

Differences in held-out log-loss against the frozen model, Platt recalibration and RECAL's
actual choice are summarised with a cluster bootstrap over hospitals (eICU-CRD) or transfers
(development databases). Harm = held-out log-loss worse than the frozen model by > 0.005.

Usage:  python validation/analyse_selection.py --results <results_dir>
Writes  <results_dir>/analysis/selection_{rules,frequencies,stability}.csv and selection.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CALS = ["none", "intercept", "logistic", "isotonic"]
TRANS = ["identity", "designed", "designed_drift"]
FROZEN_ORDER = [(t, c) for c in CALS[:3] for t in TRANS] + [(t, "isotonic") for t in TRANS]
PARAM_ORDER = [("identity", c) for c in CALS] + [(t, c) for t in TRANS[1:] for c in CALS]
RULES = {
    "recal_actual": dict(order=FROZEN_ORDER, one_se=True, subset=None),
    "recalibration_only": dict(order=FROZEN_ORDER, one_se=True, subset={("identity", c) for c in CALS}),
    "parameter_order": dict(order=PARAM_ORDER, one_se=True, subset=None),
    "argmin": dict(order=FROZEN_ORDER, one_se=False, subset=None),
}
HARM = 0.005


def choose(table, order, one_se, subset):
    rows = {(r["transform"], r["calibration"]): r for r in table}
    cands = [c for c in order if c in rows and (subset is None or c in subset)
             and np.isfinite(rows[c]["cv_logloss"])]
    if not cands:
        return None
    best = min(cands, key=lambda c: rows[c]["cv_logloss"])
    if not one_se:
        return best
    se = rows[best]["se"] if np.isfinite(rows[best]["se"]) else 0.0
    thr = rows[best]["cv_logloss"] + se
    return next(c for c in cands if rows[c]["cv_logloss"] <= thr)


def load(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, stab = [], []
    for f in sorted((results / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        rec = d.get("info", {}).get("recal", {})
        if not d.get("feasible", True) or "selection" not in rec or not rec["selection"]:
            continue
        sel, m = rec["selection"], d["metrics"]
        base = {"cluster": str(d.get("hospital")), "source": d.get("source"), "E": d["E"],
                "frozen": m["F_frozen"]["logloss"], "platt": m["P_platt"]["logloss"], "recal": m["recal"]["logloss"]}
        for name, kw in RULES.items():
            c = choose(sel["table"], **kw)
            key = f"K_{c[0]}+{c[1]}" if c else None
            if key and key in m and "logloss" in m[key]:
                rows.append({**base, "rule": name, "choice": f"{c[0]}+{c[1]}", "logloss": m[key]["logloss"],
                             "matches_stored_choice": "+".join(sel["chosen"]) == f"{c[0]}+{c[1]}"})
        est = rec.get("estimate") or {}
        if est.get("available") and est.get("outer_choices"):
            final = "+".join(sel["chosen"])
            stab.append({**{k: base[k] for k in ("cluster", "source", "E")},
                         "stability": float(np.mean([c == final for c in est["outer_choices"]]))})
    return pd.DataFrame(rows), pd.DataFrame(stab)


def cluster_boot(df, col, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("cluster")[col].agg(["mean", "size"])
    bs = [np.average(g["mean"].to_numpy()[i], weights=g["size"].to_numpy()[i])
          for i in (rng.integers(len(g), size=len(g)) for _ in range(B))]
    return df[col].mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    res = Path(ap.parse_args().results)
    df, stab = load(res)
    out = res / "analysis"
    out.mkdir(exist_ok=True)
    rules = []
    for (s, E, rule), g in df.groupby(["source", "E", "rule"]):
        rec = {"source": s, "E": E, "rule": rule, "runs": len(g), "clusters": g.cluster.nunique(),
               "harm_vs_frozen": float((g.logloss - g.frozen > HARM).mean())}
        if rule == "recal_actual":
            rec["reproduces_stored_choice"] = float(g.matches_stored_choice.mean())
        for ref in ("frozen", "platt", "recal"):
            e, lo, hi = cluster_boot(g.assign(_d=g.logloss - g[ref]), "_d")
            rec[f"d_vs_{ref}"] = round(e, 4)
            rec[f"d_vs_{ref}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        rules.append(rec)
    rules = pd.DataFrame(rules)
    freq = (df[df.rule == "recal_actual"].groupby(["source", "E", "choice"]).size()
            .groupby(level=[0, 1]).transform(lambda x: x / x.sum()).rename("share").reset_index()
            .sort_values(["source", "E", "share"], ascending=[True, True, False]))
    st = (stab.groupby(["source", "E"]).stability.agg(["mean", "median", "count"]).reset_index()
          if len(stab) else pd.DataFrame())
    rules.to_csv(out / "selection_rules.csv", index=False)
    freq.to_csv(out / "selection_frequencies.csv", index=False)
    st.to_csv(out / "selection_stability.csv", index=False)
    md = ["# Selection analyses (Amendment B2, not preregistered)", "", "## Rules", "",
          rules.to_markdown(index=False), "", "## Choice frequencies (RECAL's rule)", "",
          freq.to_markdown(index=False), "", "## Stability of the nested estimate", "",
          st.to_markdown(index=False) if len(st) else "(no outer choices stored)"]
    (out / "selection.md").write_text("\n".join(md))
    print("\n".join(md[:5]))


if __name__ == "__main__":
    main()
