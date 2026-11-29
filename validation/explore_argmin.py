"""Exploratory analysis (not preregistered): RECAL selection without the one-standard-error rule.

For every feasible run, the 'argmin' adaptation is the candidate with the lowest cross-validated
log-loss (the row flagged best=True in the selection table). Its held-out metrics are already in
the run file (K_<transform>+<calibration>), so no model is refitted. Differences against the
frozen model and Platt recalibration are summarised with a cluster bootstrap over hospitals
(eICU) or transfers (development databases).

Usage:  python validation/explore_argmin.py --results <results_dir>
Writes  <results_dir>/analysis/explore_argmin.csv and explore_argmin.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["logloss", "brier", "ece10", "slope", "auroc"]


def load(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        if not d.get("feasible", True) or "recal" not in d.get("info", {}):
            continue
        best = [r for r in d["info"]["recal"]["selection"]["table"] if r.get("best")]
        if not best:
            continue
        key = f"K_{best[0]['transform']}+{best[0]['calibration']}"
        m = d["metrics"]
        row = {"cluster": str(d.get("hospital") or d["task"].split("__xgb")[0]),
               "source": d.get("source", "control" if d["task"].startswith("mimicA") else "real"),
               "E": d["E"], "argmin": key[2:], "onese": "+".join(d["info"]["recal"]["selection"]["chosen"])}
        for mt in METRICS:
            for name, src in [("argmin", key), ("onese", "recal"), ("frozen", "F_frozen"), ("platt", "P_platt")]:
                row[f"{name}__{mt}"] = m[src][mt]
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_boot(df: pd.DataFrame, col: str, B: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    cl = df.cluster.unique()
    means = df.groupby("cluster")[col].mean()
    sizes = df.groupby("cluster").size()
    est = df[col].mean()
    bs = []
    for _ in range(B):
        pick = rng.choice(cl, len(cl), replace=True)
        bs.append(np.average(means[pick], weights=sizes[pick]))
    return est, np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = Path(a.results)
    df = load(res)
    out = []
    for (s, E), g in df.groupby(["source", "E"]):
        rec = {"source": s, "E": E, "runs": len(g), "clusters": g.cluster.nunique(),
               "share_argmin_differs": float((g.argmin != g.onese).mean())}
        for ref in ["frozen", "platt", "onese"]:
            for mt in ["logloss", "ece10"]:
                g = g.assign(_d=g[f"argmin__{mt}"] - g[f"{ref}__{mt}"])
                e, lo, hi = cluster_boot(g, "_d")
                rec[f"d_{mt}_vs_{ref}"] = round(e, 4)
                rec[f"d_{mt}_vs_{ref}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        rec["harm_vs_frozen"] = float((g["argmin__logloss"] - g["frozen__logloss"] > 0.005).mean())  # protocol v2 §5.1
        out.append(rec)
    o = pd.DataFrame(out)
    (res / "analysis").mkdir(exist_ok=True)
    o.to_csv(res / "analysis" / "explore_argmin.csv", index=False)
    (res / "analysis" / "explore_argmin.md").write_text(o.to_markdown(index=False))
    print(o.to_markdown(index=False))


if __name__ == "__main__":
    main()
