"""Leakage check for coverage-based gates: a mask that covers the whole image would score 100% on box coverage.
Prints how much of each photo each candidate calls canopy, plus the thresholds it used.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import latest_run_dir

REPORT = ("valid", "val", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    a = ap.parse_args()
    run = a.run or latest_run_dir()
    rows = list(csv.DictReader(open(run / "photos.csv", newline="", encoding="utf-8")))
    cands = [k[len("canopy_frac_"):] for k in rows[0] if k.startswith("canopy_frac_")]
    print(f"Run: {run}  ({len(rows)} photos)\n")
    pcts = [0, 10, 25, 50, 75, 90, 100]
    print(f"{'cand':8} {'group':8} {'n':>4}  " + " ".join(f"p{p:<4}" for p in pcts) + "  >0.90  <0.20")
    for c in cands:
        for g, fn in (("train", lambda r: r["split"] == "train"), ("report", lambda r: r["split"] in REPORT)):
            v = np.array([float(r[f"canopy_frac_{c}"]) for r in rows if fn(r) and r[f"canopy_frac_{c}"] != ""])
            if not len(v):
                continue
            q = np.percentile(v, pcts)
            print(f"{c:8} {g:8} {len(v):>4}  " + " ".join(f"{x:5.2f}" for x in q) +
                  f"  {int((v > 0.9).sum()):>5}  {int((v < 0.2).sum()):>5}")
        t = np.array([float(r[f"thr_{c}"]) for r in rows if r.get(f"thr_{c}", "") != ""])
        if len(t):
            print(f"{'':8} threshold used: min {t.min():.3f}  median {np.median(t):.3f}  max {t.max():.3f}")
    print("\nReading it: canopy fractions near 1.0 on photos that visibly contain soil mean the mask is leaking, "
          "and a high box-coverage score then says little. The overlay ratings (soil_leak tag) are the real check.")


if __name__ == "__main__":
    main()