"""Apply the E1 decision gates. Gate values are the proposed ones - edit GATES to match what you agree on."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import latest_run_dir

GATES = {
    "g1_share_ge_040": 0.95,     # >=95% of GT boxes must have coverage >= 0.40 (valid+test)
    "g2_margin_vs_teacher": 0.05,  # within 5 points of teacher on the photos the teacher covers
    "g3_pass_rate": 0.80,        # overlay pass rate
    "g3_lost_diseased_max": 0.05,
    "g4_soil_leak_max": 0.10,
}
REPORT = ("valid", "val", "test")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def share(rows, col, thr=0.4):
    v = [float(r[col]) for r in rows if r.get(col, "") != ""]
    return (float(np.mean(np.array(v) >= thr)), len(v)) if v else (None, 0)


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def verdict(ok):
    return "PENDING" if ok is None else ("PASS" if ok else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--teacher-name", default="teacher")
    ap.add_argument("--roi", action="store_true",
                    help="mask is a region of interest for the color channel: gate on overlay ratings only (G3/G4); "
                         "box coverage is reported but not gated")
    a = ap.parse_args()
    run = a.run or latest_run_dir()

    boxes = read_csv(run / "boxes.csv")
    cands = [k[4:] for k in boxes[0] if k.startswith("cov_")]
    rep = [r for r in boxes if r["split"] in REPORT]

    ratings = []
    if (run / "ratings.csv").exists() and (run / "key.csv").exists():
        key = {r["id"]: r for r in read_csv(run / "key.csv")}
        for r in read_csv(run / "ratings.csv"):
            if r["pass"].strip() in ("0", "1"):
                tags = {t.strip() for t in r["tags"].split(";") if t.strip()}
                if "lost_foliage" in tags:          # ROI wording for live foliage wrongly excluded
                    tags.add("lost_diseased")
                ratings.append({**key[r["id"]], "pass": int(r["pass"]), "tags": tags})

    teacher_photos = None
    if a.teacher_name in cands:
        teacher_photos = {r["photo"] for r in boxes if r.get(f"cov_{a.teacher_name}", "") != ""}

    print(f"Run: {run}\nReporting set: {len(rep)} boxes in valid+test\n")
    print(f"{'cand':8} {'G1 share>=0.40':>15} {'G2 vs teacher':>16} {'G3 pass/lost':>16} {'G4 soil':>9}  overall")
    for c in cands:
        col = f"cov_{c}"
        s1, n1 = share(rep, col)
        g1 = None if s1 is None else s1 >= GATES["g1_share_ge_040"]

        g2, g2txt = None, "n/a"
        if teacher_photos and c != a.teacher_name:
            sub = [r for r in boxes if r["photo"] in teacher_photos]
            sc, _ = share(sub, col)
            st, _ = share(sub, f"cov_{a.teacher_name}")
            if sc is not None and st is not None:
                g2 = sc >= st - GATES["g2_margin_vs_teacher"]
                g2txt = f"{sc:.2f} vs {st:.2f}"

        rr = [x for x in ratings if x["candidate"] == c]
        g3 = g4 = None
        g3txt, g4txt = "unrated", "-"
        if rr:
            pr = np.mean([x["pass"] for x in rr])
            lost = np.mean(["lost_diseased" in x["tags"] for x in rr])
            soil = np.mean(["soil_leak" in x["tags"] for x in rr])
            g3 = bool(pr >= GATES["g3_pass_rate"] and lost <= GATES["g3_lost_diseased_max"])
            g4 = bool(soil <= GATES["g4_soil_leak_max"])
            g3txt, g4txt = f"{pr:.2f}/{lost:.2f} (n={len(rr)})", f"{soil:.2f}"

        if a.roi:
            flags = [g3, g4]
        else:
            flags = [g1, g2, g3, g4] if c != a.teacher_name else [g1, g3, g4]
        known = [f for f in flags if f is not None]
        overall = "PENDING" if len(known) < len(flags) else ("PASS" if all(known) else "FAIL")
        print(f"{c:8} {fmt(s1) + ' ' + verdict(g1):>15} {g2txt + ' ' + verdict(g2):>16} "
              f"{g3txt + ' ' + verdict(g3):>16} {g4txt + ' ' + verdict(g4):>9}  {overall}")

    print("\nDecision rule: if an index candidate passes everything, use the simpler one for the prototype "
          "(distillation becomes optional); if only the teacher passes, scope the teacher run; if none pass, rethink.")
    print("Caution: ~30 rated tiles is a small sample - treat G3/G4 as judgment calls, not significance tests.")


if __name__ == "__main__":
    main()