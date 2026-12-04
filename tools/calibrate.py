"""Print per-part signals next to by-eye ground truth, to choose weights/thresholds (see README)."""
import csv
import sys
from pathlib import Path

# Ground truth established by inspecting crops (tools/crops.py). Unlisted visible parts are present.
ABSENT = {
    "TestCase1_BG_00_TestImage": {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"},
    "TestCase1_BG_00_TestImage3": {"hex nut style 1 gradeab_iso-7_BRep_1.017"},
    "TestCase2_BG_00": {"Bolts_M8_1", "Bolts_M8_2"},
}
DISPLACED = {"TestCase1_BG_00_TestImage2": {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"}}

out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
cols = ["semantic", "structure", "consistency", "score", "sem_part", "sem_ring", "edge_recall", "sib_excess"]
print(f"{'sample':28s} {'part':26s} {'gt':9s} " + " ".join(f"{c[:8]:>8s}" for c in cols) + "  status")
for f in sorted(out.glob("*/results.csv")):
    s = f.parent.name
    for r in csv.DictReader(open(f)):
        if not r["score"]:
            continue
        gt = "ABSENT" if r["part"] in ABSENT.get(s, ()) else "DISPLACED" if r["part"] in DISPLACED.get(s, ()) else "present"
        vals = " ".join(f"{float(r[c]):8.3f}" if r.get(c) else f"{'-':>8s}" for c in cols)
        print(f"{s[-28:]:28s} {r['part'][-26:]:26s} {gt:9s} {vals}  {r['status']}")
