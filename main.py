"""CAD vs Real part-presence check.

    python main.py --data data --out outputs [--manual] [--sample NAME]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src import io, register, score, viz  # noqa: E402

log = logging.getLogger("main")


def run_sample(spec: io.SampleSpec, cfg: dict, out_dir: Path, dino: score.Dino | None, points_dir: Path,
               manual: bool) -> list[score.PartResult]:
    """Register, score and visualise one sample; writes everything into `out_dir/<name>/`."""
    s = io.load(spec, cfg["mask"]["speckle_area_frac"])
    in_mask = set(np.unique(s.mask).tolist())
    log.info("%s: %d parts in JSON, %d not visible in cleaned mask, mask values not in JSON: %s", s.name,
             len(s.parts), sum(v not in in_mask for v in s.parts.values()), sorted(in_mask - {0} - set(s.parts.values())))
    o = out_dir / s.name
    o.mkdir(parents=True, exist_ok=True)

    reg = register.register(s.cad, s.cad_alpha, s.real, cfg["registration"], points_dir / f"{s.name}_points.json", manual)
    shape = s.real.shape[:2]
    cad_w, alpha_w = register.warp(reg, s.cad, shape), register.warp(reg, s.cad_alpha, shape)
    mask_w = register.warp(reg, s.mask, shape, nearest=True)
    # CAD pasted over the photo: parts on the silhouette are then compared against the same real context
    cad_on_real = np.where(alpha_w[..., None] > 127, cad_w, s.real)
    results = score.score_parts(s.real, cad_on_real, mask_w, s.parts, dino, cfg["scoring"])
    log.info("%s: scored, rendering outputs", s.name)

    w = cfg["viz"]["width"]
    save = lambda name, rgb: cv2.imwrite(str(o / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # noqa: E731
    present = [r for r in results if r.status == "PRESENT"]
    flagged = [r for r in results if r.status in ("ABSENT", "UNCERTAIN") and r.score is not None]
    save("registration.png", viz.registration_check(s.real, cad_w, alpha_w, reg, w))
    save("present_on_real.png", viz.annotate(s.real, mask_w, present, f"{s.name}: PRESENT parts on Real", w))
    save("present_on_cad.png", viz.annotate(s.cad, s.mask, present, f"{s.name}: PRESENT parts on CAD", w))
    save("absent_on_real.png", viz.annotate(s.real, mask_w, flagged,
                                            f"{s.name}: ABSENT / UNCERTAIN parts (CAD outline on Real)", w, "dashed"))
    viz.summary(s.name, s.real, s.cad, mask_w, results, reg, str(o / "summary.png"))

    rows = [{"part": r.name, "value": r.value, "status": r.status,
             "score": None if r.score is None else round(r.score, 4), "area_px": r.area_px, "reason": r.reason,
             **{k: None if v is None else round(v, 4) for k, v in r.signals.items()},
             **{k: round(v, 4) for k, v in r.raw.items()}} for r in results]
    meta = {"sample": s.name, "real": str(spec.real), "registration": {
        "method": reg.method, "edge_cost_px": round(reg.cost, 3), "inliers": reg.inliers,
        "candidates": {k: round(v, 3) for k, v in reg.candidates.items()}, "H": reg.H.round(6).tolist()}}
    (o / "results.json").write_text(json.dumps({**meta, "parts": rows}, indent=1))
    write_csv(o / "results.csv", rows)
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows; columns are the union of keys in first-seen order."""
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--manual", action="store_true", help="click CAD/Real point pairs; saved to data/<name>_points.json")
    ap.add_argument("--sample", help="process only this sample name")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(a.config.read_text())

    specs = [sp for sp in io.discover(a.data) if not a.sample or sp.name == a.sample]
    log.info("found %d samples: %s", len(specs), [sp.name for sp in specs])
    dino = None
    if any(k in score.SIGNALS and k != "structure" and w > 0 for k, w in cfg["scoring"]["signals"].items()):
        try:
            dino = score.Dino(cfg["model"]["dino"], cfg["model"]["crop_px"], str(ROOT / cfg["model"]["cache_dir"]))
        except Exception as e:
            log.error("DINOv2 unavailable (%s); disabling semantic/background signals", e)
            cfg["scoring"]["signals"] = {k: (w if k == "structure" else 0) for k, w in cfg["scoring"]["signals"].items()}

    overview = []
    for sp in specs:
        try:
            res = run_sample(sp, cfg, a.out, dino, a.data, a.manual)
            overview += [{"sample": sp.name, "part": r.name, "status": r.status,
                          "score": None if r.score is None else round(r.score, 4)} for r in res if r.score is not None]
            log.info("%s done: %s", sp.name, {st: sum(r.status == st for r in res) for st in viz.COLORS})
        except Exception:
            log.exception("sample %s failed; continuing", sp.name)
    if overview:
        a.out.mkdir(parents=True, exist_ok=True)
        write_csv(a.out / "all_results.csv", overview)


if __name__ == "__main__":
    main()
