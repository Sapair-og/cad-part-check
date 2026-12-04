"""Debug: montage of per-part crops (real vs CAD) to establish ground truth by eye."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

case, out = Path(sys.argv[1]), Path(sys.argv[2])
mask = cv2.imread(str(case / "Mask_00_00.bmp"))[..., 2]
parts = list(json.loads((case / "0000.json").read_text()).values())[0]
reals = sorted(case.glob("BG_00*.png"))
imgs = [cv2.imread(str(p)) for p in reals] + [cv2.imread(str(case / "FG_00.png"))]
tiles = []
for p in parts:
    ys, xs = np.nonzero(mask == p["StencilValue"])
    if len(xs) < 2000 or len(xs) > 500000:
        continue
    pad = 40
    y0, y1, x0, x1 = max(0, ys.min() - pad), ys.max() + pad, max(0, xs.min() - pad), xs.max() + pad
    row = [cv2.resize(im[y0:y1, x0:x1], (160, 160)) for im in imgs]
    lab = np.zeros((160, 220, 3), np.uint8)
    cv2.putText(lab, p["Name"][-18:], (4, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(np.hstack([lab] + row))
cv2.imwrite(str(out), np.vstack(tiles))
print([r.name for r in reals] + ["FG_00.png"])
