"""Debug: Real vs warped-CAD crops for given mask values with the warped outline. usage: out_dir real cad mask json values..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

res, real_p, cad_p, mask_p, out = Path(sys.argv[1]), *sys.argv[2:6]
H = np.array(json.loads((res / "results.json").read_text())["registration"]["H"])
real, cad = cv2.imread(real_p), cv2.imread(cad_p)
mask = cv2.warpPerspective(cv2.imread(mask_p)[..., 2], H, real.shape[1::-1], flags=cv2.INTER_NEAREST)
cad = cv2.warpPerspective(cad, H, real.shape[1::-1])
tiles = []
for v in map(int, sys.argv[6:]):
    m = (mask == v).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + np.argmax(st[1:, 4])
    x, y, w, h = st[i, :4]
    p = max(w, h)
    sl = np.s_[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
    row = []
    for im in (real, cad):
        c = im[sl].copy()
        cs, _ = cv2.findContours(m[sl], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(c, cs, -1, (0, 0, 255), 2)
        row.append(cv2.resize(c, (300, int(300 * c.shape[0] / c.shape[1]))))
    t = np.hstack(row)
    cv2.putText(t, str(v), (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    tiles.append(cv2.resize(t, (600, 300)))
cv2.imwrite(out, np.vstack(tiles))
