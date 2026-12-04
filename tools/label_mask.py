"""Debug: draw each mask value's connected components with value labels."""
import sys
from pathlib import Path

import cv2
import numpy as np

case, out = Path(sys.argv[1]), Path(sys.argv[2])
mask = cv2.imread(str(case / "Mask_00_00.bmp"))[..., 2]
rng = np.random.default_rng(0)
vis = np.zeros((*mask.shape, 3), np.uint8)
for v in np.unique(mask)[1:]:
    vis[mask == v] = rng.integers(60, 255, 3)
for v in np.unique(mask)[1:]:
    n, lab, st, cen = cv2.connectedComponentsWithStats((mask == v).astype(np.uint8))
    comps = sorted(((st[i, 4], cen[i]) for i in range(1, n)), key=lambda t: -t[0])
    print(v, "components:", n - 1, "areas:", [int(a) for a, _ in comps[:6]])
    for a, c in comps[:3]:
        if a > 30:
            cv2.putText(vis, str(v), (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
cv2.imwrite(str(out), cv2.resize(vis, None, fx=0.4, fy=0.4))
