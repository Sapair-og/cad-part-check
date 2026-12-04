"""Step 0: inspect dataset images, masks and JSON maps."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(sys.argv[1])
dbg = Path(sys.argv[2])
dbg.mkdir(parents=True, exist_ok=True)
for case in sorted(p for p in root.iterdir() if p.is_dir()):
    print(f"== {case.name}")
    for f in sorted(case.iterdir()):
        if f.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg"}:
            im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            ch = 1 if im.ndim == 2 else im.shape[2]
            print(f"  {f.name}: {im.dtype} {im.shape} ch={ch} aspect={im.shape[1]/im.shape[0]:.3f}")
    m = cv2.imread(str(case / "Mask_00_00.bmp"), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        print("  mask channel-equal:", [bool((m[..., 0] == m[..., i]).all()) for i in range(m.shape[2])])
        cols, cnt = np.unique(m.reshape(-1, m.shape[2]), axis=0, return_counts=True)
        print("  unique colours:", len(cols))
        for c, n in sorted(zip(map(tuple, cols), cnt), key=lambda t: -t[1])[:40]:
            print("   ", c, n)
    else:
        u, n = np.unique(m, return_counts=True)
        print("  unique:", dict(zip(u.tolist(), n.tolist())))
    js = json.loads((case / "0000.json").read_text())
    for k, v in js.items():
        print(f"  json key {k}: {len(v)} parts, values {[p['StencilValue'] for p in v]}")
    imgs = [cv2.imread(str(case / n)) for n in ("BG_00.png", "FG_00.png")]
    mk = m if m.ndim == 2 else m[..., 2]
    mv = cv2.applyColorMap((mk.astype(np.float32) * 255 / max(1, mk.max())).astype(np.uint8), cv2.COLORMAP_JET)
    mv[mk == 0] = 0
    imgs.append(mv)
    h = 600
    row = np.hstack([cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs])
    cv2.imwrite(str(dbg / f"{case.name}_preview.jpg"), row)
    for extra in sorted(case.glob("BG_00_TestImage*.png")):
        i = cv2.imread(str(extra))
        cv2.imwrite(str(dbg / f"{case.name}_{extra.stem}.jpg"), cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)))

