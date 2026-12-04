"""Dataset discovery and loading (images, label mask, part map)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class SampleSpec:
    name: str
    real: Path
    cad: Path
    mask: Path
    parts: Path


@dataclass
class Sample:
    name: str
    real: np.ndarray            # BGR uint8, Real frame
    cad: np.ndarray             # BGR uint8, CAD frame
    cad_alpha: np.ndarray       # uint8 0/255 object silhouette in CAD frame
    mask: np.ndarray            # int32 part labels in CAD frame (cleaned)
    parts: dict[str, int]       # part name -> label value


def _one(d: Path, pattern: str) -> Path | None:
    hits = sorted(p for p in d.glob(pattern) if p.suffix.lower() in IMG_EXT | {".json"})
    return hits[0] if hits else None


def discover(data_dir: Path) -> list[SampleSpec]:
    """Find samples in either layout.

    A) `<name>_Real.*`, `<name>_CAD.png`, `<name>_Mask.png`, `<name>_PartNamesToPixelMap.json`
    B) a folder with `FG_*.png` (CAD), `Mask_*.bmp`, one `*.json` and one or more `BG_*.png` real photos;
       every real photo becomes its own sample against the shared CAD/mask.
    """
    specs: list[SampleSpec] = []
    for d in sorted({data_dir, *(p for p in data_dir.rglob("*") if p.is_dir())}):
        for real in sorted(d.glob("*_Real.*")):
            n = real.name.rsplit("_Real", 1)[0]
            cad, mask, js = _one(d, f"{n}_CAD.*"), _one(d, f"{n}_Mask.*"), _one(d, f"{n}_PartNamesToPixelMap.json")
            if cad and mask and js:
                specs.append(SampleSpec(n, real, cad, mask, js))
        cad, mask, js = _one(d, "FG_*"), _one(d, "Mask_*"), _one(d, "*.json")
        if cad and mask and js:
            for real in sorted(p for p in d.glob("BG_*") if p.suffix.lower() in IMG_EXT):
                specs.append(SampleSpec(f"{d.name}_{real.stem}", real, cad, mask, js))
    return specs


def _pack(v: int | list[int]) -> int:
    return int(v) if isinstance(v, (int, float)) else (int(v[0]) << 16) | (int(v[1]) << 8) | int(v[2])


def decode_mask(m: np.ndarray) -> np.ndarray:
    """Label image -> int32. A colour mask with a single used channel (or equal channels) is read from that
    channel; otherwise RGB triplets are packed as R<<16|G<<8|B (matching `_pack`)."""
    if m.ndim == 2:
        return m.astype(np.int32)
    b, g, r = (m[..., i].astype(np.int32) for i in range(3))
    used = [c for c in (r, g, b) if c.any()]
    if len(used) <= 1 or ((r == g).all() and (g == b).all()):
        return used[0] if used else r
    return (r << 16) | (g << 8) | b


def load_parts(path: Path) -> dict[str, int]:
    """Accepts {name: value}, [{Name, StencilValue}], or {anything: [{Name, StencilValue}]}."""
    js = json.loads(path.read_text())
    if isinstance(js, dict) and len(js) == 1 and isinstance(next(iter(js.values())), list):
        js = next(iter(js.values()))
    if isinstance(js, list):
        js = {p["Name"]: p["StencilValue"] for p in js}
    return {k: _pack(v) for k, v in js.items()}


def clean_mask(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop stencil speckle: per label, remove connected components smaller than `min_px`."""
    out = np.zeros_like(mask)
    for v in np.unique(mask):
        if v == 0:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((mask == v).astype(np.uint8), connectivity=8)
        keep = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= min_px)
        keep = keep[keep > 0]
        out[np.isin(lab, keep)] = v
    return out


def load(spec: SampleSpec, speckle_area_frac: float) -> Sample:
    """Read all files of a sample; raises on unreadable/mismatched inputs."""
    real = cv2.imread(str(spec.real), cv2.IMREAD_COLOR)
    cad4 = cv2.imread(str(spec.cad), cv2.IMREAD_UNCHANGED)
    raw = cv2.imread(str(spec.mask), cv2.IMREAD_UNCHANGED)
    if real is None or cad4 is None or raw is None:
        raise IOError(f"unreadable image in {spec}")
    cad = cad4[..., :3] if cad4.ndim == 3 else cv2.cvtColor(cad4, cv2.COLOR_GRAY2BGR)
    alpha = cad4[..., 3] if cad4.ndim == 3 and cad4.shape[2] == 4 else None
    if alpha is None or alpha.min() > 127:  # no usable alpha: object = non-black render pixels
        alpha = cv2.morphologyEx((cad.max(2) > 8).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15)))
    mask = decode_mask(raw)
    if mask.shape != cad.shape[:2]:
        raise ValueError(f"mask {mask.shape} and CAD {cad.shape[:2]} sizes differ")
    mask = clean_mask(mask, max(1, int(speckle_area_frac * mask.size)))
    return Sample(spec.name, real, cad, alpha, mask, load_parts(spec.parts))
