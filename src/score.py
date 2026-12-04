"""Per-part presence scoring. Each signal is one function returning a 0-1 score (or None if not applicable);
`config.yaml > scoring.signals` sets their weights (0 disables)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

import cv2
import numpy as np

from .register import edges, gray


@dataclass
class PartResult:
    name: str
    value: int
    status: str                      # PRESENT / ABSENT / UNCERTAIN
    score: float | None
    area_px: int
    reason: str = ""
    signals: dict[str, float | None] = field(default_factory=dict)
    raw: dict[str, float] = field(default_factory=dict)


class Dino:
    """DINOv2 dense patch tokens for a crop (weights downloaded once into the cache dir)."""

    def __init__(self, model_id: str, crop_px: int, cache_dir: str):
        import torch
        from transformers import AutoModel

        self.torch, self.px = torch, crop_px
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_id, cache_dir=cache_dir).eval().to(self.dev)
        self.patch = self.model.config.patch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def tokens(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(crop, (self.px, self.px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (self.torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - self.mean) / self.std
        with self.torch.inference_mode():
            t = self.model(pixel_values=x.to(self.dev)).last_hidden_state[0, 1:].cpu().numpy()
        g = self.px // self.patch
        t = t[-g * g:].reshape(g, g, -1)
        return t / np.linalg.norm(t, axis=2, keepdims=True)


def _dist(m: np.ndarray) -> np.ndarray:
    """Distance (px) of each True pixel to the nearest False pixel; 0 outside."""
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)


class PartContext:
    """Crops and masks for one part in the Real frame; DINO tokens are computed lazily and shared by signals."""

    def __init__(self, real: np.ndarray, cad_w: np.ndarray, labels: np.ndarray, value: int, areas: dict[int, int],
                 dino: Dino | None, cfg: dict):
        region = labels == value
        self.cfg, self.dino = cfg, dino
        self.area = int(region.sum())
        side = np.sqrt(self.area)
        er, ring_w = max(1, round(cfg["erode_frac"] * side)), max(3, round(cfg["ring_frac"] * side))
        ys, xs = np.nonzero(region)
        pad = ring_w + er + 2
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + pad
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(real.shape[1], cx + half + 1)), int(min(real.shape[0], cy + half + 1))
        self.real, self.cad = real[y0:y1, x0:x1], cad_w[y0:y1, x0:x1]
        reg = region[y0:y1, x0:x1]
        d_in, d_out = _dist(reg), _dist(~reg)  # distance to the region border, inside / outside
        self.inner = d_in > er if (d_in > er).any() else reg              # region minus misaligned edges
        self.outline = d_out <= er                                         # region incl. its boundary
        ring = (d_out > er) & (d_out <= er + ring_w)
        # Background = the surface the part is mounted on (largest neighbouring part) or unlabelled scene, not
        # sibling parts in the ring (e.g. a washer's own bolt head, which looks like the washer).
        lab = labels[y0:y1, x0:x1]
        touching = [u for u in np.unique(lab[ring]).tolist() if u not in (0, value)]
        host = max(touching, key=areas.get) if touching else 0
        others = (lab != 0) & (lab != host) & (lab != value)
        clean = ring & (_dist(~others) > er)
        self.ring = clean if clean.sum() >= 0.3 * ring.sum() else ring
        self.tol = max(2.0, cfg["edge_tol_frac"] * side)
        self.raw: dict[str, float] = {}
        self.siblings: list[PartContext] = []

    @cached_property
    def tok_real(self) -> np.ndarray:
        return self.dino.tokens(self.real)

    @cached_property
    def tok_cad(self) -> np.ndarray:
        return self.dino.tokens(self.cad)

    def pool(self, tok: np.ndarray, m: np.ndarray) -> np.ndarray | None:
        w = cv2.resize(m.astype(np.float32), tok.shape[1::-1], interpolation=cv2.INTER_AREA)
        if w.sum() < 1e-3:
            return None
        e = (tok * w[..., None]).sum((0, 1))
        return e / np.linalg.norm(e)


def semantic(c: PartContext) -> float | None:
    """DINOv2: is the Real region closer to the CAD part than the Real surroundings are?"""
    pr, pc, rr = c.pool(c.tok_real, c.inner), c.pool(c.tok_cad, c.inner), c.pool(c.tok_real, c.ring)
    if pr is None or pc is None or rr is None:
        return None
    c.raw["sem_part"], c.raw["sem_ring"] = float(pr @ pc), float(rr @ pc)
    return float(np.clip(0.5 + (pr @ pc - rr @ pc) / (2 * c.cfg["semantic_margin"]), 0, 1))


def structure(c: PartContext) -> float | None:
    """Edge overlap: fraction of the CAD part's edges that have a Real edge within `tol` px (chamfer recall)."""
    ec = edges(gray(c.cad)) > 0
    ec &= c.outline
    if ec.sum() < 10:
        return None
    dt = cv2.distanceTransform((~(edges(gray(c.real)) > 0)).astype(np.uint8), cv2.DIST_L2, 5)
    c.raw["edge_recall"] = float((dt[ec] <= c.tol).mean())
    return c.raw["edge_recall"]


def background(c: PartContext) -> float | None:
    """Does the Real region differ from the ring just outside it (DINOv2 distance)? Low => looks like background."""
    pr, rr = c.pool(c.tok_real, c.inner), c.pool(c.tok_real, c.ring)
    if pr is None or rr is None:
        return None
    c.raw["bg_dist"] = float(1 - pr @ rr)
    return float(np.clip(c.raw["bg_dist"] / c.cfg["background_scale"], 0, 1))


SIGNALS: dict[str, Callable[[PartContext], float | None]] = {
    "semantic": semantic, "structure": structure, "background": background}


def sibling_drop(c: PartContext) -> float | None:
    """How much less the part resembles its same-type siblings in Real than in CAD (cosine to the siblings' mean)."""
    def sim(tok: Callable[[PartContext], np.ndarray]) -> float | None:
        e, others = c.pool(tok(c), c.inner), [s.pool(tok(s), s.inner) for s in c.siblings]
        others = [o for o in others if o is not None]
        if e is None or len(others) < 2:
            return None
        m = np.mean(others, 0)
        return float(e @ m / np.linalg.norm(m))
    r, k = sim(lambda x: x.tok_real), sim(lambda x: x.tok_cad)
    if r is None or k is None:
        return None
    c.raw["sib_real"], c.raw["sib_cad"] = r, k
    return k - r


def consistency_gates(ctxs: dict[str, PartContext], cfg: dict) -> dict[str, float]:
    """Penalty-only sibling test: a part whose drop exceeds its family's median drop by more than `start` is scaled
    down linearly to 0 at `end`. Families need >= 3 judged members; with no clear majority nothing is penalised."""
    drops = {n: sibling_drop(c) for n, c in ctxs.items() if len(c.siblings) >= 2}
    gates = {}
    for n, d in drops.items():
        fam = [drops[m] for m in drops if family(m) == family(n) and drops[m] is not None]
        if d is None or len(fam) < 3:
            continue
        excess = d - float(np.median(fam))
        ctxs[n].raw["sib_excess"] = excess
        gates[n] = float(np.clip(1 - (excess - cfg["start"]) / (cfg["end"] - cfg["start"]), 0, 1))
    return gates


def family(name: str) -> str:
    """Part type from its name: trailing index removed ('large_washer_3' -> 'large_washer')."""
    return re.sub(r"[\W_]*\d+$", "", name.strip())


def score_parts(real: np.ndarray, cad_w: np.ndarray, mask_w: np.ndarray, parts: dict[str, int],
                dino: Dino | None, cfg: dict) -> list[PartResult]:
    """Score every JSON part on the Real image given the CAD image and mask warped into the Real frame."""
    min_area = cfg["min_area_frac"] * mask_w.size
    weights = {k: w for k, w in cfg["signals"].items() if w > 0 and k in SIGNALS}
    th = cfg["thresholds"]
    vals, counts = np.unique(mask_w, return_counts=True)
    areas = dict(zip(vals.tolist(), counts.tolist()))
    out, ctxs = [], {}
    for name, v in parts.items():
        area = areas.get(v, 0)
        if area == 0:
            out.append(PartResult(name, v, "UNCERTAIN", None, 0, "not visible in CAD view"))
        elif area < min_area:
            out.append(PartResult(name, v, "UNCERTAIN", None, area, "too small to judge"))
        else:
            ctxs[name] = PartContext(real, cad_w, mask_w, v, areas, dino, cfg)
    for name, ctx in ctxs.items():
        ctx.siblings = [c for n, c in ctxs.items() if n != name and family(n) == family(name)]
    gates = consistency_gates(ctxs, cfg["consistency"]) if cfg["consistency"]["enabled"] and dino else {}
    for name, ctx in ctxs.items():
        v, area = parts[name], ctx.area
        sig = {k: SIGNALS[k](ctx) for k in weights}
        used = {k: s for k, s in sig.items() if s is not None}
        score = sum(weights[k] * s for k, s in used.items()) / sum(weights[k] for k in used) if used else None
        if name in gates:
            sig["consistency"] = gates[name]
            score = None if score is None else score * gates[name]
        status = ("UNCERTAIN" if score is None else "PRESENT" if score >= th["present"]
                  else "ABSENT" if score <= th["absent"] else "UNCERTAIN")
        out.append(PartResult(name, v, status, score, area, "" if used else "no usable signal", sig, ctx.raw))
    return out
