"""Result images: part overlays with leader-line labels, registration check, summary panel."""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .register import Registration  # noqa: E402
from .score import PartResult  # noqa: E402

COLORS = {"PRESENT": (46, 204, 64), "ABSENT": (230, 40, 40), "UNCERTAIN": (255, 170, 0)}  # RGB
_FONT = font_manager.findfont("DejaVu Sans")
_FONT_B = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def short(name: str, n: int = 26) -> str:
    """Readable label for long CAD names: keep head and the distinguishing tail."""
    return name if len(name) <= n else f"{name[: n - 11].rstrip()}…{name[-10:]}"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_FONT_B if bold else _FONT, size)


def _contours(region: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2) for c in cs if len(c) > 2]


def _dashed(d: ImageDraw.ImageDraw, pts: np.ndarray, color, width: int, dash: float = 9.0) -> None:
    pts = np.vstack([pts, pts[:1]]).astype(float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pos = np.concatenate([[0], np.cumsum(seg)])
    on = (pos // dash) % 2 == 0
    for i in range(len(pts) - 1):
        if on[i]:
            d.line([tuple(pts[i]), tuple(pts[i + 1])], fill=color, width=width)


def _anchor(region: np.ndarray) -> tuple[int, int]:
    """Most interior pixel of the region (always inside, unlike the centroid of a ring-shaped washer)."""
    dt = cv2.distanceTransform(np.pad(region.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return int(x), int(y)


def _spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Move sorted label y's apart by at least `gap`, kept within [lo, hi]."""
    out = list(ys)
    for i in range(len(out)):
        out[i] = max(out[i], lo if i == 0 else out[i - 1] + gap)
    if out and out[-1] > hi:
        out[-1] = hi
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    return out


def annotate(img: np.ndarray, mask: np.ndarray, items: list[PartResult], title: str, width: int,
             style: str = "fill") -> np.ndarray:
    """Draw `items` (mask values in `mask`, same frame as `img`) filled+outlined (`fill`) or dashed+hatched
    (`dashed`), each labelled `name  score` in a side margin with a leader line. Returns RGB."""
    s = width / img.shape[1]
    base = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = cv2.resize(mask.astype(np.float32), base.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(np.int32)
    if style == "dashed":
        base = (base * 0.75).astype(np.uint8)
    items = sorted(items, key=lambda r: -r.area_px)
    yy, xx = np.mgrid[: base.shape[0], : base.shape[1]]
    hatch = ((xx + yy) // 5) % 3 == 0
    for r in items:
        reg = m == r.value
        col = np.array(COLORS[r.status], float)
        if style == "fill":  # large host parts get a light tint so the small parts on them stay visible
            a = 0.12 if reg.mean() > 0.05 else 0.4
            base[reg] = ((1 - a) * base[reg] + a * col).astype(np.uint8)
        else:
            base[reg & hatch] = col.astype(np.uint8)

    header, fs = 64, 17
    font = _font(fs)
    texts = {r.name: f"{short(r.name)}  {r.score:.2f}" if r.score is not None else short(r.name) for r in items}
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    margin = int(max([200] + [probe.textlength(t, font=font) + 40 for t in texts.values()]))
    H, W = base.shape[:2]
    canvas = Image.new("RGB", (W + 2 * margin, H + header + 10), (250, 250, 250))
    canvas.paste(Image.fromarray(base), (margin, header))
    d = ImageDraw.Draw(canvas)
    d.text((14, 12), title, font=_font(22, True), fill=(20, 20, 20))
    lx = canvas.width - 14
    for st in reversed(list(COLORS)):
        if any(r.status == st for r in items):
            w = d.textlength(st, font=_font(15)) + 30
            lx -= w
            d.rectangle([lx, 22, lx + 18, 40], fill=COLORS[st], outline=(0, 0, 0))
            d.text((lx + 24, 21), st, font=_font(15), fill=(20, 20, 20))
            lx -= 14

    labels = []
    for r in items:
        reg = m == r.value
        if not reg.any():
            continue
        for c in _contours(reg):
            pts = c + (margin, header)
            if style == "fill":
                d.line([tuple(p) for p in np.vstack([pts, pts[:1]])], fill=COLORS[r.status], width=3)
            else:
                _dashed(d, pts, COLORS[r.status], 3)
        ax, ay = _anchor(reg)
        labels.append((r, ax + margin, ay + header, ax < W / 2))
    for left in (True, False):
        side = sorted((l for l in labels if l[3] == left), key=lambda l: l[2])
        ys = _spread([l[2] for l in side], fs + 10, header + fs, header + H - fs)
        for (r, ax, ay, _), y in zip(side, ys):
            txt = texts[r.name]
            tw = d.textlength(txt, font=font)
            tx = margin - 12 - tw if left else margin + W + 12
            ex = margin - 6 if left else margin + W + 6
            d.line([(ax, ay), (ex, y)], fill=(30, 30, 30), width=2)
            d.ellipse([ax - 4, ay - 4, ax + 4, ay + 4], fill=COLORS[r.status], outline=(0, 0, 0))
            d.text((tx, y - fs / 2 - 2), txt, font=font, fill=(15, 15, 15))
    return np.asarray(canvas)


def registration_check(real: np.ndarray, cad_w: np.ndarray, alpha_w: np.ndarray, reg: Registration,
                       width: int) -> np.ndarray:
    """Real with the warped CAD blended at 50% inside the CAD silhouette, its outline, and inlier keypoints. RGB."""
    s = width / real.shape[1]
    r, c, a = (cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for x in (real, cad_w, alpha_w))
    out = r.copy()
    inside = a > 127
    out[inside] = (0.5 * r[inside] + 0.5 * c[inside]).astype(np.uint8)
    cs, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (255, 0, 255), 2)
    for x, y in reg.pts_real * s:
        cv2.circle(out, (int(x), int(y)), 3, (0, 255, 255), -1)
    cv2.putText(out, f"{reg.method}  edge cost {reg.cost:.2f}px  inliers {reg.inliers}", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(out, f"{reg.method}  edge cost {reg.cost:.2f}px  inliers {reg.inliers}", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _status_overlay(real: np.ndarray, mask_w: np.ndarray, results: list[PartResult], width: int) -> np.ndarray:
    s = width / real.shape[1]
    out = cv2.cvtColor(cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = cv2.resize(mask_w.astype(np.float32), out.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(np.int32)
    for r in sorted((r for r in results if r.score is not None), key=lambda r: -r.area_px):
        reg = m == r.value
        a = 0.15 if reg.mean() > 0.05 else 0.5
        out[reg] = ((1 - a) * out[reg] + a * np.array(COLORS[r.status])).astype(np.uint8)
        cs, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, COLORS[r.status], 2)
    return out


def summary(name: str, real: np.ndarray, cad: np.ndarray, mask_w: np.ndarray, results: list[PartResult],
            reg: Registration, path: str) -> None:
    """One 1600px-wide panel: Real | CAD | status overlay, and the per-part results table."""
    judged = sorted((r for r in results if r.score is not None),
                    key=lambda r: (["ABSENT", "UNCERTAIN", "PRESENT"].index(r.status), r.name))
    hidden = len(results) - len(judged)
    fig_h = 4.6 + 0.27 * (len(judged) + 1) + 0.5
    fig = plt.figure(figsize=(16, fig_h), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[4.6, fig_h - 4.6], hspace=0.08, wspace=0.03,
                          left=0.01, right=0.99, top=1 - 0.55 / fig_h, bottom=0.01)
    panels = [("Real", cv2.cvtColor(real, cv2.COLOR_BGR2RGB)), ("CAD", cv2.cvtColor(cad, cv2.COLOR_BGR2RGB)),
              ("Overlay (status on Real)", _status_overlay(real, mask_w, results, 800))]
    for i, (t, im) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(cv2.resize(im, (800, int(800 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA))
        ax.set_title(t, fontsize=14, fontweight="bold")
        ax.axis("off")
    n_abs = sum(r.status == "ABSENT" for r in judged)
    n_unc = sum(r.status == "UNCERTAIN" for r in judged)
    fig.suptitle(f"{name}   |   {len(judged) - n_abs - n_unc} present, {n_abs} absent, {n_unc} uncertain   |   "
                 f"registration: {reg.method} ({reg.cost:.2f}px)", fontsize=15, fontweight="bold")
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    sigs = [k for k in dict.fromkeys(k for r in judged for k in r.signals)]  # enabled signals only
    cols = ["Part", "Status", "Score", *(k.capitalize() for k in sigs), "Area (px)"]
    f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    rows = [[r.name, r.status, f(r.score), *(f(r.signals.get(k)) for k in sigs), f"{r.area_px:,}"] for r in judged]
    if rows:
        tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center",
                      colWidths=list(np.array(w := [3.4, 1.2, 1.0, *([1.1] * len(sigs)), 1.2]) * 0.96 / sum(w)))
        tb.auto_set_font_size(False)
        tb.set_fontsize(11)
        tb.scale(1, 1.45)
        for (i, j), cell in tb.get_celld().items():
            if i == 0:
                cell.set_facecolor("#333333")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif j == 1:
                cell.set_facecolor(np.array(COLORS[rows[i - 1][1]]) / 255 * 0.55 + 0.45)
    if hidden:
        ax.text(0.5, 0.0, f"{hidden} other JSON parts are hidden or too small in this CAD view (UNCERTAIN; see results.csv)",
                ha="center", va="bottom", fontsize=11, style="italic", transform=ax.transAxes)
    fig.savefig(path, facecolor="white")
    plt.close(fig)

