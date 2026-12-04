"""CAD -> Real registration: candidate homographies scored by edge alignment."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Registration:
    H: np.ndarray                          # 3x3, CAD pixel -> Real pixel (full resolution)
    method: str
    cost: float                            # mean truncated distance (work px) from CAD edges to Real edges
    inliers: int = 0
    pts_real: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    candidates: dict[str, float] = field(default_factory=dict)


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def edges(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    med = float(np.median(g))
    return cv2.Canny(g, 0.66 * med, 1.33 * med)


def _scale(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


def _sane(H: np.ndarray | None) -> bool:
    if H is None or not np.isfinite(H).all():
        return False
    det = np.linalg.det(H[:2, :2] / H[2, 2])
    return 0.25 < det < 4 and np.abs(H[2, :2]).max() < 2e-3


def _fit(src: np.ndarray, dst: np.ndarray, ransac_px: float) -> tuple[np.ndarray | None, np.ndarray]:
    """Homography by MAGSAC; affine fallback when the homography is degenerate."""
    if len(src) < 4:
        return None, np.zeros(len(src), bool)
    H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, ransac_px)
    if _sane(H):
        return H, inl.ravel().astype(bool)
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px)
    if A is None:
        return None, np.zeros(len(src), bool)
    return np.vstack([A, [0, 0, 1]]), inl.ravel().astype(bool)


def _match_sift(cad: np.ndarray, real: np.ndarray, cad_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(gray(cad), cad_mask)
    k2, d2 = sift.detectAndCompute(gray(real), None)
    if d1 is None or d2 is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.8 * n.distance]
    return (np.float32([k1[m.queryIdx].pt for m in good]), np.float32([k2[m.trainIdx].pt for m in good]))


def _match_lightglue(cad: np.ndarray, real: np.ndarray, cad_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import kornia.feature as KF
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    disk = KF.DISK.from_pretrained("depth").to(dev)
    matcher = KF.LightGlueMatcher("disk").eval().to(dev)

    def feats(img: np.ndarray):
        t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(dev)
        f = disk(t, n=4096, pad_if_not_divisible=True)[0]
        return f.keypoints, f.descriptors

    with torch.inference_mode():
        kc, dc = feats(cad)
        xy = kc.long().cpu().numpy()
        keep = torch.from_numpy(cad_mask[xy[:, 1], xy[:, 0]] > 0).to(dev)
        kc, dc = kc[keep], dc[keep]
        kr, dr = feats(real)
        lafs = [KF.laf_from_center_scale_ori(k[None], torch.ones(1, len(k), 1, 1, device=dev)) for k in (kc, kr)]
        _, idx = matcher(dc, dr, lafs[0], lafs[1], hw1=cad.shape[:2], hw2=real.shape[:2])
    idx = idx.cpu().numpy()
    return kc.cpu().numpy()[idx[:, 0]], kr.cpu().numpy()[idx[:, 1]]


def _ecc(H0: np.ndarray, cad: np.ndarray, real: np.ndarray, cad_mask: np.ndarray) -> np.ndarray | None:
    """Refine CAD->Real H by ECC on gradient magnitude (domain-agnostic); runs Real->CAD so the CAD mask applies."""
    def grad(img: np.ndarray) -> np.ndarray:
        g = cv2.GaussianBlur(gray(img).astype(np.float32), (0, 0), 2)
        m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        return m / (m.max() + 1e-6)

    W = np.linalg.inv(H0).astype(np.float32)
    try:
        _, W = cv2.findTransformECC(grad(real), grad(cad), W, cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), cad_mask, 5)
    except cv2.error as e:
        log.info("ECC failed: %s", e)
        return None
    H = np.linalg.inv(W)
    return H / H[2, 2]


def _load_points(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    js = json.loads(path.read_text())
    return np.float32(js["cad"]), np.float32(js["real"])


def pick_points(cad: np.ndarray, real: np.ndarray, path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """OpenCV window: click a CAD point, then its Real match; repeat (>=4 pairs). u=undo, Enter=save, Esc=cancel."""
    h = 700
    sc, sr = h / cad.shape[0], h / real.shape[0]
    a, b = cv2.resize(cad, None, fx=sc, fy=sc), cv2.resize(real, None, fx=sr, fy=sr)
    off = a.shape[1]
    pts: list[tuple[float, float]] = []

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and (x < off) == (len(pts) % 2 == 0):
            pts.append((x / sc, y / sc) if x < off else ((x - off) / sr, y / sr))

    cv2.namedWindow("manual registration", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("manual registration", on_click)
    while True:
        canvas = np.hstack([a, b])
        for i, (x, y) in enumerate(pts):
            p = (int(x * sc), int(y * sc)) if i % 2 == 0 else (int(x * sr) + off, int(y * sr))
            cv2.circle(canvas, p, 5, (0, 0, 255), -1)
            cv2.putText(canvas, str(i // 2 + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        side = "CAD (left)" if len(pts) % 2 == 0 else "REAL (right)"
        cv2.putText(canvas, f"click {side} | u=undo Enter=save Esc=cancel | pairs={len(pts)//2}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("manual registration", canvas)
        k = cv2.waitKey(30)
        if k == 27:
            cv2.destroyAllWindows()
            return None
        if k == ord("u") and pts:
            pts.pop()
        if k == 13 and len(pts) >= 8:
            break
    cv2.destroyAllWindows()
    pts = pts[: len(pts) // 2 * 2]
    js = {"cad": [list(p) for p in pts[0::2]], "real": [list(p) for p in pts[1::2]]}
    path.write_text(json.dumps(js, indent=1))
    return np.float32(js["cad"]), np.float32(js["real"])


def register(cad: np.ndarray, alpha: np.ndarray, real: np.ndarray, cfg: dict, points_path: Path,
             manual: bool = False) -> Registration:
    """Estimate the CAD->Real homography. Manual points (saved or clicked) win; otherwise every candidate in
    `cfg['methods']` (+ ECC refinement of the best) is scored by edge alignment and the lowest cost is kept."""
    s_c, s_r = cfg["work_size"] / max(cad.shape[:2]), cfg["work_size"] / max(real.shape[:2])
    cad_w, real_w = cv2.resize(cad, None, fx=s_c, fy=s_c, interpolation=cv2.INTER_AREA), \
        cv2.resize(real, None, fx=s_r, fy=s_r, interpolation=cv2.INTER_AREA)
    mask_w = cv2.dilate((cv2.resize(alpha, cad_w.shape[1::-1]) > 127).astype(np.uint8) * 255, np.ones((9, 9)))
    cad_edges = edges(gray(cad_w)) & (mask_w > 0)
    ey, ex = np.nonzero(cad_edges)
    cad_edge_pts = np.float32(np.c_[ex, ey])[:, None]
    dt = cv2.distanceTransform(255 - edges(gray(real_w)), cv2.DIST_L2, 5)
    trunc = cfg["edge_trunc_px"]

    def cost(Hw: np.ndarray) -> float:
        p = cv2.perspectiveTransform(cad_edge_pts, Hw).reshape(-1, 2)
        ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < dt.shape[1] - 1) & (p[:, 1] < dt.shape[0] - 1)
        d = np.full(len(p), float(trunc))
        d[ok] = np.minimum(dt[p[ok, 1].astype(int), p[ok, 0].astype(int)], trunc)
        return float(d.mean())

    # Work-resolution H maps scaled CAD -> scaled Real; full-res H = S_r^-1 . Hw . S_c
    to_full = lambda Hw: np.linalg.inv(_scale(s_r)) @ Hw @ _scale(s_c)  # noqa: E731
    to_work = lambda H: _scale(s_r) @ H @ np.linalg.inv(_scale(s_c))  # noqa: E731

    pts = pick_points(cad, real, points_path) if manual else None
    pts = pts or _load_points(points_path)
    if pts is not None:
        H, inl = _fit(pts[0], pts[1], cfg["ransac_px"] / s_r)
        if H is not None:
            return Registration(H, "manual", cost(to_work(H)), int(inl.sum()), pts[1][inl], {"manual": cost(to_work(H))})
        log.warning("manual points in %s did not give a valid transform; using automatic", points_path)

    cands: dict[str, tuple[np.ndarray, int, np.ndarray]] = {"identity": (to_work(np.eye(3)), 0, np.zeros((0, 2)))}
    matchers = {"lightglue": _match_lightglue, "sift": _match_sift}
    for m in cfg["methods"]:
        if m not in matchers:
            continue
        try:
            src, dst = matchers[m](cad_w, real_w, mask_w)
            Hw, inl = _fit(src, dst, cfg["ransac_px"])
            if Hw is not None and inl.sum() >= cfg["min_inliers"]:
                cands[m] = (Hw, int(inl.sum()), dst[inl] / s_r)
            log.info("%s: %d matches, %d inliers", m, len(src), int(inl.sum()))
        except Exception as e:  # matcher unavailable (no torch/weights) -> other candidates still run
            log.warning("%s matcher failed: %s", m, e)
    costs = {k: cost(v[0]) for k, v in cands.items()}
    best = min(costs, key=costs.get)
    if cfg["ecc_refine"]:
        He = _ecc(cands[best][0], cad_w, real_w, mask_w)
        if He is not None and _sane(He):
            costs[f"{best}+ecc"] = cost(He)
            cands[f"{best}+ecc"] = (He, *cands[best][1:])
            best = min(costs, key=costs.get)
    Hw, n, p = cands[best]
    log.info("registration costs: %s -> %s", {k: round(v, 2) for k, v in costs.items()}, best)
    return Registration(to_full(Hw), best, costs[best], n, p, costs)


def warp(reg: Registration, img: np.ndarray, shape: tuple[int, int], nearest: bool = False) -> np.ndarray:
    """Warp a CAD-frame image into the Real frame (int label maps go through float32, exact below 2**24)."""
    src = img.astype(np.float32) if img.dtype == np.int32 else img
    out = cv2.warpPerspective(src, reg.H, (shape[1], shape[0]), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    return out.astype(img.dtype)

