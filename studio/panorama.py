"""Conservative horizontal panorama for scenes with large perspective stretch or parallax."""

from __future__ import annotations

import cv2
import numpy as np


def lateral_shift(src: np.ndarray, dst: np.ndarray, inliers: np.ndarray,
                  shape: tuple[int, int]) -> dict[str, int] | None:
    """Find supported horizontal motion layers. Prefer the nearer, larger displacement."""
    h, w = shape
    delta = (dst - src).reshape(-1, 2)
    anchor = np.median(delta[inliers.ravel().astype(bool)], axis=0)
    if abs(anchor[0]) < .12 * w or abs(anchor[1]) > .15 * h:
        return None

    # Vote in displacement space. Binning bounds the work even for thousands of features.
    bins = np.rint(delta / [w, h] * 100).astype(int)
    hist = np.zeros((201, 201), np.float32)
    np.add.at(hist, (bins[:, 1] + 100, bins[:, 0] + 100), 1)
    density = cv2.GaussianBlur(hist, (0, 0), 3)
    layers = []
    for _ in range(4):
        y, x = np.unravel_index(density.argmax(), density.shape)
        mode = np.array([(x - 100) * w, (y - 100) * h]) / 100
        density[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = 0
        near = np.linalg.norm((delta - mode) / [w, h], axis=1) < .06
        if near.sum() < max(10, len(delta) * .16):
            continue
        dx, dy = np.median(delta[near], axis=0)
        cells = np.unique(np.floor(src.reshape(-1, 2)[near] / [w, h] * 12), axis=0)
        if (len(cells) >= 5 and dx * anchor[0] > 0 and .12 * w < abs(dx) < .82 * w
                and abs(dy) < .13 * h and abs(dy - anchor[1]) < .09 * h):
            layers.append((int(round(dx)), int(round(dy)), int(near.sum())))
    if not layers:
        return None
    dx, dy, support = max(layers, key=lambda p: abs(p[0]))
    return {"dx": dx, "dy": dy, "support": support, "layers": len(layers)}


def _seam(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Follow continuous boundaries in the reference instead of cutting across texture."""
    h, w = left.shape[:2]
    diff = np.mean(cv2.absdiff(left, right), axis=2, dtype=np.float32)
    cost = np.minimum(cv2.GaussianBlur(diff, (0, 0), 2), 85)
    for image in (left, right):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        cost += .2 * cv2.GaussianBlur(grad, (0, 0), 1.5)
    # Both sides are oriented from the outer view towards the reference.
    # A dark leading contour provides a natural cut for a foreground silhouette.
    edge = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 1, 0, ksize=3)
    cost = cost / (1 + np.abs(edge) * .05) - np.clip(-edge * .15, -15, 55)
    cost += 60 * np.abs(np.linspace(0, 1, w) - .44)
    cost[:, int(w * .62):] = np.inf
    back = np.zeros((h, w), np.int8)
    for row in range(1, h):
        prev = np.pad(cost[row - 1], 1, constant_values=np.inf)
        choices = np.stack((prev[:-2] + 1, prev[1:-1], prev[2:] + 1))
        back[row] = choices.argmin(axis=0).astype(np.int8) - 1
        cost[row] += choices.min(axis=0)
    path = np.empty(h, np.int32)
    path[-1] = cost[-1].argmin()
    for row in range(h - 1, 0, -1):
        path[row - 1] = path[row] + back[row, path[row]]
    # When both views contain a displaced silhouette, cut before the first copy.
    outer = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    grad = cv2.Sobel(cv2.GaussianBlur(outer, (3, 3), 0), cv2.CV_32F, 1, 0, ksize=3)
    score = cv2.GaussianBlur(np.maximum(-grad, 0), (3, 17), 1, sigmaY=5)
    x = np.arange(w)[None, :]
    nearby = (x <= path[:, None]) & (x > path[:, None] - .11 * w)
    candidates = np.where(nearby, score, 0)
    start = np.where(candidates.max(axis=1) > 90, candidates.argmax(axis=1), path)
    smooth = cv2.GaussianBlur(start.astype(np.float32)[:, None], (1, 27), 0, sigmaY=5)
    return np.maximum(np.rint(smooth.ravel()).astype(int) - 4, 0)


def compose_panorama(images: list[np.ndarray], ref_idx: int, shifts: dict[int, dict[str, int]]):
    """Retain native scale, trim unsupported rows and feather only along narrow seams."""
    h, w = images[ref_idx].shape[:2]
    x0 = min(p["dx"] for p in shifts.values())
    x1 = max(p["dx"] for p in shifts.values()) + w
    y0 = max(p["dy"] for p in shifts.values())
    y1 = min(p["dy"] for p in shifts.values()) + h
    canvas = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
    canvas[:, -x0:w - x0] = images[ref_idx][y0:y1]
    warped, masks = [], []
    for i, image in enumerate(images):
        dx, dy = shifts[i]["dx"], shifts[i]["dy"]
        strip = image[y0 - dy:y1 - dy]
        arr = np.zeros_like(canvas)
        mask = np.zeros(canvas.shape[:2], np.uint8)
        arr[:, dx - x0:dx - x0 + w] = strip
        mask[:, dx - x0:dx - x0 + w] = 255
        warped.append(arr)
        masks.append(mask)
        if i == ref_idx:
            continue

        # Orient the wing so the free outer edge is always at the left.
        wing = strip if dx < 0 else strip[:, ::-1]
        target = canvas if dx < 0 else canvas[:, ::-1]
        extra = abs(dx)
        common = w - extra
        target[:, :extra] = wing[:, :extra]
        overlap = target[:, extra:w]
        # Stay on this side of the centre line even if the two wings overlap.
        bound = min(common, w // 2)
        pad = max(2, int(bound * .05))
        region = slice(pad, bound - pad)
        path = _seam(wing[:, extra:w][:, region], overlap[:, region]) + pad
        distance = (path[:, None] - np.arange(bound)).astype(np.float32)
        # Blend illumination over a wider band than fine detail.
        alpha = np.clip(.5 + distance / 8, 0, 1)[..., None]
        broad = np.clip(.5 + distance / 56, 0, 1)[..., None]
        base = overlap[:, :bound]
        difference = wing[:, extra:extra + bound].astype(np.float32) - base
        low = cv2.GaussianBlur(difference, (0, 0), 12)
        mix = base + alpha * difference + (broad - alpha) * low
        base[:] = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
    return canvas, warped, masks
