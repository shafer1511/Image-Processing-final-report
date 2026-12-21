"""Manual seam study for group 204's three desk images only.

Run separately with python -m scripts.desk_panorama. Control points are in
the 720 x 540 views. This output never enters restoration, search or metrics.
"""
from pathlib import Path

import cv2
import numpy as np

from studio.image_io import load_rgb_image, save_rgb_image

ROOT = Path(__file__).resolve().parents[1]


def compose(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Keep the laptop in the centre view and join the sides along its bezel."""
    if any(img.shape != (540, 720, 3) for img in (left, middle, right)):
        raise ValueError("The manual control points require the three 720 x 540 desk images.")
    y, x = np.mgrid[0:525, -306:1150].astype(np.float32)

    def curve(*points):
        # Each pair gives the output row and the coordinate at that row.
        rows, values = zip(*points)
        return np.interp(y, rows, values).astype(np.float32)

    def weight(edge, width):
        t = np.clip(0.5 + (x - edge) / width, 0, 1)
        return (t * t * (3 - 2 * t))[:, :, None]

    # Use a narrow transition to keep lettering, bottles and keys in one view.
    # Linearly reduce the local correction towards the outside of each view.
    left_edge = curve((0, 209), (239, 209), (310, 208), (395, 146), (490, 73), (525, 70))
    lx = curve((0, 537), (239, 522), (310, 518), (395, 496), (490, 477), (525, 472))
    ly = curve((0, 0), (245, 237), (310, 300), (495, 456), (525, 487))
    a = np.clip((x + 282) / (left_edge + 282), 0, 1)
    side_l = cv2.remap(left, x + 313 + a * (lx - left_edge - 313), y + a * (ly - y), cv2.INTER_LINEAR)

    right_edge = curve((0, 603), (312, 598), (402, 671), (496, 697), (525, 697))
    rx = curve((0, 162), (62, 173), (312, 198), (402, 206), (496, 207), (525, 205))
    ry = curve((0, 9), (62, 73), (312, 330), (402, 406), (496, 502), (525, 530))
    b = np.clip((x - right_edge) / 410, 0, 1)
    side_r = cv2.remap(right, (rx + x - right_edge) * (1 - b) + (x - 452) * b,
                       ry * (1 - b) + y * b, cv2.INTER_LINEAR)

    center = cv2.remap(middle, x, y, cv2.INTER_LINEAR)
    u, v = weight(left_edge, 6), weight(right_edge, 7)
    result = (side_l * (1 - u) + center * u) * (1 - v) + side_r * v
    # Crop away the top strip where the background signs cannot be aligned.
    return np.rint(result[48:]).astype(np.uint8)


if __name__ == "__main__":
    folder = ROOT / "data/real_photos/desk_3view"
    views = [load_rgb_image(folder / f"bottle_laptop0{i}.png") for i in (1, 2, 3)]
    output = ROOT / "examples_output/real_photos/desk_manual.png"
    print(save_rgb_image(compose(*views), output))
