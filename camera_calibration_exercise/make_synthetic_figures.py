"""Make the camera figures from any street image, using a simulated lens with known distortion.

The image is treated as the straight-world picture. A lens with the distortion
D below is simulated by warping it, so the correct answer is known and the
result can be checked. This does not use a dataset camera or its calibration.

Run from this folder:
    python make_synthetic_figures.py --image path/to/street.jpeg
Writes before_after.png and straightness_check.png next to this script.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT_DIR = Path(__file__).parent
FOCAL = 900.0  # pixels, simulated
# Simulated radial distortion (k1, k2) and no tangential part: strong enough to bend lines.
DIST = np.array([0.35, -0.10, 0.0, 0.0, 0.0])


def camera_matrix(width: int, height: int) -> np.ndarray:
    return np.array([[FOCAL, 0.0, width / 2], [0.0, FOCAL, height / 2], [0.0, 0.0, 1.0]])


def straight_lines_pixels(width: int, height: int, k: np.ndarray) -> list[np.ndarray]:
    """Straight lines in the world, as ideal (undistorted) pixel coordinates."""
    cx, cy = width / 2, height / 2
    half_x = (width / 2) / FOCAL * 0.98
    half_y = (height / 2) / FOCAL * 0.98
    t = np.linspace(-1, 1, 80)
    lines = []
    for x in (-0.3, 0.0, 0.3):  # vertical lines in the world
        lines.append(np.stack([FOCAL * x + cx + 0 * t, FOCAL * (t * half_y) + cy], axis=1))
    for y in (-0.3, 0.0, 0.3):  # horizontal lines in the world
        lines.append(np.stack([FOCAL * (t * half_x) + cx, FOCAL * y + cy + 0 * t], axis=1))
    return lines


def project_with_distortion(ideal_pts: np.ndarray, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Where ideal pixel points land in the captured image, using the same lens model."""
    normalized = (ideal_pts - [k[0, 2], k[1, 2]]) / FOCAL
    obj = np.column_stack([normalized, np.ones(len(normalized))]).astype(np.float64)
    pts, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), k, dist)
    return pts.reshape(-1, 2)


def simulate_lens(image: np.ndarray, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Warp an ideal image into the image a lens with `dist` would capture."""
    h, w = image.shape[:2]
    grid_u, grid_v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    captured_pts = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1).reshape(-1, 1, 2)
    # For each captured pixel, find the ideal (undistorted) pixel it shows.
    ideal = cv2.undistortPoints(captured_pts, k, dist, P=k).reshape(h, w, 2)
    map_x = ideal[..., 0].astype(np.float32)
    map_y = ideal[..., 1].astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def before_after(image: np.ndarray, captured: np.ndarray, restored: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    axes[0].imshow(captured)
    axes[0].set_title("Captured by the simulated lens\n(the same scene, warped by the lens)")
    axes[1].imshow(restored)
    axes[1].set_title("After undistortion\n(black corners: outside the captured view)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Simulated lens distortion with known parameters, not a real camera", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def straightness(captured: np.ndarray, restored: np.ndarray, k: np.ndarray, path: Path) -> None:
    lines = straight_lines_pixels(captured.shape[1], captured.shape[0], k)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    axes[0].imshow(captured)
    for line in lines:
        curved = project_with_distortion(line, k, DIST)  # where a straight world line lands
        axes[0].plot(curved[:, 0], curved[:, 1], color="tab:red", linewidth=2)
    axes[0].set_title("Straight world lines (red) in the captured image: they curve")
    axes[1].imshow(restored)
    for line in lines:
        axes[1].plot(line[:, 0], line[:, 1], color="tab:green", linewidth=2)
    axes[1].set_title("After undistortion: the same lines (green) are straight")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="a street image (kept out of git if private)")
    args = parser.parse_args()

    image = np.array(Image.open(args.image).convert("RGB"))
    h, w = image.shape[:2]
    k = camera_matrix(w, h)
    # Simulate the lens exactly: every captured pixel takes the colour of the ideal
    # point it came from. cv2.undistortPoints inverts the same model used below.
    captured = simulate_lens(image, k, DIST)
    restored = cv2.undistort(captured, k, DIST)

    before_after(image, captured, restored, OUT_DIR / "before_after.png")
    straightness(captured, restored, k, OUT_DIR / "straightness_check.png")
    print("wrote before_after.png and straightness_check.png in", OUT_DIR)


if __name__ == "__main__":
    main()
