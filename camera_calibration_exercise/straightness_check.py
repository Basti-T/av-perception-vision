"""Estimate the lens distortion from straight lines (Task 2), with a known answer.

A straight line in the world looks curved in an image taken through a lens with
distortion. Undistorting the points should make the line straight again. This
script uses that to estimate the two radial distortion values (k1, k2):

1. Take points on six straight world lines, as they appear in the captured image
   (the simulated lens from make_figures.py), with a little random noise, as a
   real edge detector would give.
2. Measure how straight the points are after undistorting them with a candidate
   (k1, k2), as the distance of the points from their best-fit line in pixels.
3. Search a grid of (k1, k2) and keep the candidate that straightens the lines best.

The true values are known, so the estimate can be checked against them.

Run from this folder:
    python straightness_check.py --image path/to/street.jpeg
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import matplotlib

if not os.environ.get("DISPLAY"):  # headless machines
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from make_figures import (  # noqa: E402
    DIST,
    camera_matrix,
    project_with_distortion,
    simulate_lens,
    straight_lines_pixels,
)

HERE = Path(__file__).parent
OUTPUT_FILE = HERE / "straightness_check.png"
NOISE_PX = 0.3  # random error of each observed point, in pixels
SEED = 0
K1_GRID = np.arange(0.0, 0.6001, 0.025)
K2_GRID = np.arange(-0.3, 0.1001, 0.0125)


def straightness(points: np.ndarray) -> float:
    """Root-mean-square distance of the points from their best-fit line, in pixels.

    0 means perfectly straight. The observed points carry about NOISE_PX of
    random error, so a value near NOISE_PX is as straight as the data allows.
    """
    centred = points - points.mean(axis=0)
    smallest = np.linalg.svd(centred, full_matrices=False)[1][-1]
    return float(smallest / np.sqrt(len(points)))


def mean_straightness(lines: list[np.ndarray], k: np.ndarray, dist: np.ndarray) -> float:
    """Average straightness of the lines after undistorting them with (k, dist)."""
    scores = []
    for line in lines:
        undistorted = cv2.undistortPoints(line.reshape(-1, 1, 2), k, dist, P=k).reshape(-1, 2)
        scores.append(straightness(undistorted))
    return float(np.mean(scores))


def estimate_distortion(lines: list[np.ndarray], k: np.ndarray) -> tuple[float, float, float]:
    """Grid search over (k1, k2) for the candidate that straightens the lines best."""
    best = (0.0, 0.0, np.inf)
    for k1 in K1_GRID:
        for k2 in K2_GRID:
            dist = np.array([k1, k2, 0.0, 0.0, 0.0])
            score = mean_straightness(lines, k, dist)
            if score < best[2]:
                best = (float(k1), float(k2), score)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="a street image")
    args = parser.parse_args()

    image = np.array(Image.open(args.image).convert("RGB"))
    h, w = image.shape[:2]
    k = camera_matrix(w, h)
    rng = np.random.default_rng(SEED)

    # Observed points: the straight world lines as the simulated lens records them, plus noise.
    ideal_lines = straight_lines_pixels(w, h, k)
    observed = [
        project_with_distortion(line, k, DIST) + rng.normal(0.0, NOISE_PX, size=(len(line), 2))
        for line in ideal_lines
    ]

    no_correction = mean_straightness(observed, k, np.zeros(5))
    true_score = mean_straightness(observed, k, DIST)
    k1, k2, best_score = estimate_distortion(observed, k)

    print(f"straightness with no correction:      {no_correction:.4f}")
    print(f"straightness with the true values:    {true_score:.4f}  (k1={DIST[0]}, k2={DIST[1]})")
    print(f"straightness with the best grid value: {best_score:.4f}  (k1={k1:.3f}, k2={k2:.4f})")
    print(f"estimate error: k1 {k1 - DIST[0]:+.3f}, k2 {k2 - DIST[1]:+.4f}")

    captured = simulate_lens(image, k, DIST)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    axes[0].imshow(captured)
    for pts in observed:
        axes[0].plot(pts[:, 0], pts[:, 1], color="tab:red", linewidth=1.5)
    axes[0].set_title("Observed points on straight world lines: they curve")
    restored = cv2.undistort(captured, k, np.array([k1, k2, 0.0, 0.0, 0.0]))
    axes[1].imshow(restored)
    for line in ideal_lines:
        axes[1].plot(line[:, 0], line[:, 1], color="tab:green", linewidth=1.5)
    axes[1].set_title(f"After undistortion with the estimate (k1={k1:.3f}, k2={k2:.3f})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=120)
    plt.close(fig)
    print("wrote", OUTPUT_FILE)


if __name__ == "__main__":
    main()
