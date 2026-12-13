"""Check the dataset calibration on straight edges of real images, without a chessboard.

Usage (inside the venv from README.md):

    MPLBACKEND=Agg python straightness_check.py -r ~/perception_raw

The straight edges are chosen by hand in segments.json. Each one names a dataset
file, a frame index and a segment. The front image and calibration come from
that frame. For each edge, the Canny edge pixels within 3 px of the segment are
taken. In a distorted image they lie on a curve, so after undistortion they
should lie closer to a straight line.

The straightness of an edge is the ratio of its spread across the best-fit line
to its spread along it (0 is perfectly straight). The ratio does not depend on
the image scale. The script compares no distortion, the dataset values of each
frame, and the best shared (k1, k2) on a grid. It also saves an overlay figure.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from make_figures import load_front_camera
from undistort import camera_matrix_and_distortion

HERE = Path(__file__).parent
SEGMENTS_FILE = HERE / "segments.json"
OUTPUT_FILE = HERE / "straightness_check.png"
EDGE_DISTANCE_PX = 3.0


def load_edges(path=SEGMENTS_FILE):
    with open(path) as f:
        return json.load(f)["edges"]


def edge_pixels(gray, segment):
    """Canny edge pixels (x, y) within EDGE_DISTANCE_PX of the segment."""
    edges = cv2.Canny(gray, 60, 160)
    ys, xs = np.nonzero(edges)
    pixels = np.stack([xs, ys], axis=1).astype(float)
    a, b = np.array(segment[:2], float), np.array(segment[2:], float)
    d = b - a
    length = np.linalg.norm(d)
    u = d / length
    rel = pixels - a
    along = rel @ u
    across = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    keep = (along >= -5) & (along <= length + 5) & (across <= EDGE_DISTANCE_PX)
    return pixels[keep]


def straightness(points):
    centred = points - points.mean(axis=0)
    singular = np.linalg.svd(centred, full_matrices=False)[1]
    return float((singular[-1] / singular[0]) ** 2)


def undistorted(points, K, dist):
    return cv2.undistortPoints(points.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def pooled_cost(items, dist):
    """Mean straightness over all edges, each with its own camera matrix, shared distortion."""
    return float(np.mean([straightness(undistorted(pts, K, dist)) for K, _, pts, _ in items]))


def main(raw_dir, output):
    edges = load_edges()
    frames = {}
    items = []  # (K, dataset_dist, pixels, name)
    for e in edges:
        key = (e["file"], e["frame"])
        if key not in frames:
            image, intrinsic = load_front_camera(raw_dir / e["file"], e["frame"])
            K, dist = camera_matrix_and_distortion(intrinsic)
            frames[key] = (image, K, dist)
        image, K, dist = frames[key]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        items.append((K, dist, edge_pixels(gray, e["segment"]), e["name"]))

    k1_range = np.linspace(-0.10, 0.20, 31)
    k2_range = np.linspace(-0.60, 0.20, 41)
    best = (np.inf, None)
    for k2 in k2_range:
        for k1 in k1_range:
            value = pooled_cost(items, np.array([k1, k2, 0, 0, 0]))
            if value < best[0]:
                best = (value, (k1, k2))
    grid_k1, grid_k2 = best[1]
    on_boundary = grid_k1 in (k1_range[0], k1_range[-1]) or grid_k2 in (k2_range[0], k2_range[-1])

    none = np.zeros(5)
    print(f"{'edge':26s} {'px':>5s} {'none':>10s} {'dataset':>10s}  dataset (k1, k2)")
    improved = 0
    for K, dist, pts, name in items:
        s0, s1 = straightness(pts), straightness(undistorted(pts, K, dist))
        improved += s1 < s0
        print(f"{name:26s} {len(pts):5d} {s0:10.2e} {s1:10.2e}  ({dist[0]:.3f}, {dist[1]:.3f})")
    print(f"\nedges made straighter by the dataset values: {improved} of {len(items)}")
    print(f"mean straightness, no distortion       : {pooled_cost(items, none):.3e}")
    print(f"mean straightness, dataset values      : "
          f"{np.mean([straightness(undistorted(p, K, d)) for K, d, p, _ in items]):.3e}")
    print(f"best shared (k1, k2) on grid           : {best[0]:.3e}  (k1={grid_k1:.3f}, k2={grid_k2:.3f})")
    if on_boundary:
        print("The best grid value is on the edge of the search range: no clear minimum.")

    n = len(frames)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4.3), dpi=90)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (key, (image, _, _)) in zip(axes, frames.items()):
        ax.imshow(image)
        ax.set_title(f"{key[0]} frame {key[1]}", fontsize=9)
        for e in edges:
            if (e["file"], e["frame"]) != key:
                continue
            x1, y1, x2, y2 = e["segment"]
            ax.plot([x1, x2], [y1, y2], "-", lw=2)
    fig.tight_layout()
    fig.savefig(output)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--raw-dir", default=str(Path.home() / "perception_raw"), type=str)
    parser.add_argument("-o", "--output", default=str(OUTPUT_FILE), type=str)
    args = parser.parse_args()
    main(Path(args.raw_dir), Path(args.output))
