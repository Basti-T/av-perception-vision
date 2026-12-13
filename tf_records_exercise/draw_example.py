"""Draw the boxes stored in one output TFRecord example, to show what the file contains.

Usage:

    MPLBACKEND=Agg python draw_example.py
    MPLBACKEND=Agg python draw_example.py -f data/processed/ground_truth.tfrecord -i 0

It reads the example at index -i from the file -f, decodes the JPEG, and draws
each stored box (converted back from normalized to pixel coordinates) with its
class name. The figure is saved as example_output.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow.compat.v1 as tf
from matplotlib import patches

HERE = Path(__file__).parent
DEFAULT_FILE = HERE / "data" / "processed" / "ground_truth.tfrecord"
OUTPUT_FILE = HERE / "example_output.png"

COLORS = {
    "vehicle": "#e6194b",
    "pedestrian": "#3cb44b",
    "sign": "#ffe119",
    "cyclist": "#4363d8",
}

FEATURES = {
    "image/height": tf.io.FixedLenFeature([], tf.int64),
    "image/width": tf.io.FixedLenFeature([], tf.int64),
    "image/source_id": tf.io.FixedLenFeature([], tf.string),
    "image/encoded": tf.io.FixedLenFeature([], tf.string),
    "image/object/bbox/xmin": tf.io.VarLenFeature(tf.float32),
    "image/object/bbox/ymin": tf.io.VarLenFeature(tf.float32),
    "image/object/bbox/xmax": tf.io.VarLenFeature(tf.float32),
    "image/object/bbox/ymax": tf.io.VarLenFeature(tf.float32),
    "image/object/class/text": tf.io.VarLenFeature(tf.string),
}


def load_example(path, index):
    dataset = tf.data.TFRecordDataset(str(path))
    raw = next(iter(dataset.skip(index).take(1)))
    ex = tf.io.parse_single_example(raw, FEATURES)
    dense = {k: tf.sparse.to_dense(ex[k]).numpy() for k in FEATURES if k.startswith("image/object")}
    return {
        "image": tf.io.decode_jpeg(ex["image/encoded"]).numpy(),
        "source_id": ex["image/source_id"].numpy().decode(),
        "xmin": dense["image/object/bbox/xmin"],
        "ymin": dense["image/object/bbox/ymin"],
        "xmax": dense["image/object/bbox/xmax"],
        "ymax": dense["image/object/bbox/ymax"],
        "text": [t.decode() for t in dense["image/object/class/text"]],
    }


def draw(example, output):
    image = example["image"]
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=100)
    ax.imshow(image)

    for xmin, ymin, xmax, ymax, name in zip(
        example["xmin"], example["ymin"], example["xmax"], example["ymax"], example["text"]
    ):
        color = COLORS.get(name, "#ffffff")
        x1, y1 = xmin * width, ymin * height
        ax.add_patch(patches.Rectangle(
            (x1, y1), (xmax - xmin) * width, (ymax - ymin) * height,
            linewidth=2, edgecolor=color, facecolor="none"))
        ax.text(x1, y1, name, fontsize=7, va="bottom", color="black",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2})

    ax.set_title(
        f"{example['source_id']}: {len(example['text'])} boxes from the TFRecord",
        fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--file", default=str(DEFAULT_FILE), type=str)
    parser.add_argument("-i", "--index", default=0, type=int, help="example index in the file")
    parser.add_argument("-o", "--output", default=str(OUTPUT_FILE), type=str)
    args = parser.parse_args()
    draw(load_example(Path(args.file), args.index), Path(args.output))
