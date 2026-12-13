"""Write one example in the Object Detection API format, read it back and draw it.

The image and boxes are hand-placed on a street image (no dataset data). The record
uses the same feature names as create_tf_example.py, so the figure shows what the
stored example contains.

Run from this folder (needs TensorFlow, e.g. the tfrec venv):
    python make_example_figure.py --image path/to/street.jpeg
Writes example_output.png next to this script.
"""

import argparse
import io
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image  # noqa: E402

OUT_PATH = Path(__file__).parent / "example_output.png"

# dataset-style class names and label ids used by the Object Detection API format.
CLASS_IDS = {"Vehicle": 1, "Pedestrian": 2, "Sign": 3}
COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:purple"}

# Hand-placed boxes in pixels (x1, y1, x2, y2) and class names, on the street image.
BOXES = [
    ((236, 380, 340, 575), "Pedestrian"),
    ((1068, 385, 1152, 565), "Pedestrian"),
    ((430, 355, 505, 412), "Vehicle"),
    ((533, 348, 616, 422), "Vehicle"),
    ((653, 360, 752, 425), "Vehicle"),
    ((350, 322, 436, 405), "Vehicle"),
    ((950, 165, 1008, 192), "Sign"),
]


def bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def int_feature(values: list[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def float_feature(values: list[float]) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))


def build_example(image_path: Path) -> tf.train.Example:
    """Build one tf.train.Example with the feature names the Object Detection API reads."""
    pil = Image.open(image_path).convert("RGB")
    width, height = pil.size
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=95)
    xmin, ymin, xmax, ymax, labels, texts = [], [], [], [], [], []
    for (x1, y1, x2, y2), name in BOXES:
        xmin.append(x1 / width)  # boxes are stored normalised to [0, 1]
        ymin.append(y1 / height)
        xmax.append(x2 / width)
        ymax.append(y2 / height)
        labels.append(CLASS_IDS[name])
        texts.append(name.encode())
    feature = {
        "image/encoded": bytes_feature(buffer.getvalue()),
        "image/format": bytes_feature(b"jpeg"),
        "image/height": int_feature([height]),
        "image/width": int_feature([width]),
        "image/object/bbox/xmin": float_feature(xmin),
        "image/object/bbox/ymin": float_feature(ymin),
        "image/object/bbox/xmax": float_feature(xmax),
        "image/object/bbox/ymax": float_feature(ymax),
        "image/object/class/label": int_feature(labels),
        "image/object/class/text": tf.train.Feature(bytes_list=tf.train.BytesList(value=texts)),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def read_back(record_path: Path) -> tuple[np.ndarray, list[tuple[np.ndarray, int, str]]]:
    """Read the first example from the file and return (image, [(box, label, text)])."""
    spec = {
        "image/encoded": tf.io.FixedLenFeature([], tf.string),
        "image/height": tf.io.FixedLenFeature([], tf.int64),
        "image/width": tf.io.FixedLenFeature([], tf.int64),
        "image/object/bbox/xmin": tf.io.VarLenFeature(tf.float32),
        "image/object/bbox/ymin": tf.io.VarLenFeature(tf.float32),
        "image/object/bbox/xmax": tf.io.VarLenFeature(tf.float32),
        "image/object/bbox/ymax": tf.io.VarLenFeature(tf.float32),
        "image/object/class/label": tf.io.VarLenFeature(tf.int64),
        "image/object/class/text": tf.io.VarLenFeature(tf.string),
    }
    raw = next(iter(tf.data.TFRecordDataset(str(record_path))))
    parsed = tf.io.parse_single_example(raw, spec)
    image = tf.io.decode_jpeg(parsed["image/encoded"]).numpy()
    h, w = image.shape[:2]
    cols = [tf.sparse.to_dense(parsed[k]).numpy() for k in
            ("image/object/bbox/xmin", "image/object/bbox/ymin",
             "image/object/bbox/xmax", "image/object/bbox/ymax")]
    labels = tf.sparse.to_dense(parsed["image/object/class/label"]).numpy()
    texts = tf.sparse.to_dense(parsed["image/object/class/text"]).numpy()
    boxes = []
    for i in range(len(labels)):
        box = np.array([cols[0][i] * w, cols[1][i] * h, cols[2][i] * w, cols[3][i] * h])
        boxes.append((box, int(labels[i]), texts[i].decode()))
    return image, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="a street image")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        record_path = Path(tmp) / "example.tfrecord"
        with tf.io.TFRecordWriter(str(record_path)) as writer:
            writer.write(build_example(args.image).SerializeToString())
        image, boxes = read_back(record_path)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(image)
    for box, label, text in boxes:
        x1, y1, x2, y2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor=COLORS[label], linewidth=2.2))
        ax.text(x1, y1 - 6, f"{text} (label {label})", color=COLORS[label], fontsize=8,
                weight="bold", bbox={"facecolor": "white", "alpha": 0.7, "pad": 1, "edgecolor": "none"})
    ax.set_title("One example read back from a TFRecord: the image and the boxes stored with it")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=110)
    plt.close(fig)
    print("wrote", OUT_PATH, "with", len(boxes), "boxes")


if __name__ == "__main__":
    main()
