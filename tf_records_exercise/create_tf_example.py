"""Convert the annotated street images into TFRecords for the TF Object Detection API.

Usage (inside the venv from README.md):

    python create_tf_example.py

Each image in ../sample_images that has boxes in ../annotations/ground_truth.json
becomes one tf.train.Example with the JPEG bytes, the image size and the boxes.
The output is written to data/processed/ground_truth.tfrecord.

See README.md for the format and the reasons behind each step.
"""

import argparse
import io
import logging
from pathlib import Path

import tensorflow as tf
from PIL import Image

from utils import (
    ANNOTATIONS_FILE,
    SAMPLE_DIR,
    bytes_feature,
    bytes_list_feature,
    float_list_feature,
    int64_feature,
    int64_list_feature,
    load_annotations,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Class ids used in the annotation file -> class names, as the Object Detection API expects.
MAPPING = {1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}


def create_tf_example(filename, encoded_jpeg, boxes, classes):
    """
    Convert one image and its boxes to the TF Object Detection API format.

    args:
    - filename [str]: name of the image, for example "street.jpeg"
    - encoded_jpeg [bytes]: the JPEG bytes of the image
    - boxes [list]: [y1, x1, y2, x2] boxes in pixels
    - classes [list]: class id per box (keys of MAPPING)
    returns:
    - tf_example [tf.train.Example], or None if no box is usable
    """
    width, height = Image.open(io.BytesIO(encoded_jpeg)).size
    filename = filename.encode("utf8")

    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, labels = [], []
    for (y1, x1, y2, x2), class_id in zip(boxes, classes):
        if class_id not in MAPPING:
            continue
        # Clip to the image, then store the corners as fractions of the image size.
        xmin, xmax = max(0.0, x1), min(float(width), x2)
        ymin, ymax = max(0.0, y1), min(float(height), y2)
        if xmax <= xmin or ymax <= ymin:
            continue  # the box lies outside the image
        xmins.append(xmin / width)
        xmaxs.append(xmax / width)
        ymins.append(ymin / height)
        ymaxs.append(ymax / height)
        labels.append(class_id)
        classes_text.append(MAPPING[class_id].encode("utf8"))

    if not labels:
        return None

    tf_example = tf.train.Example(features=tf.train.Features(feature={
        "image/height": int64_feature(height),
        "image/width": int64_feature(width),
        "image/filename": bytes_feature(filename),
        "image/source_id": bytes_feature(filename),
        "image/encoded": bytes_feature(encoded_jpeg),
        "image/format": bytes_feature(b"jpeg"),
        "image/object/bbox/xmin": float_list_feature(xmins),
        "image/object/bbox/xmax": float_list_feature(xmaxs),
        "image/object/bbox/ymin": float_list_feature(ymins),
        "image/object/bbox/ymax": float_list_feature(ymaxs),
        "image/object/class/text": bytes_list_feature(classes_text),
        "image/object/class/label": int64_list_feature(labels),
    }))
    return tf_example


def process_annotations(annotations_path, image_dir, dest):
    """Write one TFRecord with one example per annotated image."""
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / "ground_truth.tfrecord"
    logger.info(f"Reading {annotations_path}")
    written = skipped = 0
    with tf.io.TFRecordWriter(str(out_path)) as writer:
        for entry in load_annotations(annotations_path):
            encoded_jpeg = (image_dir / entry["filename"]).read_bytes()
            tf_example = create_tf_example(entry["filename"], encoded_jpeg,
                                           entry["boxes"], entry["classes"])
            if tf_example is None:
                skipped += 1
                continue
            writer.write(tf_example.SerializeToString())
            written += 1
    logger.info(f"wrote {written} examples to {out_path}, skipped {skipped} images without usable boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_FILE,
                        help="JSON file with the boxes and classes")
    parser.add_argument("--images", type=Path, default=SAMPLE_DIR,
                        help="folder with the images named in the annotation file")
    parser.add_argument("-d", "--dest", type=Path, default=Path(__file__).parent / "data" / "processed",
                        help="folder for the output TFRecord")
    args = parser.parse_args()
    process_annotations(args.annotations, args.images, args.dest)
