"""Convert driving dataset frames into TFRecords for the TF Object Detection API.

Usage (inside the venv from README.md):

    python create_tf_example.py -p /path/to/dataset/tfrecord -d data/processed

Each input TFRecord (one dataset file, for example `frames_with_maps.tfrecord`)
becomes one output TFRecord with the same name. Each frame in it becomes one
tf.train.Example with the FRONT camera image and its 2D boxes.

See README.md for the format and the reasons behind each step.
"""

import argparse
import io
import logging
import os
from pathlib import Path

import tensorflow.compat.v1 as tf
from PIL import Image
from waymo_open_dataset import dataset_pb2 as open_dataset

from utils import (
    bytes_feature,
    bytes_list_feature,
    float_list_feature,
    int64_feature,
    int64_list_feature,
    parse_frame,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Dataset label types -> class names. Type 0 (unknown) is not a class and is skipped.
MAPPING = {1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}


def create_tf_example(filename, encoded_jpeg, annotations):
    """
    Convert one frame to the TF Object Detection API format.

    args:
    - filename [str]: name of the image, for example "frames_0.jpg"
    - encoded_jpeg [bytes]: the JPEG bytes of the front camera image
    - annotations [list]: dataset Label protos with a box and a type
    returns:
    - tf_example [tf.train.Example], or None if no box is usable
    """
    width, height = Image.open(io.BytesIO(encoded_jpeg)).size
    filename = filename.encode("utf8")

    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, classes = [], []
    for ann in annotations:
        class_id = int(ann.type)
        if class_id not in MAPPING:
            continue

        # Dataset boxes are a center with a length (x) and a width (y).
        xmin = max(0.0, ann.box.center_x - 0.5 * ann.box.length)
        xmax = min(float(width), ann.box.center_x + 0.5 * ann.box.length)
        ymin = max(0.0, ann.box.center_y - 0.5 * ann.box.width)
        ymax = min(float(height), ann.box.center_y + 0.5 * ann.box.width)
        if xmax <= xmin or ymax <= ymin:
            continue  # the box lies outside the image

        xmins.append(xmin / width)
        xmaxs.append(xmax / width)
        ymins.append(ymin / height)
        ymaxs.append(ymax / height)
        classes.append(class_id)
        classes_text.append(MAPPING[class_id].encode("utf8"))

    if not classes:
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
        "image/object/class/label": int64_list_feature(classes),
    }))
    return tf_example


def process_tfr(path, dest):
    """
    Process one dataset TFRecord into one Object Detection API TFRecord in dest.
    """
    file_name = os.path.basename(path)
    stem = file_name.split(".")[0]  # "frames_with_maps.tfrecord" -> "frames_with_maps"
    os.makedirs(dest, exist_ok=True)

    logger.info(f"Processing {path}")
    writer = tf.python_io.TFRecordWriter(os.path.join(dest, f"{stem}.tfrecord"))
    dataset = tf.data.TFRecordDataset(path, compression_type="")
    written = skipped = 0
    for idx, data in enumerate(dataset):
        frame = open_dataset.Frame()
        frame.ParseFromString(bytearray(data.numpy()))
        encoded_jpeg, annotations = parse_frame(frame)

        filename = f"{stem}_{idx}.jpg"
        tf_example = create_tf_example(filename, encoded_jpeg, annotations) if encoded_jpeg else None
        if tf_example is None:
            skipped += 1
            continue
        writer.write(tf_example.SerializeToString())
        written += 1
    writer.close()
    logger.info(f"  wrote {written} examples, skipped {skipped} frames without usable boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--path", required=True, type=str,
                        help="driving dataset tf record")
    parser.add_argument("-d", "--dest", default=str(Path(__file__).parent / "data" / "processed"),
                        type=str, help="folder for the output tf records")
    args = parser.parse_args()
    process_tfr(args.path, args.dest)
