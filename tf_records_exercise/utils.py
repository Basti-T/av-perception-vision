"""Helpers to read the annotations and the images, and to build tf.train.Example features."""

import json
from pathlib import Path

import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent.parent
ANNOTATIONS_FILE = ROOT_DIR / "annotations" / "ground_truth.json"  # shared with visualization_exercise
SAMPLE_DIR = ROOT_DIR / "sample_images"


def load_annotations(path: Path = ANNOTATIONS_FILE) -> list[dict]:
    """Return a list of {filename, boxes, classes}. Boxes are [y1, x1, y2, x2] in pixels."""
    with open(path) as f:
        return json.load(f)


def int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def int64_list_feature(values):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def bytes_list_feature(values):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def float_list_feature(values):
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))
