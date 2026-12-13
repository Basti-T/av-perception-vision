"""Helpers to read dataset frames and to build tf.train.Example features."""

import tensorflow.compat.v1 as tf
from waymo_open_dataset import dataset_pb2 as open_dataset

CAMERA = open_dataset.CameraName.FRONT


def parse_frame(frame):
    """Return (encoded_jpeg, annotations) for the FRONT camera of one frame.

    annotations is a list of projected Label protos (box and type). Each box
    is in pixels of the front image, given as center, length (x) and width (y).
    Returns (None, []) if the frame has no front camera image.
    """
    image_proto = next((im for im in frame.images if im.name == CAMERA), None)
    if image_proto is None:
        return None, []
    projected = next(p for p in frame.projected_lidar_labels if p.name == CAMERA)
    return image_proto.image, list(projected.labels)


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
