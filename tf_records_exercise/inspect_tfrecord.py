"""Show what is inside a TFRecord file: the raw framing and the features of one example.

Usage:

    python inspect_tfrecord.py data/processed/ground_truth.tfrecord

A TFRecord is a sequence of records. Each record is stored as:
  8 bytes  length of the data (uint64, little endian)
  4 bytes  CRC of the length
  N bytes  data (a serialized tf.train.Example)
  4 bytes  CRC of the data
"""

import struct
import sys
from pathlib import Path

import tensorflow.compat.v1 as tf


def show_framing(path, count=2):
    print(f"Raw framing of the first {count} records:")
    with open(path, "rb") as f:
        for i in range(count):
            offset = f.tell()
            header = f.read(8)
            if len(header) < 8:
                break
            (length,) = struct.unpack("<Q", header)
            f.read(4)
            f.read(length)
            f.read(4)
            print(f"  record {i}: starts at byte {offset}, data is {length} bytes")


def show_example(path):
    raw = next(iter(tf.data.TFRecordDataset(str(path))))
    example = tf.train.Example()
    example.ParseFromString(raw.numpy())

    print("\nFeatures of the first example:")
    for name, feature in sorted(example.features.feature.items()):
        kind = feature.WhichOneof("kind")
        values = getattr(feature, kind).value
        if kind == "bytes_list" and len(values) == 1 and len(values[0]) > 40:
            shown = f"{len(values[0])} bytes (binary, for example a JPEG)"
        else:
            shown = str(list(values)[:4]) + (" ..." if len(values) > 4 else "")
        print(f"  {name:32s} {kind:11s} n={len(values):<3d} {shown}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python inspect_tfrecord.py <file.tfrecord>")
    path = Path(sys.argv[1])
    show_framing(path)
    show_example(path)
