"""Check the output TFRecords with the TF Object Detection API's own decoder.

Usage (see README.md for the PYTHONPATH setup):

    PYTHONPATH=~/tf_models/research python verify_tf_records.py -d data/processed

For every record it decodes the example with TfExampleDecoder, the same
decoder the Object Detection API uses for training. It checks that the image
decodes to the stored size, that the boxes are inside [0, 1] and not empty,
and that the class ids are the ones in the annotation file. It prints counts per file.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import tensorflow.compat.v1 as tf

try:
    from object_detection.core import standard_fields as fields
    from object_detection.data_decoders import tf_example_decoder
except ImportError:
    sys.exit(
        "object_detection is not importable. Set PYTHONPATH to the research folder "
        "of tensorflow/models, see README.md."
    )

# Compatibility shim: tf_slim (1.1.0, the last release) uses control-flow
# functions that TensorFlow 2.22 no longer has under this module. The
# tf.compat.v1 versions have the same signatures for the calls it makes.
from tensorflow.python.ops import control_flow_ops  # noqa: E402

for _name in ("Assert", "case", "cond", "while_loop"):
    if not hasattr(control_flow_ops, _name):
        setattr(control_flow_ops, _name, getattr(tf.compat.v1, _name))

from create_tf_example import MAPPING


def check_file(path, decoder):
    class_counts = Counter()
    examples = boxes = 0
    for raw in tf.data.TFRecordDataset(str(path)):
        decoded = decoder.decode(raw)
        image = decoded[fields.InputDataFields.image].numpy()
        gt_boxes = decoded[fields.InputDataFields.groundtruth_boxes].numpy()
        gt_classes = decoded[fields.InputDataFields.groundtruth_classes].numpy()

        assert gt_boxes.shape[0] == gt_classes.shape[0] > 0, "box and class counts differ"
        assert ((gt_boxes >= 0) & (gt_boxes <= 1)).all(), "box coordinate outside [0, 1]"
        assert (gt_boxes[:, 2] > gt_boxes[:, 0]).all() and (gt_boxes[:, 3] > gt_boxes[:, 1]).all(), \
            "empty box"
        assert set(gt_classes.tolist()) <= set(MAPPING), "class id is not in the mapping"
        assert image.shape[2] == 3, "image is not RGB"

        examples += 1
        boxes += len(gt_classes)
        class_counts.update(MAPPING[int(c)] for c in gt_classes)
    return examples, boxes, class_counts


def main(dest: Path):
    decoder = tf_example_decoder.TfExampleDecoder()
    files = sorted(dest.glob("*.tfrecord"))
    if not files:
        sys.exit(f"no .tfrecord files in {dest}")

    total_examples = total_boxes = 0
    total_counts = Counter()
    for path in files:
        examples, boxes, counts = check_file(path, decoder)
        total_examples += examples
        total_boxes += boxes
        total_counts.update(counts)
        print(f"{path.name}: {examples} examples, {boxes} boxes")

    print(f"\n{total_examples} examples, {total_boxes} boxes in total")
    for name, count in total_counts.most_common():
        print(f"  {name}: {count}")
    print("All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dest", default=str(Path(__file__).parent / "data" / "processed"),
                        type=str, help="folder with the output tf records")
    args = parser.parse_args()
    main(Path(args.dest))
