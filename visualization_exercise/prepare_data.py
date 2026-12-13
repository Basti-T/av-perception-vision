"""Build data/ground_truth.json and data/images/ from dataset sample TFRecords.

Usage (inside the venv that has the dataset protos, see README.md):

    python prepare_data.py /path/to/raw_tfrecords

The raw directory must contain the files `frames`, `frames_with_maps.tfrecord`
and `frame_with_keypoints.tfrecord` from the dataset's public GitHub repo
(tutorial/ folder).

For every frame, this writes the FRONT camera image as PNG and the 2D boxes
from `projected_lidar_labels` for that camera, in the [y1, x1, y2, x2] format.
"""

import io
import json
import struct
import sys
from pathlib import Path

from PIL import Image
from waymo_open_dataset import dataset_pb2 as open_dataset

CAMERA = open_dataset.CameraName.FRONT
SOURCE_FILES = ["frames", "frames_with_maps.tfrecord", "frame_with_keypoints.tfrecord"]
OUT_DIR = Path(__file__).parent / "data"


def read_records(path):
    """Yield the raw bytes of each record in a TFRecord file."""
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            (length,) = struct.unpack("<Q", header)
            f.read(4)  # length CRC
            data = f.read(length)
            f.read(4)  # data CRC
            yield data


def main(raw_dir: Path):
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    observations = []

    for source in SOURCE_FILES:
        stem = source.split(".")[0]
        for idx, record in enumerate(read_records(raw_dir / source)):
            frame = open_dataset.Frame()
            frame.ParseFromString(record)

            image_proto = next(im for im in frame.images if im.name == CAMERA)
            image = Image.open(io.BytesIO(image_proto.image)).convert("RGB")
            width, height = image.size

            projected = next(p for p in frame.projected_lidar_labels if p.name == CAMERA)
            boxes, classes = [], []
            for label in projected.labels:
                box = label.box
                # Same convention as the dataset tutorial: center plus length (x) and width (y).
                x1 = max(0.0, box.center_x - 0.5 * box.length)
                x2 = min(float(width), box.center_x + 0.5 * box.length)
                y1 = max(0.0, box.center_y - 0.5 * box.width)
                y2 = min(float(height), box.center_y + 0.5 * box.width)
                if x2 <= x1 or y2 <= y1:
                    continue  # box lies outside the image
                boxes.append([round(y1), round(x1), round(y2), round(x2)])
                classes.append(int(label.type))

            filename = f"{stem}_{idx}_front.png"
            image.save(OUT_DIR / "images" / filename)
            observations.append({"filename": filename, "boxes": boxes, "classes": classes})
            print(f"{filename}: {len(boxes)} boxes, image {width}x{height}")

    with open(OUT_DIR / "ground_truth.json", "w") as f:
        json.dump(observations, f, indent=2)
    print(f"Wrote {len(observations)} observations to {OUT_DIR / 'ground_truth.json'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python prepare_data.py <raw_tfrecord_dir>")
    main(Path(sys.argv[1]))
