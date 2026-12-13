# Create TFRecords from driving dataset data

## In short

- **What it does:** converts dataset camera frames and their labels into one file format that a TensorFlow training pipeline can read quickly, and checks the result.
- **Why it matters for self-driving cars:** training a detector needs millions of labeled frames. Storing them in a fixed, checked format is how a team keeps the data reliable and fast to read.
- **Status: foundation knowledge for data handling.** The TFRecord format is older and still used by TensorFlow. Many newer pipelines use other formats, such as Parquet or WebDataset, for the same job.

This folder converts driving dataset frames into TFRecord files in the format the TensorFlow Object Detection API reads. It also explains the TFRecord format.

**Result:** `create_tf_example.py` converts each dataset TFRecord file into an Object Detection API TFRecord file. The output is checked with the Object Detection API's own decoder (`verify_tf_records.py`), and all 6 examples and 141 boxes pass.

## 1. The TFRecord format

A TFRecord file is a flat sequence of records. Each record is stored as:

| Bytes | Content |
| --- | --- |
| 8 | length of the data (unsigned 64-bit, little endian) |
| 4 | CRC checksum of the length |
| N | data: one serialized `tf.train.Example` |
| 4 | CRC checksum of the data |

The file has no field names and no index. The checksums let a reader detect corrupted records. `inspect_tfrecord.py` prints this framing for the first records and the features of the first example:

```bash
python inspect_tfrecord.py data/processed/frames.tfrecord
```

A `tf.train.Example` is a dictionary of named features. Each feature is one of three list types: `int64_list`, `float_list` or `bytes_list`. Images are stored as bytes, so a JPEG file is one `bytes_list` item. The dataset's own format is also TFRecord, but it stores serialized `dataset.Frame` protos, so it needs the dataset protos to read. The Object Detection API format uses plain `tf.train.Example` features with names defined by the API.

## 2. What the conversion does

Each input file is one dataset TFRecord. Each frame in it becomes one `tf.train.Example`. The output file has the same stem, for example `frames_with_maps.tfrecord` becomes `data/processed/frames_with_maps.tfrecord`.

For each frame, `create_tf_example(filename, encoded_jpeg, annotations)` does the following:

1. **Use the FRONT camera only.** The Object Detection API expects one image per example. The front camera is the camera used in `visualization_exercise/`.
2. **Keep the JPEG bytes.** The dataset image is already JPEG, so it is stored as it is. Re-encoding would lose quality and time.
3. **Read the boxes from `projected_lidar_labels`.** These are the LiDAR boxes projected into the image, the same labels as in `visualization_exercise/`.
4. **Convert the box to corners.** The dataset gives a center plus a length (x) and width (y). The Object Detection API needs corners.
5. **Clip the box to the image and drop empty boxes.** Some boxes reach outside the image. The part outside is cut off. A box with no area left is dropped.
6. **Normalize the coordinates to [0, 1]** by dividing by the image width and height. The model then does not depend on the image size. The API expects the order `ymin, xmin, ymax, xmax` for boxes.
7. **Map the class ids to names.** The dataset's types 1 to 4 become `vehicle`, `pedestrian`, `sign` and `cyclist`. The API uses the ids `1` to `4` as labels. Type 0 (unknown) is not a class, and it is skipped.
8. **Skip frames with no usable box.** A frame with no labeled object is not useful for training, so it is not written.

The feature names are the ones the Object Detection API reads:

| Feature | Type | Content |
| --- | --- | --- |
| `image/encoded` | bytes | the JPEG file |
| `image/format` | bytes | `jpeg` |
| `image/filename`, `image/source_id` | bytes | for example `frames_0.jpg` |
| `image/height`, `image/width` | int64 | image size in pixels |
| `image/object/bbox/xmin`, `ymin`, `xmax`, `ymax` | float list | normalized box corners, one value per box |
| `image/object/class/label` | int64 list | class id per box |
| `image/object/class/text` | bytes list | class name per box |

## 3. Setup

The conversion needs TensorFlow and the dataset protos. The Object Detection API is needed only for the check.

### 3.1 Virtual environment

The dataset protos need `protobuf==3.20.3`, but TensorFlow 2.22 needs `protobuf` 6.31 or newer. These two cannot be installed with normal pins, so the protos are used with the pure-Python protobuf backend. Use Python 3.14 (here, the Python in `~/.venvs/waymo`):

```bash
~/.venvs/waymo/bin/python -m venv ~/.venvs/tfrec
~/.venvs/tfrec/bin/pip install tensorflow numpy pillow "protobuf>=6.31.1,<8"
~/.venvs/tfrec/bin/pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
```

Every command in this exercise then needs the variable `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`.

### 3.2 Object Detection API (for the check only)

The API is in the TensorFlow models repository, not on PyPI. Download only the folder we need, outside this repository:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/tensorflow/models.git ~/tf_models
cd ~/tf_models && git sparse-checkout set research/object_detection
~/.venvs/tfrec/bin/pip install tf-slim six grpcio-tools
cd ~/tf_models/research && ~/.venvs/tfrec/bin/python -m grpc_tools.protoc -I. --python_out=. object_detection/protos/*.proto
```

The last command compiles the API's `.proto` files into Python. Without it, the API cannot be imported.

### 3.3 Input data

Download the three sample files as in `visualization_exercise/README.md`, Step 2, into `~/perception_raw`.

## 4. Run

```bash
cd tf_records_exercise
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
for f in frames frames_with_maps.tfrecord frame_with_keypoints.tfrecord; do
  ~/.venvs/tfrec/bin/python create_tf_example.py -p ~/perception_raw/$f
done
~/.venvs/tfrec/bin/python inspect_tfrecord.py data/processed/frames.tfrecord
PYTHONPATH=~/tf_models/research ~/.venvs/tfrec/bin/python verify_tf_records.py
```

Expected result of the verify step:

```
frame_with_keypoints.tfrecord: 1 examples, 56 boxes
frames.tfrecord: 2 examples, 16 boxes
frames_with_maps.tfrecord: 3 examples, 69 boxes

6 examples, 141 boxes in total
  sign: 59
  vehicle: 44
  pedestrian: 38
All checks passed.
```

The number of boxes matches the labels used in `visualization_exercise/`. The output is in `data/`, which is ignored by git.

### Example output

The figure below is one example written with the same feature names as `create_tf_example.py`, then read back from the file. It uses a street image with hand-placed boxes, so it contains no dataset data. `make_example_figure.py` makes it. Each box is the stored normalized box, converted back to pixels, with its class name and label.

![One example written to a TFRecord and read back, with its stored boxes](example_output.png)

To draw another example, choose the file and the index (0 is the first example):

```bash
MPLBACKEND=Agg ~/.venvs/tfrec/bin/python draw_example.py -f data/processed/frames_with_maps.tfrecord -i 1
```

## 5. Problems we hit and how we solved them

- **Protobuf versions.** TensorFlow 2.22 and the dataset protos need different protobuf versions. Solved with the pure-Python backend (`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`). The dataset protos load and the data converts.
- **Missing Python 3.12 venv support.** The system Python 3.12 has no `ensurepip`, so `python3.12 -m venv` fails. We used the Python 3.14 that already exists.
- **The Object Detection API's decoder uses removed TensorFlow functions.** The last release of `tf-slim` (1.1.0) calls `control_flow_ops.Assert`, `case`, `cond` and `while_loop` from a module that TensorFlow 2.22 no longer has under those names. `verify_tf_records.py` maps those four names to the `tf.compat.v1` versions, which take the same arguments for these calls. This is only a shim for the check. The conversion does not use it.
- **Sign class.** The mapping covers all four dataset classes, including sign (type 3). A mapping without sign would fail with a `KeyError` on frames that contain a sign.
- **Empty frames.** Frames with no usable box are skipped, so the output contains only labeled images.
- **Image format name.** We write `jpeg`, the format name the decoder reads, rather than `jpg`.

## 6. Files

- `create_tf_example.py`: `create_tf_example()` builds one example. `process_tfr()` converts one input file. It has a command-line interface with `-p` for the input and `-d` for the output folder.
- `utils.py`: `parse_frame()` picks the front image and its labels from a dataset frame. The `*_feature()` helpers make the feature values.
- `inspect_tfrecord.py`: shows the framing and features of a TFRecord file.
- `verify_tf_records.py`: decodes every output example with the Object Detection API's `TfExampleDecoder` and checks the result.
- `make_example_figure.py`: writes one example with hand-placed boxes on a street image, reads it back and draws the example picture above. It needs no dataset data.
- `.gitignore`: ignores the generated `data/` folder.

## Operations & System Context

- **SAE level and feature:** the TFRecord conversion is not a driving function. It prepares the training data for the detectors that Level 2 and higher systems depend on. The quality of this data sets an upper limit on how well those detectors can perform.
- **Operational design domain (ODD):** the converted examples only cover the conditions in the source segments. A detector trained on them learns those conditions. Before training, the team should check which weather, time of day and road types the data covers, and compare that with the ODD the product claims.
- **Compute and hardware:** the conversion runs offline on a workstation or a server. One dataset segment is about 1 GB, so the cost is storage and conversion time. The output has to be read quickly during training, which is why a fixed, checked format matters.
- **SOTIF and failure modes:** a format error does not stop the pipeline by itself. It changes what the model learns. A missing class (for example, signs), boxes in the wrong format, or skipped frames give a model that looks trained but has blind spots. This is why the output is checked with the Object Detection API's own decoder. For operations, the question to ask is how the team checks training data before each training run, and who signs off on it.
