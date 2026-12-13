# Create TFRecords from Annotated Street Images

## In short

- **What it does:** converts annotated street images and their boxes into one file format that a TensorFlow training pipeline can read quickly, and checks the result with the reader that the training code uses.
- **Why it matters for self-driving cars:** training a detector needs many labeled images. Storing them in a fixed, checked format is how a team keeps the data reliable and fast to read.
- **Status: foundation knowledge for data handling.** The TFRecord format is older and still used by TensorFlow. Many newer pipelines use other formats, such as Parquet or WebDataset, for the same job.

![One example written to a TFRecord and read back, with its stored boxes](example_output.png)

The picture is one example read back from the TFRecord file. Each box is the stored box, converted back to pixels, with its class name and label.

**Result:** `create_tf_example.py` writes 3 examples with 21 boxes from the annotation file. The output is checked with the TensorFlow Object Detection API's own decoder (`verify_tf_records.py`), and all checks pass.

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
python inspect_tfrecord.py data/processed/ground_truth.tfrecord
```

A `tf.train.Example` is a dictionary of named features. Each feature is one of three list types: `int64_list`, `float_list` or `bytes_list`. Images are stored as bytes, so a JPEG file is one `bytes_list` item. The Object Detection API format uses plain `tf.train.Example` features with names defined by the API.

## 2. What the conversion does

The input is `../annotations/ground_truth.json`, which lists each image with its boxes and class ids. The images are in `../sample_images/`. Each image with at least one usable box becomes one `tf.train.Example`.

For each image, `create_tf_example(filename, encoded_jpeg, boxes, classes)` does the following:

1. **Keep the JPEG bytes.** The image is already JPEG, so it is stored as it is. Re-encoding would lose quality and time.
2. **Clip the box to the image and drop empty boxes.** A box can reach outside the image. The part outside is cut off. A box with no area left is dropped.
3. **Normalize the coordinates to [0, 1]** by dividing by the image width and height. The model then does not depend on the image size. The API stores the corners as `xmin, xmax, ymin, ymax`.
4. **Map the class ids to names.** The ids `1` to `4` become `vehicle`, `pedestrian`, `sign` and `cyclist`. The API uses the same ids as labels.
5. **Skip images with no usable box.** An image with no labeled object is not useful for training, so it is not written.

The feature names are the ones the Object Detection API reads:

| Feature | Type | Content |
| --- | --- | --- |
| `image/encoded` | bytes | the JPEG file |
| `image/format` | bytes | `jpeg` |
| `image/filename`, `image/source_id` | bytes | for example `day_overcast_urban_crosswalk_bike_lane.jpeg` |
| `image/height`, `image/width` | int64 | image size in pixels |
| `image/object/bbox/xmin`, `ymin`, `xmax`, `ymax` | float list | normalized box corners, one value per box |
| `image/object/class/label` | int64 list | class id per box |
| `image/object/class/text` | bytes list | class name per box |

## 3. Setup

### 3.1 Virtual environment

TensorFlow and Pillow are needed for the conversion. Matplotlib is needed for the drawing step.

```bash
python3 -m venv ~/.venvs/tfrec
~/.venvs/tfrec/bin/pip install tensorflow numpy pillow matplotlib
```

### 3.2 Object Detection API (for the check only)

The API is in the TensorFlow models repository, not on PyPI. Download only the folder we need, outside this repository:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/tensorflow/models.git ~/tf_models
cd ~/tf_models && git sparse-checkout set research/object_detection
~/.venvs/tfrec/bin/pip install tf-slim six grpcio-tools
cd ~/tf_models/research && ~/.venvs/tfrec/bin/python -m grpc_tools.protoc -I. --python_out=. object_detection/protos/*.proto
```

The last command compiles the API's `.proto` files into Python. Without it, the API cannot be imported.

## 4. Run

```bash
cd tf_records_exercise
~/.venvs/tfrec/bin/python create_tf_example.py
~/.venvs/tfrec/bin/python inspect_tfrecord.py data/processed/ground_truth.tfrecord
PYTHONPATH=~/tf_models/research ~/.venvs/tfrec/bin/python verify_tf_records.py
MPLBACKEND=Agg ~/.venvs/tfrec/bin/python draw_example.py -f data/processed/ground_truth.tfrecord -i 0
```

The output of the verify step is:

```
ground_truth.tfrecord: 3 examples, 21 boxes
3 examples, 21 boxes in total
  vehicle: 10
  pedestrian: 7
  sign: 4
All checks passed.
```

The output is in `data/processed/`, which is ignored by git. `draw_example.py` writes `example_output.png`. To draw another example, change the index with `-i`.

## 5. Problems we hit and how we solved them

- **The Object Detection API's decoder uses removed TensorFlow functions.** The last release of `tf-slim` (1.1.0) calls `control_flow_ops.Assert`, `case`, `cond` and `while_loop` from a module that TensorFlow 2.22 no longer has under those names. `verify_tf_records.py` maps those four names to the `tf.compat.v1` versions, which take the same arguments for these calls. This is only a shim for the check. The conversion does not use it.
- **Class ids outside the mapping.** The mapping covers the four classes in the annotation file. An id that is not in the mapping is skipped, and the verify step fails if one reaches the file.
- **Images without usable boxes.** They are skipped, so the output contains only labeled images. The conversion prints how many were skipped.
- **Image format name.** We write `jpeg`, the format name the decoder reads, rather than `jpg`.

## 6. Files

- `create_tf_example.py`: `create_tf_example()` builds one example from an image and its boxes. `process_annotations()` writes the TFRecord file. It has command-line options for the annotation file, the image folder and the output folder.
- `utils.py`: `load_annotations()` reads the annotation file. The `*_feature()` helpers make the feature values.
- `inspect_tfrecord.py`: shows the framing and features of a TFRecord file.
- `draw_example.py`: reads one example back from a TFRecord file and draws its boxes. It writes `example_output.png`.
- `verify_tf_records.py`: decodes every output example with the Object Detection API's `TfExampleDecoder` and checks the result.
- `.gitignore`: ignores the generated `data/` folder.

## Operations & System Context

- **SAE level and feature:** the TFRecord conversion is not a driving function. It prepares the training data for the detectors that Level 2 and higher systems depend on. The quality of this data sets an upper limit on how well those detectors can perform.
- **Operational design domain (ODD):** the converted examples only cover the conditions in the source images. A detector trained on them learns those conditions. Before training, the team should check which weather, time of day and road types the data covers, and compare that with the ODD the product claims.
- **Compute and hardware:** the conversion runs offline on a workstation or a server. A real dataset is far larger than these three images, so the cost is storage and conversion time. The output has to be read quickly during training, which is why a fixed, checked format matters.
- **SOTIF and failure modes:** a format error does not stop the pipeline by itself. It changes what the model learns. A missing class (for example, signs), boxes in the wrong format, or skipped images give a model that looks trained but has blind spots. This is why the output is checked with the Object Detection API's own decoder. For operations, the question to ask is how the team checks training data before each training run, and who signs off on it.
