# Geometric Transformations: Flip, Resize and Crop with Bounding Boxes

## In short

- **What it does:** changes a street image geometrically (mirror it, scale it, cut out a part) and moves the labeled boxes with it, so each box stays on its object.
- **Why it matters for self-driving cars:** a detector sees the world from many positions and sizes. These changes create more varied training examples from the same images. They also show how a box can go wrong: a box that is moved or scaled wrongly, or a crop that cuts an object in half, teaches the model the wrong thing.
- **Status: foundation knowledge, used in production.** Flip, resize and crop are standard augmentations in almost every detection training pipeline. The methods here are plain NumPy versions of the usual ones.

![Horizontal flip: the same objects, mirrored, with their boxes](figures/hflip_example.png)

The left panel is the original street image. The right panel is the same image mirrored left to right. The pedestrian moves from the left side to the right, and each box moves with its object.

## What the code implements

All three functions are in `augmentations.py`. Boxes use the `[y1, x1, y2, x2]` format in pixels, as in the rest of the repository.

- **`hflip(image, boxes)`** mirrors the image left to right. For each box, the new `x1` is `W - x2` and the new `x2` is `W - x1`. The `y` values do not change.
- **`resize(image, boxes, target_size)`** scales the image to `(height, width)` with nearest-neighbour sampling. Each output pixel copies the input pixel at the scaled position. The boxes are multiplied by the same ratios as the image: `scale_y = new_height / height` and `scale_x = new_width / width`.
- **`random_crop(image, boxes, classes, crop_size, min_area, rng)`** cuts a random window of `crop_size = (height, width)` from the image. Each box is moved into the crop and clipped to it. A box that has less than `min_area` pixels inside the crop is discarded, because too little of the object is visible to be a useful label. The function returns the cropped image, the kept boxes and their classes.

The exercise notes suggest using the IoU of each box with the crop. This implementation uses the visible area in pixels instead, because the rule is defined with `min_area`. For a box that is fully inside or fully outside the crop, both give the same decision.

## A note on the x-coordinate tip

The exercise notes say the horizontal flip "does not affect the x coordinates of the bounding boxes". That is not correct for a horizontal flip. A mirror changes x and keeps y, which is what `hflip` does, and the unit tests check it: flipping twice gives the original image and boxes.

## Pictures

The random crop is applied with a fixed seed. Its dropped boxes are shown as dashed red outlines:

![Random crop: kept boxes solid, dropped boxes dashed red](figures/crop_example.png)

The resize example halves the image and the boxes together:

![Resize to half: the boxes scale with the image](figures/resize_example.png)

## How to run

Use a Python environment with numpy, Pillow and matplotlib:

```bash
python3 -m venv ~/.venvs/geometry
~/.venvs/geometry/bin/pip install numpy pillow matplotlib
cd geometric_transformations
~/.venvs/geometry/bin/python augmentations.py                 # quick checks
~/.venvs/geometry/bin/python -m unittest -v test_augmentations  # unit tests
MPLBACKEND=Agg ~/.venvs/geometry/bin/python make_figures.py   # figures in figures/
```

The figures use the crosswalk image and its boxes from `../sample_images/` and `../annotations/`.

## Notes and limitations

- The crop position is random. The figures use a fixed seed, so they are the same on every run.
- Nearest-neighbour resizing is simple and fast, but it gives jagged edges when the image is enlarged. Real pipelines use bilinear or bicubic interpolation.
- A flip is only safe for objects that look the same mirrored. A traffic sign with a left arrow becomes a right arrow when the image is flipped, so its class must change too, or the sign must not be flipped at all.
- The random crop can remove the object a model needs to learn from. The minimum area decides how much of an object must stay visible.

## Operations & System Context

- **SAE level and feature:** these are training-data steps. They are not part of a vehicle function. They prepare the data for the detectors used at SAE Level 2 and higher, so their quality limits what those detectors learn.
- **Operational design domain (ODD):** augmentation creates new positions and sizes from the same images, but it does not create new weather, lighting or road types. A flip cannot make a night scene into a day scene. The ODD has to be covered by the recorded data.
- **Compute and hardware:** the operations are cheap, and they run on the CPU in the data-loading step of training. The cost is in the training servers, not in the vehicle.
- **SOTIF and failure modes:** a wrong box after a transform gives a wrong label without any error message. A flip of an asymmetric object, such as a left or right arrow, teaches the wrong direction. A crop that keeps a small part of an object teaches the model to find fragments. For operations, the questions to ask are which classes are never flipped, how the minimum visible area is set, and how the team checks that the augmented labels still match the image.
