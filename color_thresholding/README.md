# Color Thresholding and Image Statistics (RGB)

## In short

- **What it does:** picks out the pixels of a camera picture that are bright enough in all three colors, and measures how bright and how varied a set of pictures is.
- **Why it matters for self-driving cars:** it shows how a camera sees light, and why a simple rule fails at night, in rain, in fog and in snow.
- **Status: basic (foundation) knowledge.** Classic image processing taught as a first step. Modern systems do not rely on fixed color rules to find objects.

This exercise covers two basics of image processing: selecting pixels by color threshold, and measuring how bright and how spread out each color channel is across a set of images.

## What the code does

- `masking.py`
  - `create_mask(image, color)` returns a binary mask with the same height and width as the image. A pixel is 1 only if **all three channels are strictly higher** than the threshold. Pixels equal to the threshold are 0.
  - `mask_and_display(image, mask, save_path=None)` shows the original image, the mask and the masked image side by side. With `--save-dir` it writes the figure to a file instead.
- `statistics.py`
  - `calculate_mean_std(images)` returns the channel-wise mean and standard deviation over all pixels of all images, as two `(1, 3)` arrays. It accumulates the sums image by image, so the whole set does not have to fit in memory.
  - `channel_histogram(images, save_path=None)` plots the pixel value distribution of the red, green and blue channels.
- `test_color_thresholding.py` holds seven unit tests on small hand-made arrays.

## Design choices

- **"Higher" means all channels.** The task asks for a mask where the pixel is higher than the threshold. A pixel is selected only when R, G and B are all above the threshold. The course example, with (128, 128, 128), selects bright pixels only. A consequence is that saturated colors such as red or green fail the test, because at least one of their channels is low. This is the reason red traffic lights are not in the mask (see the results below).
- **Images come from a folder argument.** The scripts take `--image-dir`, so the code works with any folder of RGB images. The folder `../sample_images/` holds 14 synthetic street scenes generated with Gemini, not dataset data. Their file names give the time, weather and setting, for example `night_rain_urban_red_lights_reflections.jpeg`.
- **Standard deviation is pooled over all pixels.** `calculate_mean_std` measures the spread of every pixel in the set, so differences between images count toward the spread.
- **Headless-safe plots.** Without a display, the figures are drawn with the `Agg` backend. Use `--save-dir` to write PNG files.

## How to run

Use any Python 3 environment with numpy, Pillow and matplotlib installed.

```bash
cd color_thresholding
python -m unittest -v test_color_thresholding     # unit tests
python masking.py --image-dir ../sample_images --threshold 128 128 128
python statistics.py --image-dir ../sample_images
```

Add `--save-dir <folder>` to either script to save the figures instead of opening windows. To use your own images, point `--image-dir` at your folder.

## Results on the 14 synthetic street scenes

Threshold (128, 128, 128), share of pixels above it, from `masking.py`:

| Scene (image name) | Pixels above threshold |
| --- | --- |
| `day_snow_residential_school_bus_stop_sign` | 64% |
| `day_fog_suburban_road_trucks` | 57% |
| `day_residential_bike_lane_sunny` | 48% |
| `night_snow_urban_crosswalk_traffic_lights` | 23% |
| `night_fog_urban_intersection_red_lights` | 13% |
| `night_rain_urban_red_lights_reflections` | 14% |
| `dusk_urban_green_lights_bike_lane` | 11% |
| `night_urban_crosswalk_red_light` | 10% |

The full list of 14 images is in the script output. The brightness of the scene decides the share almost completely. Overall, the channel means are about 119 (red), 117 (green) and 111 (blue), with standard deviations of about 63 to 71 (`statistics.py`).

What the mask shows on `night_rain_urban_red_lights_reflections`:

- **Selected:** the wet-road reflections, the headlight glare, the white crosswalk lines and the bright hood highlight.
- **Not selected:** the red traffic lights and the red tail lights. Their red channel is high, but green and blue are low, so the all-channels rule rejects them.

This is the point of the exercise. A fixed color threshold cannot tell a traffic light from a reflection on a wet road, and it cannot pick out one color reliably. A detector has to learn these cues from data.

### Example figures

Night, rain, red traffic lights. The mask selects the wet-road reflections and glare, and the red lights are missed:

![Mask on a rainy night scene](figures/mask_night_rain_urban_red_lights_reflections.png)

Day, snow, school bus and stop sign. The threshold keeps most of the snowy road and the white sky, so the mask is large but not useful for finding objects:

![Mask on a snowy day scene](figures/mask_day_snow_residential_school_bus_stop_sign.png)

Pixel value distribution over all 14 scenes. The red, green and blue curves peak at different brightness levels, and the peaks near 200 to 230 come from the bright scenes such as snow and fog:

![Channel histogram over all 14 scenes](figures/channel_histogram.png)

## Why it matters for operations

Cameras are the sensor that a depot or operations team can most easily check by eye. Simple color and brightness rules give a quick, explainable check on whether a camera sees what it should, for example after a windscreen replacement or a sensor change. The statistics show what "normal" looks like for a site, so a sudden change in brightness or color can point to dirt, glare, a wrong exposure setting or a damaged lens. The mask results show where a rule of this kind fails in bad weather. For an operations manager, that is the reason to ask for a detector with known limits, and a clear list of the conditions in which it is not trusted.

## Operations & System Context

- **SAE level and feature:** SAE level 0 to 2 only. Simple color rules are used in driver assistance for things like a brightness or color check. They are not the main way a Level 3 or Level 4 system finds traffic lights or signs, which use trained neural networks on camera images, with lidar and radar for depth.
- **Operational design domain (ODD):** the rule works only when the lighting is stable and the colors of interest are clearly separated from the background. At night, in rain or in fog, the same threshold also selects reflections and glare.
- **Compute and hardware:** a fixed threshold costs almost nothing to run, so it fits into a low-cost control unit. The cost is the maintenance: each new camera, lighting situation or color would need its own threshold.
- **SOTIF and failure modes:** wet-road reflections and headlight glare produce false positives. Saturated colors such as red lights or red signs can be missed because of the all-channels rule. Changes in exposure or white balance move the threshold, so the output depends on the camera and not only on the scene. These are triggering conditions for the safety analysis: the system must detect them and hand over or warn, not silently keep running.
