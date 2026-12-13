# av-perception-vision

Learning projects on perception for autonomous vehicles: how cameras see the road, how models are trained and evaluated, and how detections are measured.

## In short

- **What it does:** a set of small, hands-on projects that show how a self-driving car turns camera pictures into information it can act on, and how that information is checked.
- **Why it matters for self-driving cars:** perception is the car's eyes. Every project shows one step of that chain, and for each step, what can go wrong in real traffic.
- **Status: mixed.** Most projects cover foundation knowledge. Where a topic is state of the art (such as trained detectors), the project says so and explains how the basic method compares.

The repository is built step by step. Each topic gets its own folder with code, tests, and a README that explains the method, the usage, and the results.

## Topics

| Area | What it covers |
| --- | --- |
| ML workflow | Framing the problem, choosing metrics, data exploration, baselines, overfitting, error analysis |
| Camera sensor | Pinhole model, lens distortion, camera calibration with a chessboard, RGB/HSV/HLS color models, geometric transformations |
| ML algorithms | Linear and logistic regression, gradient descent and optimizers, feed-forward neural networks, backpropagation (TensorFlow) |
| Detection metrics | Intersection over Union (IoU), precision and recall for bounding box detections |

## Projects

| Folder | Status | Description |
| --- | --- | --- |
| [`detection_metrics/`](detection_metrics/) | done | IoU, precision and recall for bounding box predictions, with unit tests on a hand-made dataset |
| [`visualization_exercise/`](visualization_exercise/) | done | Draws ground truth boxes (hand-placed on three street images) and synthetic predictions, marked correct, false alarm or missed, on the same image |
| [`camera_calibration_exercise/`](camera_calibration_exercise/) | done | Undistorts a street image with a simulated lens of known settings, and estimates the distortion from straight lines, with the true answer for comparison |
| [`color_thresholding/`](color_thresholding/) | done | RGB color thresholding into binary masks, and channel-wise mean, standard deviation and histograms for a set of images. Includes unit tests, 14 synthetic street scenes (generated with Gemini, not dataset data) and an operations context on where fixed color rules fail |
| [`geometric_transformations/`](geometric_transformations/) | done | Horizontal flip, resize and random crop of a street image, with the bounding boxes moved together, and a note on where a wrong box or a wrong flip teaches the wrong thing |
| [`tf_records_exercise/`](tf_records_exercise/) | done | Converts the annotated street images into TFRecords in the TensorFlow Object Detection API format, explains the TFRecord format, and checks the output with the API's decoder |

## Gallery

One picture from each folder, to show what the project produces.

**Detection metrics.** Blue boxes are correct detections, red boxes are false alarms, and dashed green boxes are the real objects. A missed object is labeled "missed".

![Detection metrics results on three test images](detection_metrics/figures/test_results.png)

**Visualization.** Ground truth (solid) and synthetic predictions (dashed) drawn on the same street image, so a reviewer can see where they agree.

![Example visualization output](visualization_exercise/example_output.png)

**Color thresholding.** A simple color rule on a rainy night scene. It selects the wet-road reflections and glare, and misses the red traffic lights.

![Color mask on a rainy night scene](color_thresholding/figures/mask_night_rain_urban_red_lights_reflections.png)

**TFRecords.** One example written in the format the detector training reads, then read back with its image and stored boxes.

![Example TFRecord output](tf_records_exercise/example_output.png)

**Camera calibration.** A simulated lens with known settings bends a street scene. After the correction, straight lines are straight again.

![Camera image before and after undistortion](camera_calibration_exercise/before_after.png)

**Geometric transformations.** A horizontal flip mirrors the street image and moves each box with its object. Flips, resizing and random crops create more varied training examples, and a wrong box or a flip of an asymmetric sign teaches the wrong thing.

![Horizontal flip: the same objects, mirrored, with their boxes](geometric_transformations/figures/hflip_example.png)

## Roadmap

- Read and inspect TFRecord files
- Build the camera calibration and undistortion steps from scratch
- Train a classifier on traffic sign images, using our own labeled images

## Requirements

- Python 3
- numpy
- TensorFlow, once the ML algorithm projects start

Each folder lists its own requirements in its README.

## Operations & System Context

- **SAE level and feature:** nothing in this repository runs in a vehicle. Augmentation (flips, resizing, cropping) only prepares training data, and changes to labels must follow the same geometry. It covers the basics behind the perception of Level 2 and higher systems: cameras, calibration, detection, measurement and review. Level 1 and 2 driver assistance uses the simpler parts, such as lane lines and fixed color or brightness checks. Level 3 and 4 systems depend on trained detectors, fused with lidar and radar, and on evidence that the detectors work in the stated operating domain.
- **Operational design domain (ODD):** the projects use a few sample frames and synthetic scenes. They show how each method works and where it fails, not how well a product performs. Any claim about a real ODD needs test data that covers that ODD.
- **Compute and hardware:** most projects run on a laptop or a Codespace in seconds. The heavy work is data preparation and training. In a real fleet, the simple checks can run in the vehicle or at the depot, while detector training and evaluation run on servers.
- **SOTIF and failure modes:** each project lists its own limits. The common pattern is that a simple rule or a small test set looks fine until the conditions change. Night, rain, fog, snow, a shifted camera or a mislabeled frame each cause errors that do not announce themselves. For operations, the useful question is what the team checks, how often, and what triggers a warning or a handover when a check fails.

For an operations manager, the most useful reading order is: calibration (is the camera right?), color thresholding (what do the conditions look like?), detection metrics (how good is the detector, and where?), and visualization (what does a reviewer see?).
