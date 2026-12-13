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
| [`visualization_exercise/`](visualization_exercise/) | done | Draws ground truth boxes and synthetic predictions (marked correct or wrong) on Waymo sample frames. The images are not in the repository; each person generates them locally by following the folder README |
| [`color_thresholding/`](color_thresholding/) | done | RGB color thresholding into binary masks, and channel-wise mean, standard deviation and histograms for a set of images. Includes unit tests, 14 synthetic street scenes (generated with Gemini, not Waymo data) and an operations context on where fixed color rules fail |
| [`tf_records_exercise/`](tf_records_exercise/) | done | Converts Waymo frames into TFRecords in the TensorFlow Object Detection API format, and explains the TFRecord format. The output is checked with the Object Detection API decoder. The data is not in the repository; each person builds it locally |

## Roadmap

- Read and inspect TFRecord files from the Waymo Open Dataset
- Build the camera calibration and undistortion steps from scratch
- Train a classifier on traffic sign images, using our own data taken from the dataset

## Requirements

- Python 3
- numpy
- TensorFlow, once the ML algorithm projects start

Each folder lists its own requirements in its README.
