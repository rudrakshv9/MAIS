# Military Aircraft Identification System (MAIS)

An integrated aircraft detection and experimental aircraft-model classification system for aerial imagery and video.

## Features

- Aircraft detection using YOLO11s-OBB.
- Experimental 114-class aircraft classification using EfficientNet-B0.
- Image and prerecorded video analysis.
- Perspective-corrected aircraft crop extraction.
- Confidence-based Unknown predictions.
- Annotated outputs and downloadable CSV reports.
- Streamlit interface for local inference.

## Architecture

1. YOLO11s-OBB detects aircraft and predicts oriented bounding boxes.
2. Detected aircraft regions are perspective-corrected and expanded.
3. EfficientNet-B0 predicts an aircraft class.
4. Predictions below the confidence threshold are labelled Unknown.
5. Annotated media and CSV reports are generated.

## Detector Performance

Held-out validation dataset: 2,192 images and 9,086 instances.

| Metric | Score |
|---|---:|
| Precision | 96.92% |
| Recall | 95.20% |
| mAP@50 | 96.46% |
| mAP@50-95 | 75.29% |

## Classifier Performance

Held-out classification test split:

| Metric | Score |
|---|---:|
| Top-1 accuracy | 62.23% |
| Top-5 accuracy | 85.06% |
| Macro recall | 49.83% |

At confidence threshold 0.70, coverage is 31.10% and selective accuracy is 96.52%.

## Limitations

The detector is the primary validated capability. The classifier is experimental: its training data predominantly contains side-view, non-overhead, edited, and partial aircraft imagery. This creates a domain gap for overhead aerial and satellite imagery, where many detections may be labelled Unknown.

MAIS v1.0.0 does not claim validated fine-grained aircraft identification in overhead imagery, airborne-target detection, multi-object tracking, or live camera analysis.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/rudrakshv9/MAIS.git
cd MAIS
pip install -r requirements.txt
```

## Model Weights

Download MAIS-v1.0.0-artifacts.zip from the [GitHub Releases page](https://github.com/rudrakshv9/MAIS/releases). Extract it into the project directory. The archive will provide the artifacts/ directory containing models/, evaluation/, and manifest.json.

## Run

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit. Upload an image or prerecorded video to run inference and download annotated results and CSV reports.

To use a different artifact directory, set the MAIS_ARTIFACT_DIR environment variable.

## Technology Stack

Python, PyTorch, Ultralytics YOLO, EfficientNet-B0, OpenCV, Streamlit, NumPy, and Pandas.

## License

MIT License. See [LICENSE](LICENSE).
