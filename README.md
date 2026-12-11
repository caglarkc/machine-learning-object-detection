# Football Match Analysis System

A Python computer vision pipeline for detecting players in football match images using YOLOv8, reading jersey numbers with EasyOCR, and mapping player positions onto a 2D pitch representation.

## Key Features

- **Multi-Scale Player Detection (`SelfLearningDetector`)**: Applies CLAHE contrast enhancement, color denoising, sharpening, and HSV saturation boosting before running YOLOv8 (`yolov8n.pt`) across `0.8x`, `1.0x`, and `1.2x` scales, followed by Non-Maximum Suppression (NMS) and aspect-ratio filtering.
- **Modular Analysis Pipeline (`FootballAnalyzer`)**: Coordinates player detection (`PlayerDetector`), jersey number OCR (`NumberReader` for numbers `1`–`99`), perspective homography transformation (`CoordinateTransformer` for a `105.0m x 68.0m` pitch), and 2D field visualization (`Visualizer`).
- **Dataset Preparation (`DatasetPreparation`)**: Splits images and YOLO `.txt` annotations into train/validation sets and generates a YOLO `dataset.yaml` for `player`, `ball`, and `referee` classes.
- **YAML Configuration**: Separates runtime model, OCR, image, and pitch settings (`config/config.yaml`) from dataset/training hyperparameters (`config/dataset_config.yaml`).

## Tech Stack

- **Object Detection**: Ultralytics YOLOv8 (`yolov8n.pt`), PyTorch, Torchvision
- **Image Processing & Geometry**: OpenCV (`opencv-python`), NumPy, Pillow
- **OCR**: EasyOCR
- **Data & Visualization**: Matplotlib, Pandas, scikit-learn, PyYAML

## Project Structure

```text
.
├── config/
│   ├── config.yaml                 # Runtime model, image, OCR, and field settings
│   └── dataset_config.yaml         # Dataset split, augmentation, and class config
├── data/
│   └── raw/
│       ├── labeled/                # Labeled sample match images
│       └── unlabeled/              # Unlabeled sample match images
├── output/                         # Sample annotated outputs
├── src/
│   ├── analyze_match.py            # CLI entry point for multi-scale player detection
│   ├── train.py                    # Batch processing script for labeled/unlabeled folders
│   ├── config/
│   │   └── config.py               # Dataclass configuration and YAML loader
│   ├── models/
│   │   ├── coordinate_transformer.py  # Perspective transform to 2D pitch coordinates
│   │   ├── data_models.py          # BoundingBox, Player, and MatchFrame dataclasses
│   │   ├── number_reader.py        # EasyOCR jersey number recognition
│   │   ├── player_detector.py      # YOLO-based player detection and NMS helpers
│   │   └── self_learning_detector.py  # Multi-scale preprocessing and person detector
│   ├── system/
│   │   └── football_analyzer.py    # End-to-end match frame analysis orchestrator
│   ├── utils/
│   │   ├── dataset_preparation.py  # YOLO dataset split and annotation utilities
│   │   └── helpers.py              # Image loading, CLAHE enhancement, and IoU helpers
│   └── visualization/
│       └── visualizer.py           # 2D pitch template and player position renderer
├── main.py                         # CLI entry point for FootballAnalyzer
├── requirements.txt                # Python dependencies
└── yolov8n.pt                      # Pretrained YOLOv8 nano weights
```

## Getting Started

### Prerequisites

- Python 3.8+
- `pip`

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/caglarkc/machine-learning-object-detection.git
   cd machine-learning-object-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

#### 1. Multi-Scale Player Detection (`src/analyze_match.py`)

Runs `SelfLearningDetector` on a match image and writes `result.jpg` and `detections.json` to the output directory:

```bash
python src/analyze_match.py --image data/raw/unlabeled/1.jpg --config config/config.yaml --output output
```

Optional flags:
- `--feedback <path>`: Path to a JSON file containing `error_locations` (`x`, `y` coordinates) for feedback reprocessing.

#### 2. Modular Match Pipeline (`main.py`)

Runs `FootballAnalyzer` on an input image and saves player metadata (`players_<frame_id>.json`) plus a 2D pitch visualization (`visualization_<frame_id>.jpg`) when `--debug` is enabled:

```bash
python main.py --image data/raw/unlabeled/1.jpg --config config/config.yaml --output output --debug
```

## Configuration

Edit [config/config.yaml](config/config.yaml) to adjust:
- `model`: YOLO weights path (`yolov8n.pt`), `confidence_threshold`, and `device` (`cpu` or `cuda`)
- `image`: `min_resolution`, `max_resolution`, and `supported_formats`
- `ocr`: EasyOCR `languages`, `number_min_confidence`, and `number_max_length`
- `field`: Pitch dimensions in meters (`width_meters`, `height_meters`, `penalty_area_width`, `penalty_area_height`)
- `max_players` and `debug_mode`

Training and augmentation settings for YOLO dataset preparation are defined in [config/dataset_config.yaml](config/dataset_config.yaml).
