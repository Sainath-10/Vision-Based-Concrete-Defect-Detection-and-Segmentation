# Vision-Based Concrete Defect Detection & Segmentation

Computer-vision models for concrete structural inspection: a six-class defect
classifier, a crack segmentation network, and a local dashboard that runs them
together. Every image or video frame is classified first; crack segmentation runs
only when the predicted class is `Crack`.

| Task | Model | Dataset | Result |
| --- | --- | --- | --- |
| Six-class defect classification | ResNet-18 (PyTorch) | CODEBRIM, 632 test images | 82.44% dominant accuracy, 78.32% exact match, 88.53% macro F1 |
| Crack segmentation | MobileNetV2 U-Net (Keras) | DeepCrack, 78 test images | 77.91% mIoU, 58.05% crack IoU, 71.54% Dice, 89.67% recall |
| Binary crack classification | ResNet-18 (PyTorch) | METU, 8,000 test images | 99.90% accuracy, precision, recall and F1 |

## Repository layout

```text
.
├── Binary Classification of Cracks/        # ResNet-18 binary crack detector
│   ├── Train_Binary_Crack_Classification.ipynb
│   ├── Evaluate_Binary_Crack_Classification.ipynb
│   ├── models/binary_crack_model.pth
│   └── outputs/
├── Multi-Class Defect Classification/      # ResNet-18 six-class classifier
│   ├── Train_Construction_Defect_Classification.ipynb
│   ├── Evaluate_Construction_Defect_Classification.ipynb
│   ├── models/construction_defect_model.pth
│   ├── research_papers_summary.csv
│   └── outputs/
├── Crack Segmentation/                     # MobileNetV2 U-Net segmenter
│   ├── Train_Crack_Segmentation_Unet.ipynb
│   ├── Evaluate_Crack_Segmentation_Unet.ipynb
│   ├── crack_segmentation_model_unet.keras
│   ├── research_papers_summary.csv
│   └── outputs/unet/
└── Unified Concrete Inspection System/     # Streamlit inspection application
    ├── app.py
    ├── pipeline/                           # classification, segmentation, routing
    ├── ui/                                 # dashboard components and styles
    ├── utils/                              # config, validation, video processing
    ├── tests/                              # 35 automated tests
    ├── docs/                               # architecture, flow, limitations
    └── testing_data/                       # bundled test images and clips
```

## How the application works

```text
image or video frame
        │
        ▼
six-class ResNet-18 (224 × 224, multi-label sigmoid)
        │
        ├── Crack ──────► MobileNetV2 U-Net (256 × 256, threshold 0.30)
        │                  mask + red overlay + crack pixel percentage
        │
        └── other class ─► classification only
```

- Class order: `Crack, Spallation, Efflorescence, ExposedBars, CorrosionStain, Background`.
- The model is multi-label, so the six scores are independent and do not sum to 1.
- The highest-scoring defect at or above 0.5 is reported; otherwise the result is `Normal`.
- Video inspection samples frames (every frame, or one frame every 1/2/3/5 seconds) and
  reports timestamped findings rather than rewriting the clip.

## Datasets and checkpoints

Datasets are not in this repository: METU (40,000 images), CODEBRIM (~6,481/616/632)
and DeepCrack (78 test images) must be downloaded separately. Model checkpoints are
tracked with **Git LFS**; install it before cloning, otherwise the `.pth` and `.keras`
files arrive as pointer stubs:

```bash
git lfs install
git clone <repository-url>
```

## Setup

The verified stack is Python with PyTorch 2.5.1 and TensorFlow 2.10. Install the
application dependencies from the pinned requirements file:

```bash
cd "Unified Concrete Inspection System"
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
```

Streamlit is pinned to 1.31.1 because TensorFlow 2.10 requires protobuf 3.x.

## Run

```bash
cd "Unified Concrete Inspection System"
.venv/Scripts/python.exe -m streamlit run app.py
```

Open <http://localhost:8501>. The sidebar switches between Image Inspection and Video
Inspection. Both accept uploads only.

## Test

```bash
cd "Unified Concrete Inspection System"
.venv/Scripts/python.exe -m pytest -q
```

## Outputs

Each image inspection writes `original.png`, `annotated.png`, an optional `mask.png`
and `overlay.png` for Crack results, and `report.json` under
`Unified Concrete Inspection System/outputs/images/<inspection_id>/`. Video runs write a
`summary.json` with per-frame findings under `outputs/videos/<video_id>/`.

## Limitations

This is an inspection aid, not a safety assessment. It does not measure crack width,
depth or progression, has not been validated on site imagery, and its thresholds are
uncalibrated. Co-occurring defects can be confused, and reported segmentation speed is
5.7 FPS on the evaluation machine. See `Unified Concrete Inspection System/docs/limitations.md`.
