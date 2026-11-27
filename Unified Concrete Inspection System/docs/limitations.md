# Limitations

This document records what the system does **not** establish. Read it before using any
output for maintenance or safety decisions.

## 1. Multi-class evaluation is not available

The classifier checkpoint contains epoch 8 and a best validation loss of `0.1617`, but
the project has **no committed accuracy, precision, recall, F1, mAP or per-class
evaluation report**. This application therefore does not claim a classification
accuracy. The model can be tested with the bundled images, but that is a demo, not a
benchmark.

The segmenter has a committed DeepCrack evaluation:

| Metric | Value |
| --- | --- |
| Mean IoU | 77.91% |
| Crack IoU | 58.05% |
| Dice | 71.54% |
| Precision | 64.51% |
| Recall | 89.67% |
| Pixel accuracy | 97.88% |
| Inference | 176.8 ms / 5.7 FPS |

These numbers come from 78 DeepCrack evaluation images. The segmentation README cites a
different mIoU (78.52); this system uses the committed CSV value (77.91) and does not
silently pick the more flattering number. No model was retrained or independently
re-evaluated here.

## 2. The classifier is multi-label, not softmax

The original training used `BCEWithLogitsLoss`. The six outputs are independent
sigmoids, not mutually exclusive probabilities:

- Scores do not sum to 1.
- A high `Background` score does not cancel a high `Crack` score.
- The "predicted class" is the highest-scoring active defect at the 0.5 threshold, or
  `Background` if no defect reaches 0.5.
- With `Background`, the displayed confidence is the Background sigmoid, not a
  calibrated probability that every defect is absent.
- The 0.5 threshold is inherited from the original training code; no operating-point
  tuning was performed.
- Co-occurring defects are visible in the probability chart. The classification headline
  shows only the dominant one.
- Segmentation follows the specification literally: it runs only when the **dominant**
  class is Crack. If Crack and Spallation both exceed 0.5 but Spallation scores higher,
  the result is Spalling and segmentation is skipped even though Crack is present.
  Inspect the probability chart when co-occurring defects are plausible.

## 3. `Normal` means no active defect class, not proven soundness

`Background` is the original model class for non-defective crops. The UI calls it
**Normal**, but it means "no defect class exceeded the threshold in this crop." It does
not prove that the structure is safe, defect-free or unchanged. A crack outside the
crop, a thin defect lost in resize, or a defect class the model has never seen can be
missed.

The model is never allowed to treat Normal as a defect: `NORMAL` uses green everywhere
and segmentation is skipped.

## 4. Segmentation scope

- The U-Net segments cracks only. It does not segment spalling, efflorescence, exposed
  reinforcement or corrosion staining.
- Inputs are resized to 256×256, so thin cracks can disappear and mask boundaries are
  coarse when upsampled.
- The mask is a probability threshold at 0.30, not a measurement of width, length, area
  in millimetres or depth.
- `crack_pixel_percentage` is relative to the image area. Camera distance and
  perspective change it.
- `min_crack_pixels=50` is an inherited heuristic, not a validated engineering
  criterion.
- A Crack prediction can produce a mask with zero pixels above threshold. This is a real
  model disagreement and is shown as such, not corrected.

## 5. Dataset and domain shift

- CODEBRIM contains bridge-defect crops with variable dimensions and lighting.
- DeepCrack is a small pavement/concrete benchmark; most images are 448×448.
- The classifier and segmenter were trained on different datasets and have never been
  jointly calibrated.
- Site images with shadows, moisture, blur, scale changes, markings or compression may
  behave differently.
- Train/validation/test leakage and site overlap were not independently audited.
- Prevalence was not matched to field conditions. A high balanced accuracy can still
  produce many false positives when defects are rare.

## 6. Video limitations

- Every decoded frame is inspected, so processing time grows with frame count and
  resolution. `video.max_processed_frames` (1,800) and `video.max_duration_seconds`
  (600 s) reject larger clips unless configuration changes.
- There is no tracking, temporal smoothing, motion compensation or aggregation across
  frames. Each frame is an independent image inspection; repeated defects are counted
  per frame.
- The annotated video preserves the source resolution, frame rate and duration but has
  no audio. It is a review aid, not evidence of continuous coverage.
- H.264 MP4 output depends on the bundled `imageio-ffmpeg` binary. If it is missing, the
  OpenCV `mp4v` fallback may not play in every browser; the UI reports this case.
- Browser preview of uploaded MOV/AVI files depends on the browser. The processed output
  is always MP4, which plays reliably.
- Motion blur, rolling shutter, autofocus hunting and changing illumination degrade
  accuracy; video quality is not estimated.

## 7. Input and operational limits

- Images: JPG/JPEG/PNG, up to 100 MB and 40 megapixels by default.
- Videos: MP4/MOV/AVI, up to 500 MB in the UI.
- Images are processed at model resolution but saved at original resolution; memory use
  grows with image size.
- First inference includes lazy loading and TensorFlow graph initialization.
- Per-stage latency depends on CPU/GPU, drivers, CUDA/cuDNN and thermal state.
- The app is single-user and local. There is no authentication, tenancy, audit log,
  retention policy or encryption at rest.
- TensorFlow 2.10 / Keras 2.10 / protobuf 3.x / Streamlit 1.31.1 are pinned for
  compatibility. Upgrading one component can break the stack.

## 8. Not a safety certification

This is a research and inspection-assistance prototype. It does not:

- certify structural integrity or remaining service life,
- replace a qualified engineer's inspection,
- detect all defect types or hidden/internal defects,
- measure crack width, depth or progression,
- provide a probability that a structure is safe.

Use the result to prioritize human review. Always inspect the original image, the
probability chart, the conditional segmentation reason and the report before acting.
