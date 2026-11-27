# Pipeline flow

## Image inspection

```text
Upload / bundled test image
        │
        ▼
validate JPG/JPEG/PNG, size, pixels, decode
        │
        ▼
EXIF transpose + RGB
        │
        ▼
┌──────────────────────────────────────┐
│ Multi-class classification (always)  │
│ ResNet-18 · 224×224 · ImageNet norm  │
│ six independent sigmoid scores       │
└──────────────────┬───────────────────┘
                   │
        predicted_class == "Crack"?
          │                     │
         yes                    no
          │                     │
          ▼                     ▼
┌───────────────────┐   ┌──────────────────────────────┐
│ Segmentation      │   │ Classification result only   │
│ Keras U-Net       │   │ No mask / overlay section    │
│ 256×256, t=0.30   │   └──────────────────────────────┘
└─────────┬─────────┘
          ▼
mask + red overlay + crack pixel percentage
          │
          ▼
annotated image + JSON report + downloads
```

There is no binary screening, no Grad-CAM stage and no camera input.

### Classification result

- Predicted class: highest-scoring active defect, or `Background` when no defect reaches
  the 0.5 threshold.
- Confidence: the selected class's sigmoid score.
- Probabilities: all six classes, shown as independent values.
- Inference time: measured around the model call.

### Conditional segmentation

| Predicted class | Segmentation |
| --- | --- |
| Crack | Runs |
| Spallation | Skipped |
| Efflorescence | Skipped |
| ExposedBars | Skipped |
| CorrosionStain | Skipped |
| Background (Normal) | Skipped |

Skipped segmentation always carries a human-readable reason. The UI does not render an
empty segmentation block for non-Crack results.

### Statuses

| Condition | `overall_status` | Headline |
| --- | --- | --- |
| Background | `NORMAL` | `NORMAL` (green) |
| Crack / Spalling / Efflorescence / Exposed Rebars / Rust | `DEFECT_DETECTED` | `<CLASS> DETECTED` (red) |
| Classifier exception | `ERROR` | `CLASSIFICATION ERROR` |

## Video inspection

```text
Upload MP4/MOV/AVI
        │
        ▼
OpenCV probe: fps, frames, resolution, duration
        │
        ▼
for every frame, sequentially:
    decode BGR → RGB → PIL
        │
        ▼
    image pipeline (classification always; segmentation only for Crack)
        │
        ├── overlay the segmentation mask in red on the original frame
        ├── draw a compact timestamp/class/confidence strip
        ├── write the frame to the annotated video
        ├── save original/annotated/mask/overlay for defect frames only
        ├── count class distribution
        └── report progress
        │
        ▼
annotated.mp4 (H.264) + summary.json + crack_frames.zip
```

### Frame rules

- Every decoded frame is inspected, so the output keeps the source frame count, frame
  rate and duration.
- Frames are read sequentially; the video is never loaded fully into memory.
- `video.max_processed_frames` (1,800 by default) and `video.max_duration_seconds`
  (600 s) reject oversized clips before processing.
- The annotated video uses the source resolution and is encoded as H.264 MP4 through
  the bundled `imageio-ffmpeg` binary; OpenCV `mp4v` is the fallback if FFmpeg is
  unavailable.
- A segmentation failure keeps that frame without a crack overlay and records the
  error instead of aborting the video.

### Per-frame fields

Every frame records:

- frame number and timestamp in seconds / `MM:SS.s`
- predicted class and display label
- confidence
- classification inference time
- whether segmentation was performed
- segmentation inference time when applicable
- crack pixel percentage when applicable
- overall status
- original, annotated, mask and overlay paths for defect frames

### Video summary

- frames processed and classified
- Crack frames, segmented Crack frames, Normal frames and other-defect frames
- distribution across all six classes (Normal shown in green)
- errors and cancellation state
- source metadata and annotated-video metadata (codec, resolution, fps, frames, duration)
- total processing time
- `crack_frames.zip` when there is at least one Crack frame

## Artifact naming

| Artifact | File |
| --- | --- |
| Original image / frame | `original.png` |
| Annotated image / frame | `annotated.png` |
| Binary mask at original resolution | `mask.png` (Crack only) |
| White-on-black mask visualization | `mask_visualization.png` (Crack only) |
| Red segmentation overlay | `overlay.png` (Crack only) |
| Image report | `report.json` |
| Video summary | `summary.json` |
| Crack frame archive | `crack_frames.zip` |
| Optional annotated video | `annotated.mp4` |

## Failure behavior

| Failure | User sees |
| --- | --- |
| Invalid image/video | Inline validation error; no report |
| Missing checkpoint | Error naming the missing file; no fabricated result |
| Classifier failure | `ERROR` report with the exception |
| Segmentation failure | Crack classification retained; segmentation error shown |
| Frame decode failure | Frame skipped, error recorded, processing continues |
| Annotated writer failure | Inspection continues; no annotated path claimed |
| Unsupported codec | Explicit OpenCV error; no summary claiming success |

## Timing

`total_inference_time_ms` includes classification, conditional segmentation and
visualization composition. Per-stage timings are measured separately. The first run
also pays lazy model loading and TensorFlow initialization; later runs reuse cached
models.
