# Architecture

## Design goals

1. **Protect the source projects.** The three model folders are read-only. All new
   code, configuration, UI, tests, outputs and documentation live in
   `Unified Concrete Inspection System/`.
2. **Use the original checkpoints exactly.** Class order, 224×224 ImageNet
   preprocessing, 256×256 `/255` segmentation preprocessing and the 0.30 threshold are
   reproduced from the original notebooks.
3. **Multi-class first.** There is no binary screening stage. Every image or video
   frame reaches the classifier.
4. **Conditional segmentation.** The segmenter runs only when the predicted class is
   exactly `Crack`.
5. **Fail visibly.** A classification failure is an `ERROR` report with the exception
   recorded. A segmentation failure preserves the classification and records the error.
6. **Keep UI and inference separate.** Streamlit code never imports TensorFlow directly
   and never loads checkpoints itself.

## Component map

```text
app.py
├── ui/components.py, ui/styles.py
│     presentation and charts only
│
├── pipeline/inspection_pipeline.py
│     routing, timing, report assembly, artifacts
│     ├── pipeline/multiclass_classifier.py  (PyTorch, 224×224)
│     ├── pipeline/crack_segmenter.py        (lazy Keras, 256×256)
│     ├── pipeline/image_processor.py        (load/save/metadata)
│     ├── pipeline/model_registry.py         (load once)
│     └── pipeline/report_generator.py       (schema + persistence)
│
├── utils/video_processor.py
│     OpenCV probe, full-frame loop, annotated MP4, summary
│
├── utils/labels.py
│     original class order, UI labels, red/green mapping
│
└── utils/config.py, validation.py, file_utils.py, visualization.py
```

## Module responsibilities

| Module | Responsibility | Must not do |
| --- | --- | --- |
| `app.py` | Navigation, uploads, state, progress, downloads | Run model code inline |
| `ui/components.py` | Status banners, probability bars, result and video rendering | Perform inference |
| `ui/styles.py` | Light dashboard theme and red/green design tokens | — |
| `pipeline/inspection_pipeline.py` | Classification-first routing, timing, artifact naming, report assembly | Depend on Streamlit |
| `pipeline/multiclass_classifier.py` | Verify checkpoint classes, load ResNet-18 head, independent sigmoid inference | Apply softmax |
| `pipeline/crack_segmenter.py` | Lazy TensorFlow load, 256×256 preprocessing, threshold mask | Load TensorFlow for non-Crack images |
| `pipeline/image_processor.py` | Image loading, PNG saving and metadata | Decide routing |
| `pipeline/model_registry.py` | Thread-safe lazy instantiation of both models | Eagerly load both models |
| `pipeline/report_generator.py` | Schema validation and JSON persistence | Invent scores |
| `utils/video_processor.py` | Metadata, sequential frame loop, red crack overlays, H.264 annotated MP4, crack ZIP | Buffer the whole video |
| `utils/labels.py` | Preserve internal class order, map `Background` → `Normal`, define colours | Change model output |
| `utils/validation.py` | Extension, byte, pixel and readable-image checks | Trust uploaded extensions |

## Model boundaries

### Multi-class classifier

- **Checkpoint:** a dictionary with `model_state_dict`, `classes`, epoch, optimizer
  state and history.
- **Architecture:** ResNet-18 with the original custom head:
  `Dropout(0.3) → Linear(512,256) → ReLU → Dropout(0.2) → Linear(256,6)`.
- **Loss at training time:** `BCEWithLogitsLoss`, so the six outputs are independent
  sigmoid probabilities.
- **Preprocessing:** RGB → `Resize((224,224))` → `ToTensor()` → ImageNet
  `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`.
- **Class order:** `Crack, Spallation, Efflorescence, ExposedBars, CorrosionStain,
  Background`.
- **Prediction:** highest-scoring non-Background class at or above 0.5; otherwise
  `Background`.
- **Confidence:** the sigmoid score of the selected class. For `Background`, this is the
  model's Background score, not a calibrated probability that every defect is absent.

### Crack segmenter

- **Checkpoint:** a full Keras model at
  `Crack Segmentation/crack_segmentation_model_unet.keras`.
- **Preprocessing:** RGB → bilinear resize 256×256 → float `/255`. The saved model
  already contains MobileNetV2 preprocessing, matching the original evaluation
  notebook.
- **Output:** 256×256 probability map; boolean mask at threshold `0.30`.
- **Crack area:** `crack_pixels / 256²`, returned as a percentage.
- **Visual mask:** nearest-neighbour resized to the original image dimensions.
- **Overlay:** red `(220, 38, 38)` at alpha `0.55`.

TensorFlow is imported lazily on the first Crack segmentation. A Normal, Spalling,
Efflorescence, ExposedBars or Rust inspection does not initialize it.

## Routing and status

```python
classification = classifier.predict(image)
predicted = classification.prediction

if predicted == "Crack":
    segmentation = segmenter.predict(image)
else:
    segmentation = skipped
```

`overall_status` has only three values:

| Condition | Status | UI |
| --- | --- | --- |
| `Background` | `NORMAL` | Green, headline `NORMAL` |
| Any of the five defect classes | `DEFECT_DETECTED` | Red, headline `<CLASS> DETECTED` |
| Classification exception | `ERROR` | Graphite, no defect claim |

`Background` is never counted as a defect. The UI label is **Normal** even though the
JSON keeps `predicted_class: "Background"` for traceability.

## Error isolation

- **Classification fails:** an `ERROR` report is written with the exception, original
  image and error banner. Segmentation is not attempted.
- **Segmentation fails:** the Crack classification remains; `overall_status` stays
  `DEFECT_DETECTED`; `segmentation.performed` is `false`; the error is in `errors`.
- **Frame decode fails:** the frame is skipped and the error is recorded in the video
  summary; later frames continue.
- **Annotated writer fails:** processing continues, the error is recorded, and no
  annotated path is claimed.
- **Saving fails:** the exception reaches the UI, which shows an error instead of a
  partial success.

## State and performance

- `ModelRegistry` uses an `RLock` and loads each model at most once.
- Streamlit reuses one pipeline with `@st.cache_resource`.
- PyTorch runs in `eval()` with `torch.inference_mode()`.
- Video decoding is incremental. The full video is never held in memory.
- Per-frame timings are measured around each model call; total time includes routing
  and visualization composition.

## Persistence

- Image IDs: `INS-<UTC timestamp>-<hex>`.
- Video IDs: `VID-<UTC timestamp>-<hex>`.
- Image folders: `outputs/images/<inspection_id>/`.
- Video folders: `outputs/videos/<video_id>/`.
- Flat index: a copy of every image report and video summary in `outputs/reports/`.
- Paths in JSON are POSIX and relative to this integration folder whenever possible.

## Colour system

| Class | UI label | Colour role | Hex family |
| --- | --- | --- | --- |
| Crack | Crack | Defect red | `#b91c1c` |
| Spallation | Spalling | Defect red | `#c2410c` |
| Efflorescence | Efflorescence | Defect red | `#dc2626` |
| ExposedBars | Exposed Rebars | Defect red | `#991b1b` |
| CorrosionStain | Rust | Defect red | `#9a3412` |
| Background | Normal | Normal green | `#15803d` |
