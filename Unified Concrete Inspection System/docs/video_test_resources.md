# Test media and video sources

## Bundled videos

All bundled videos are **under 10 seconds** and are generated from the ten real test
images in `testing_data/images/` using a slow pan/zoom. They are review clips, not
third-party inspection footage and not new photographs.

| File | Duration | Source images | Purpose |
| --- | --- | --- | --- |
| `crack_inspection_01.mp4` | 7.2 s | `crack_01.jpg`, `crack_03.jpg`, `crack_02.jpg` | Camera-like pass across crack surfaces |
| `crack_closeup_01.mp4` | 4.8 s | `crack_02.jpg`, `crack_01.jpg` | Close-up crack inspection |
| `defect_inspection_01.mp4` | 9.7 s | `spalling_01.jpg`, `efflorescence_01.jpg`, `exposed_rebar_01.jpg`, `rust_01.jpg` | Surfaces with other defects |
| `defect_free_inspection_01.mp4` | 4.8 s | `defect_free_01.jpg`, `defect_free_02.jpg` | Normal concrete surfaces |

Recreate them deterministically:

```bash
cd "Unified Concrete Inspection System"
.venv/Scripts/python.exe testing_data/generate_test_videos.py
```

The generator is `testing_data/generate_test_videos.py`; it writes 640×480 MP4 files at
12 FPS with OpenCV's `mp4v` codec.

## Source datasets and licenses

### CODEBRIM

- **Dataset:** COncrete DEfect BRidge IMage Dataset
- **URL:** <https://doi.org/10.5281/zenodo.2620293>
- **License:** custom, non-commercial research and educational use. The dataset authors
  reserve other rights.
- **Citation:** Martin Mundt, Sagnik Majumder, Sreenivas Murali, Panagiotis Panetsos,
  Visvanathan Ramesh. *Meta-Learning Convolutional Neural Architectures for Multi-target
  Concrete Defect Classification with the COncrete DEfect BRidge IMage Dataset.* CVPR
  2019.
- **Use here:** copied from the CODEBRIM dataset already present in the protected
  multi-class folder. No new download was performed.

### DeepCrack

- **Dataset:** DeepCrack benchmark
- **URL:** <https://github.com/yhlleo/DeepCrack>
- **License:** the authors state that part of the original images and all annotated maps
  are copyrighted and restricted to non-commercial research and educational use.
- **Citation:** Yahui Liu, Jian Yao, Xiaohu Lu, Renping Xie, Li Li. *DeepCrack: A Deep
  Hierarchical Feature Learning Architecture for Crack Segmentation.* Neurocomputing
  2019.
- **Use here:** copied from the DeepCrack images already present in the protected
  segmentation folder. No new download was performed.

The generated videos are derivative review clips of these images and inherit the same
non-commercial restrictions. Do not redistribute this testing folder commercially.

## External video options (not downloaded)

The requirement is satisfied by the four bundled clips, so no external video was
downloaded and no claim is made that one was. If you later want real handheld footage,
these sources are worth checking manually:

| Source | Access | Notes |
| --- | --- | --- |
| Pexels video search | <https://www.pexels.com/search/videos/concrete%20crack/> | Pexels license; verify the license on each clip page |
| DVIDS | <https://www.dvidshub.net/search?q=concrete%20inspection> | US Department of Defense imagery; check the item's public-domain status |
| ROSA P (US DOT) | <https://rosap.ntl.bts.gov/> | Transportation research archive; check the item-level rights statement |

Manual inclusion rules:

1. Keep the clip under 10 seconds for the testing collection.
2. Prefer MP4 (H.264) and keep it under the app's 500 MB upload limit.
3. Record the exact source URL, author, license and download date in
   `testing_data/manifest.json`.
4. Do not bypass logins, paywalls or download restrictions.
5. Do not claim a clip is included until it is actually present and playable.

## Why no external footage was necessary

The pipeline's video functionality is exercised with real concrete surfaces and actual
model outputs. The generated clips are small, reproducible, legally traceable to the
project's existing datasets, and each is shorter than ten seconds.
