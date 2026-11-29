# Pretrained checkpoint adapter evidence

Reviewed on 2026-11-29 with Ultralytics 8.4.220. The official YOLO11s and
YOLO26s PyTorch checkpoints were loaded from the Ultralytics assets release
`v8.4.0` and exercised on CPU through the project prediction adapter.

| Checkpoint | Official asset | SHA-256 | License reported by Ultralytics | Smoke result |
| --- | --- | --- | --- | --- |
| YOLO11s | [yolo11s.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt) | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` | AGPL-3.0 by default; Enterprise license is an alternative | 155 valid boxes |
| YOLO26s | [yolo26s.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` | AGPL-3.0 by default; Enterprise license is an alternative | 140 valid boxes |

Both checkpoints loaded as 80-class detection models with the expected `s`
scale. The adapter returned boxes in original image coordinates and each box
passed the project's finite, positive-area, image-bounds validation. The test
used the Ultralytics package asset `bus.jpg` (810 x 1080; SHA-256
`c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63`). This
was a one-image interface smoke test, not an accuracy evaluation.

For the explainability compatibility check, LIME generated valid artifacts for
both new checkpoints using 20 perturbations each. Grad-CAM completed with the
official YOLOv8s checkpoint and rejects YOLO11s/YOLO26s explicitly because its
current raw-head target and selected feature layers are YOLOv8s-specific. These
explanation smokes are also not accuracy results.

Ultralytics states that its trained models are AGPL-3.0 by default and offers
an Enterprise license for uses that do not meet the AGPL terms. Its guidance
describes AGPL use as requiring release of the complete corresponding project
under AGPL; private or commercial uses that cannot meet those terms need an
Enterprise license. The project's operational use must be checked against the
applicable terms; recording `checkpoint_license` in a run is provenance, not a
license grant or approval. See the [Ultralytics license page](https://www.ultralytics.com/license).

## OpenTrafficCam reference

OpenTrafficCam's OTVision software repository is GPL-3.0; that license label
does not establish the license of a separately supplied checkpoint. OTVision is
a detection and tracking application, not a uniquely identified pretrained
checkpoint. Its documentation says detection defaults to `yolov8s.pt` and
accepts a user-supplied weight name or file path
([repository](https://github.com/OpenTrafficCam/OTVision),
[weight option](https://opentrafficcam.org/OTVision/usage/detect/)). The reviewed
sources do not identify a separate official OpenTrafficCam checkpoint to load
as an additional model reference, so this change adds no OpenTrafficCam-specific
adapter. The documented default weight name can be evaluated through the
existing YOLOv8s adapter only after the exact file and its provenance are
captured; any custom OTVision weight needs its own source, version, digest,
classes, license and architecture verification before use.
