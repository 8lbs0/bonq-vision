# Red-circle detector: evaluation (mAP, IoU)

Single class `red_circle`, COCO-style metrics, computed by `bonq_vision/evaluate.py`.

```
python -m bonq_vision.synth --dataset data/synth_eval --n 600 --seed 1      # labelled test set
bonq-vision eval -m red --hfov 102 --data data/synth_eval --plots docs/eval --json docs/eval/synth_eval_results.json
```

## Metrics

| metric | meaning |
|---|---|
| IoU | overlap of predicted and true box: area(intersection) / area(union) |
| Precision (P) | fraction of detections that are the real target (IoU >= 0.5) |
| Recall (R) | fraction of real targets that were detected (IoU >= 0.5) |
| mAP50 | area under the precision-recall curve at IoU 0.5 (101-point, COCO). One class, so mAP = AP |
| mAP50-95 | mean AP over IoU thresholds 0.50, 0.55 ... 0.95 - rewards tight boxes |
| mIoU | mean IoU of the true positives |
| FP/neg | false detections per image that contains no target |

The detector outputs two tiers, so results are reported twice:

- **confirmed only** - `red_circle`: what the aircraft would act on.
- **confirmed + candidates** - also counts `red_candidate` (small red blobs, too far away to judge
  shape; ranked below confirmed detections). These are "go look closer" cues, so low precision
  here is expected and fine.

## Test set (synthetic)

600 top-down 1280x720 images from `bonq_vision.synth.make_dataset` (seed 1): grass/dirt
backgrounds, 6 black decoy circles, a red square, red ring and red bar per image (red items the
detector must reject), and
- altitude 8-90 m, drawn so target size in pixels is uniform (Camera Module 3 Wide, 102 deg HFOV);
- oblique view: circle squashed to 0.6-1.0 of its width;
- 20% of targets partly covered (finger-like bars over ~20-25% of the rim);
- 15% of images with no target (to measure false positives);
- brightness 0.6-1.3x, saturation 0.75-1.1x, sensor noise.

**These are synthetic numbers and an upper bound.** Real frames have glare, motion blur,
shadows, compression and colours the generator doesn't model. To score real data, label frames
(Roboflow / CVAT / Label Studio, YOLO export, class 0 = red_circle) into `images/` + `labels/`
and run the same `eval` command on that folder.

## Results (2026-10-28, commit after hue-window fix)

| | images | targets | P | R | mAP50 | mAP50-95 | mIoU | FP/neg image |
|---|---|---|---|---|---|---|---|---|
| **confirmed only** | 600 | 511 | **99.5%** | 80.8% | **0.800** | **0.749** | **0.950** | **0.000** |
| confirmed + candidates | 600 | 511 | 43.2% | 93.9% | 0.882 | 0.810 | 0.935 | 1.43 |

By target size in the image (confirmed only):

| target diameter | n | recall | mAP50 | mAP50-95 | mIoU |
|---|---|---|---|---|---|
| < 8 px | 12 | 0% (67% as candidate) | 0.000 | 0.000 | - |
| 8-14 px | 50 | 0% (94% as candidate) | 0.000 | 0.000 | - |
| 14-25 px | 93 | 73.1% | 0.733 | 0.625 | 0.915 |
| 25-50 px | 221 | 95.9% | 0.950 | 0.891 | 0.951 |
| > 50 px | 135 | 98.5% | 0.980 | 0.954 | 0.967 |

Partly covered targets: recall 73.4%, mAP50 0.733 (confirmed only).
Mean detector time 15-28 ms per 1280x720 image on the laptop; ~8 ms on the Pi 5.

### Reading it

- **Precision is ~100% and there are zero false detections on target-free images**: black decoys,
  red squares, rings and bars are never confirmed as the target.
- **mAP is held down by recall, not by false positives.** Below 14 px the detector deliberately
  doesn't confirm anything (it reports candidates instead), so those targets count as misses in
  the confirmed row. That accounts for 62 of the 98 missed targets.
- **Boxes are tight** (mIoU 0.95; AP stays flat up to IoU 0.8), which is why mAP50-95 is close to mAP50.
- Remaining misses at >= 14 px: partly covered targets and dark dirt patches that touch the target.

## Plots (`docs/eval/`)

| | |
|---|---|
| ![PR](eval/pr_curve.png) | ![F1](eval/f1_confidence.png) |
| ![AP vs IoU](eval/ap_vs_iou.png) | ![IoU](eval/iou_hist.png) |
| ![confusion](eval/confusion.png) | ![size](eval/recall_by_size.png) |

- **pr_curve** - precision vs recall at IoU 0.5; area under it = AP50.
- **f1_confidence** - F1 for each score cut-off; the dot is the best threshold.
- **ap_vs_iou** - AP at each IoU threshold; their mean is mAP50-95.
- **iou_hist** - IoU of every true positive.
- **confusion** - target vs background at IoU 0.5 (background/background is undefined for detection).
- **recall_by_size** - recall per target-size bin.

## Change log of findings

- Hue window was +/-10 around red. On the synthetic set, brown/orange dirt (hue +6..+10) merged
  into the target and broke its shape: mAP50 0.744, mAP50-95 0.610. Made the window lopsided,
  -10..+5 (real red plastic under the webcam leans magenta, -5..-1): **mAP50 0.800,
  mAP50-95 0.749, precision 97.2% -> 99.5%**.
