---
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
base_model: timm/vit_large_patch16_dinov3.lvd1689m
library_name: timm
pipeline_tag: image-classification
tags:
  - image-classification
  - lora
  - video-frames
  - not-for-all-audiences
  - nsfw
---

# JAV act classifier

> **NSFW / 18+.** This model classifies adult video frames. Its class names are explicit. For adults only.

An image classifier for single video frames. It labels a frame with one of 14 classes:
`bj, cowgirl, doggy, fingering, handjob, missionary, not_sex, other, side, standing, titjob, cunnilingus, 3p, footjob`. Intended for adult material you are legally
allowed to hold and process.

## Files

| File | What it is |
|---|---|
| `frame_act_head.pt` | LoRA (rank 16 on every Linear of the last 8 blocks) deltas for the backbone, plus the linear head, feature mean/std and class list (8.5 MB) |
| `frame_act_head.fp8.pt` | Optional FP8 activation calibration for the same model (opt-in, CUDA only) |
| `frame_act_head_decensored.pt` | **Decensored head**: the same architecture and format, trained on demosaiced frames, for video that has no mosaic (see [Decensored head](#decensored-head)) (8.5 MB) |

Use `frame_act_head.pt` on mosaiced (censored) video and `frame_act_head_decensored.pt` on video whose mosaic was
already removed. Each head is better on the kind of frame it was trained on.

The backbone is **not** included. It is [`timm/vit_large_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m)
(DINOv3 ViT-L/16), downloaded separately; its license (the DINOv3 License) applies to the backbone and, as a
derivative, you should read it before reusing these weights.

## Usage

### GUI

Launch the Tkinter interface with:

```powershell
python classify_ui.py
```

The GUI discovers every `.pt` and `.pth` checkpoint in this folder and lets you switch or refresh the model list
without editing code. It supports multiple videos, uses the SimpleVRPlayer master JSON by default, and shows command,
log, timing, and stop controls. The FP8 file is an experimental calibration artifact and may not be usable as a
standalone classifier head.

### Command line

Fetch the file and load it with `torch.load(..., weights_only=True)`. The dict holds `head`, `mu`, `sd`, `classes`,
`backbone`, `crop` (224x384), `dtype` (bfloat16), `lora` and `lora_scale`. The LoRA deltas are merged into the backbone's
Linear layers (`W + scale * B @ A`), and the head is applied to `[CLS, mean]` features (centre crop averaged with
its horizontal flip), standardised with `mu` / `sd`.

By default, classifications are added to the Godot SimpleVRPlayer master library at
`%APPDATA%\Godot\app_userdata\SimpleVRPlayer\vr_player_videos.json`. Existing player metadata, such as
`corrections`, is preserved while the video's path and timestamps are replaced:

```powershell
python classify_video.py tester.mp4
```

Supply `--output another.json` for a standalone library in the same shape as `example.json`.

The script uses CUDA with bfloat16 when available, otherwise CPU float32. It samples every five seconds by default,
median-smooths the class scores over ten seconds, and records only sustained primary-act transitions. `not_sex`,
`other`, and `3p` are excluded by default from primary transitions; the raw scores remain available with
`--score-output`.

For side-by-side 180-degree VR video, select one eye before the frame is converted or resized:

```powershell
python classify_video.py VIDEO.mp4 --stereo-sbs left --output acts.json
```

Long videos use hysteresis by default; boundary refinement is opt-in for tighter timestamps. Common options include:

```powershell
python classify_video.py VIDEO.mp4 --stereo-sbs left --sample-interval 5 --min-segment 15
python classify_video.py VIDEO.mp4 --stereo-sbs left --refine-boundaries
python classify_video.py VIDEO.mp4 --event-mode multi --ignore-label not_sex --ignore-label other
python classify_video.py DECENSORED.mp4 --checkpoint frame_act_head_decensored.pt
```

The default event detector is conservative enough to avoid treating isolated threshold crossings as scene changes.
On 4K/8K VR video, frame seek/decode is normally the dominant cost. The default five-second cadence is approximately
60% faster than two-second sampling on the controlled 8K test while preserving all five acts. Boundary refinement is
disabled by default because it adds extra 8K seeks; enable it only when sub-sample timestamp accuracy is more important.
`--batch-size` controls only inference throughput and does not change event results. To diagnose uncertain weights or
inputs, preserve the full score timeline with `--score-output scores.json`. The script prints SHA-256 hashes for both
weight files plus decode, preprocessing, inference, and segmentation timings for every run; pin a reviewed copy with
`--expected-checkpoint-sha256` and `--expected-backbone-sha256`.

Install the runtime dependencies with `python -m pip install -r requirements.txt`. Do not rename or move the local
backbone directory unless `--backbone-dir` is supplied. The classifier checkpoint is loaded with PyTorch restricted
`weights_only=True`; it is never deserialized as unrestricted Python code.

## Output classes

The head has 14 outputs, in this order (the same order as the `classes` list in the checkpoint):

| Index | Class |
|---|---|
| 0 | bj |
| 1 | cowgirl |
| 2 | doggy |
| 3 | fingering |
| 4 | handjob |
| 5 | missionary |
| 6 | not_sex |
| 7 | other |
| 8 | side |
| 9 | standing |
| 10 | titjob |
| 11 | cunnilingus |
| 12 | 3p |
| 13 | footjob |

How to read the outputs:
- **Multi-label.** Each class is scored independently with a sigmoid (the model was trained with binary cross-entropy),
  so the 14 values do not sum to 1 and a frame can have several classes at once, e.g. a position plus `3p`.
  Do not apply a softmax or take only the argmax unless you want a single best guess.
- **Not calibrated.** Training used per-class positive weighting, so a value of 0.5 is a reasonable starting threshold,
  not a true probability. Tune thresholds per class on your own data if it matters.
- `not_sex` and `other` are ordinary classes, not "none of the above"; a frame with no act can score low on all 14.

## Training

LoRA fine-tuning of the backbone plus a linear head, 8 epochs, bf16, on frames labelled by the author. The labels
reflect one person's judgement.

## Evaluation

Held-out validation split grouped by video: **mAP 0.917, top-1 accuracy 0.903**. (These numbers are for `frame_act_head.pt`.)

Per-class average precision:

| Class | AP |
|---|---|
| bj | 0.979 |
| cowgirl | 0.942 |
| doggy | 0.985 |
| fingering | 0.901 |
| handjob | 0.904 |
| missionary | 0.963 |
| not_sex | 0.838 |
| other | 0.820 |
| side | 0.964 |
| standing | 0.980 |
| titjob | 0.959 |
| cunnilingus | 0.941 |
| 3p | 0.951 |
| footjob | 0.709 |

## Decensored head

`frame_act_head_decensored.pt` is for frames from video whose mosaic has already been removed. It has the same
backbone, LoRA layout, input pipeline, classes and checkpoint format as the main head, so it loads and runs the same
way.

**Training data.** The same 12,311 labelled frames (dataset v13), each replaced by a demosaiced copy made with Jasna's
still-image mode (Stable Diffusion 1.5 inpainting, `sd-15-jav` model, default settings). The labels are unchanged.
1,417 frames that were already demosaiced at the source are included as they are. Same recipe: LoRA plus linear
head, 8 epochs, bf16.

**Evaluation.** Real decensored video in the author's pipeline is restored with Jasna's **LTX** video model, not SD.
The test set is therefore 531 **real LTX-demosaiced twins**: the same moment as a labelled mosaiced frame, taken from
the LTX-restored video, from movies held out of training. A validation run of this recipe (80% of the movies) was
compared with the main recipe trained on the same movies:

| | Decensored recipe | Main (mosaic) recipe |
|---|---|---|
| LTX twins: mAP / top-1 | **0.856 / 0.955** | 0.839 / 0.938 |
| The same 531 frames, mosaiced: mAP | 0.881 | **0.901** |
| Own validation split (SD frames / mosaiced frames): mAP | 0.913 | 0.917 |

Per-class AP on the 531 LTX twins:

| Class | n | Decensored | Main |
|---|---|---|---|
| bj | 80 | 0.990 | 0.987 |
| cowgirl | 110 | 0.990 | 0.989 |
| doggy | 126 | 0.994 | 0.993 |
| fingering | 7 | **0.940** | 0.856 |
| handjob | 34 | **0.708** | 0.663 |
| missionary | 134 | 0.992 | 0.990 |
| other | 21 | **0.414** | 0.351 |
| side | 21 | 0.938 | **0.961** |
| standing | 49 | 0.971 | 0.964 |
| titjob | 33 | 0.925 | 0.910 |
| cunnilingus | 3 | 0.478 | 0.478 |
| 3p | 45 | 0.936 | 0.932 |

(`not_sex` and `footjob` have no positives among these twins.) On the common classes the two heads are equal. On
the hard classes (fingering, handjob, other) the decensored head is 0.05-0.09 AP better on LTX frames and about as much
worse on mosaiced frames. The shipped file was then trained on all frames, with no held-out split.

Caveats: some classes have very few test frames (fingering 7, cunnilingus 3, other and side 21), so those APs are
noisy. The twin labels were copied from the mosaiced frames before a later relabel. There is one split and one seed.
The head was trained on SD output and tested on LTX output. How it does on other demosaicing methods is untested,
and older or poorer demosaics may do worse.

## Limitations

- Weakest classes: footjob (0.71), other (0.82) and not_sex (0.84).
- The main head is trained mostly on mosaiced frames and is weaker on demosaiced video (use the decensored head there),
  and the decensored head is weaker on mosaiced video.
- Labels come from a single annotator, and the validation split is one split, so treat the numbers as indicative.
- Not a general content-moderation or safety classifier.
