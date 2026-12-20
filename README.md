

# JAV act classifier

A classifier for vr videos. It labels the beginning of a section/act/position until the next identified position with one of 14 classes:
`bj, cowgirl, doggy, fingering, handjob, missionary, not_sex, other, side, standing, titjob, cunnilingus, 3p, footjob`. Intended for adult vr videos with mosaics (or without).
Example output:
```
{
  "version": 1,
  "videos": {
    "DSVR-xxxx.mp4": {
      "path": "G:/DSVR-xxxx.mp4",
      "timeStamps": [
        {
          "name": "handjob",
          "ts": 490.0
        },
        {
          "name": "bj",
          "ts": 660.0
        },
        {
          "name": "handjob",
          "ts": 720.0
        },
        {
          "name": "handjob",
          "ts": 915.0
        },
        {
          "name": "bj",
          "ts": 980.0
        },
        {
          "name": "handjob",
          "ts": 1020.0
        },
        {
          "name": "cowgirl",
          "ts": 1650.0
        },
        {
          "name": "handjob",
          "ts": 1825.0
        },
        {
          "name": "cowgirl",
          "ts": 1865.0
        },
        {
          "name": "handjob",
          "ts": 1945.0
        },
        {
          "name": "titjob",
          "ts": 2145.0
        },
        {
          "name": "handjob",
          "ts": 2185.0
        },
        {
          "name": "bj",
          "ts": 2330.0
        },
        {
          "name": "handjob",
          "ts": 2355.0
        },
        {
          "name": "bj",
          "ts": 2375.0
        },
        {
          "name": "cunnilingus",
          "ts": 2500.0
        },
        {
          "name": "cowgirl",
          "ts": 2590.0
        },
        {
          "name": "cowgirl",
          "ts": 2655.0
        },
        {
          "name": "cowgirl",
          "ts": 2810.0
        },
        {
          "name": "doggy",
          "ts": 3265.0
        },
        {
          "name": "missionary",
          "ts": 3445.0
        },
        {
          "name": "fingering",
          "ts": 3715.0
        },
        {
          "name": "missionary",
          "ts": 3730.0
        }
      ]
    }
  }
}

```

## Files

| File | What it is |
|---|---|
| `censored.pt` | LoRA (rank 16 on every Linear of the last 8 blocks) deltas for the backbone, plus the linear head, feature mean/std and class list (8.5 MB) |
| `decensored.pt` | Decensored head: the same architecture and format, trained on demosaiced frames, for video that has no mosaic (see [Decensored head](#decensored-head)) (8.5 MB) |

Use `censored.pt` on mosaiced (censored) video and `decensored.pt` on video whose mosaic was
already removed. Each head is better on the kind of frame it was trained on.

The backbone is not included. It is [`timm/vit_large_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m)
(DINOv3 ViT-L/16), downloaded separately.

## Usage

### GUI

Launch the Tkinter interface with:

```powershell
python classify_ui.py
```

The basic GUI discovers every `.pt` and `.pth` checkpoint in this folder and lets you switch or refresh the model list
without editing code. It supports multiple videos, uses the the SimpleVRPlayer master JSON by default, and shows command,
log, timing, and stop controls. If SimpleVRPlayer is not installed it defaults to markers.json but you can enter any custom name or location you like.

<img width="500" height="600" alt="Screenshot 2026-12-19 192959" src="https://github.com/user-attachments/assets/70ba858a-7b1a-4f5c-a23e-aa24c5334490" />

### Command line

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
python classify_video.py DECENSORED.mp4 --checkpoint decensored.pt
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

