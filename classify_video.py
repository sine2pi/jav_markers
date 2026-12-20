#!/usr/bin/env python3
"""Classify acts in videos and write timestamped events to JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BACKBONE = SCRIPT_DIR / "vit_large_patch16_dinov3.lvd1689m"
DEFAULT_CHECKPOINT = SCRIPT_DIR / "frame_act_head.pt"
APPDATA_DIR = os.environ.get("APPDATA")
DEFAULT_OUTPUT = SCRIPT_DIR / "markers.json"
# DEFAULT_OUTPUT = (
#     Path(APPDATA_DIR)
#     / "Godot"
#     / "app_userdata"
#     / "SimpleVRPlayer"
#     / "vr_player_videos.json"
#     if APPDATA_DIR
#     else SCRIPT_DIR / "acts.json"
# )
DEFAULT_EXCLUDED_LABELS = ("not_sex", "other", "3p")
IMAGE_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
IMAGE_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]

@dataclass(frozen=True)
class ModelBundle:
    backbone: nn.Module
    head_weight: torch.Tensor
    head_bias: torch.Tensor
    feature_mean: torch.Tensor
    feature_std: torch.Tensor
    classes: tuple[str, ...]
    crop: tuple[int, int]
    device: torch.device
    dtype: torch.dtype
    checkpoint_sha256: str
    backbone_sha256: str

@dataclass(frozen=True)
class ScoreTimeline:
    timestamps: np.ndarray
    scores: np.ndarray
    duration: float

@dataclass
class PipelineTimings:
    decode_seconds: float = 0.0
    preprocessing_seconds: float = 0.0
    inference_seconds: float = 0.0
    samples: int = 0

    @property
    def total_seconds(self) -> float:
        return self.decode_seconds + self.preprocessing_seconds + self.inference_seconds

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify acts in video frames and append timestamped results to JSON."
    )
    parser.add_argument("videos", nargs="+", type=Path, help="Video file(s) to classify.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Godot master JSON to update (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Classifier head checkpoint. Use frame_act_head_decensored.pt for decensored video.",
    )
    parser.add_argument(
        "--backbone-dir",
        type=Path,
        default=DEFAULT_BACKBONE,
        help="Directory containing the local DINOv3 backbone weights.",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=5.0,
        help="Seconds between coarse classifications (default: 5.0).",
    )
    parser.add_argument(
        "--entry-threshold",
        "--threshold",
        dest="entry_threshold",
        type=float,
        default=0.6,
        help="Score required to start an act state (default: 0.6).",
    )
    parser.add_argument(
        "--exit-threshold",
        type=float,
        default=0.4,
        help="Score below which an active act may end (default: 0.4).",
    )
    parser.add_argument(
        "--smooth-window",
        type=float,
        default=10.0,
        help="Centered median smoothing window in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--min-on",
        type=float,
        default=4.0,
        help="Seconds a candidate act must persist before starting (default: 4.0).",
    )
    parser.add_argument(
        "--min-off",
        type=float,
        default=4.0,
        help="Seconds an act must remain inactive before ending (default: 4.0).",
    )
    parser.add_argument(
        "--min-segment",
        type=float,
        default=15.0,
        help="Minimum emitted segment length in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--score-margin",
        type=float,
        default=0.05,
        help="Required lead over the second-best act in primary mode (default: 0.05).",
    )
    parser.add_argument(
        "--event-mode",
        choices=("primary", "multi"),
        default="primary",
        help="Emit one dominant act at a time or independent per-label segments.",
    )
    parser.add_argument(
        "--ignore-label",
        action="append",
        default=None,
        help="Label to exclude from events. Repeat to exclude multiple labels; defaults "
        "to not_sex, other, and 3p.",
    )
    parser.add_argument(
        "--stereo-sbs",
        choices=("none", "left", "right"),
        default="none",
        help="Crop one eye from a side-by-side video before processing (default: none).",
    )
    parser.add_argument(
        "--refine-boundaries",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-sample around coarse events for tighter timestamps (default: disabled).",
    )
    parser.add_argument(
        "--refine-interval",
        type=float,
        default=0.5,
        help="Seconds between boundary-refinement samples (default: 0.5).",
    )
    parser.add_argument(
        "--refine-window",
        type=float,
        default=8.0,
        help="Seconds to inspect on each side of a coarse boundary (default: 8.0).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of timestamps processed together (default: 1).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--score-output",
        type=Path,
        default=None,
        help="Optional JSON destination for raw and smoothed class scores.",
    )
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=None,
        help="Reject the classifier checkpoint unless its SHA-256 matches this value.",
    )
    parser.add_argument(
        "--expected-backbone-sha256",
        default=None,
        help="Reject the backbone safetensors unless its SHA-256 matches this value.",
    )
    return parser.parse_args()

def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return torch.device(requested)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify_file_hash(path: Path, expected: str | None, label: str) -> str:
    actual = sha256_file(path)
    if expected and actual.lower() != expected.lower():
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected.lower()}, got {actual}."
        )
    return actual

def require_tensor(
    value: object,
    name: str,
    expected_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Checkpoint entry {name!r} is not a tensor.")
    if expected_shape is not None and tuple(value.shape) != expected_shape:
        raise ValueError(
            f"Checkpoint entry {name!r} has shape {tuple(value.shape)}, "
            f"expected {expected_shape}."
        )
    if value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError(f"Checkpoint entry {name!r} contains NaN or infinity.")
    return value

def validate_backbone_state(state: dict[str, torch.Tensor]) -> None:
    if not state:
        raise ValueError("The backbone safetensors file contains no tensors.")
    for name, value in state.items():
        require_tensor(value, f"backbone.{name}")
    sample_shapes = [name for name, value in state.items() if value.numel() == 0]
    if sample_shapes:
        raise ValueError(f"Backbone tensors are unexpectedly empty: {sample_shapes[:5]}")

def validate_checkpoint(checkpoint: object) -> dict[str, object]:
    if not isinstance(checkpoint, dict):
        raise TypeError("The classifier checkpoint must contain a dictionary.")
    required = {"head", "mu", "sd", "classes", "crop", "lora", "lora_scale"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing required entries: {sorted(missing)}")

    classes = checkpoint["classes"]
    crop = checkpoint["crop"]
    head = checkpoint["head"]
    lora = checkpoint["lora"]
    if (
        not isinstance(classes, (list, tuple))
        or not classes
        or len(classes) != len(set(classes))
        or not all(isinstance(item, str) and item for item in classes)
    ):
        raise ValueError("Checkpoint classes must be a non-empty list of unique strings.")
    if (
        not isinstance(crop, (list, tuple))
        or len(crop) != 2
        or not all(isinstance(item, int) and item > 0 for item in crop)
    ):
        raise ValueError("Checkpoint crop must contain two positive integers.")
    if not isinstance(head, dict) or not isinstance(lora, dict):
        raise TypeError("Checkpoint head and LoRA entries must be dictionaries.")

    feature_count = 2 * 1024
    class_count = len(classes)
    head_weight = require_tensor(
        head.get("1.weight"),
        "head.1.weight",
        (class_count, feature_count),
    )
    require_tensor(head.get("1.bias"), "head.1.bias", (class_count,))
    require_tensor(checkpoint["mu"], "mu", (feature_count,))
    feature_std = require_tensor(checkpoint["sd"], "sd", (feature_count,))
    if not torch.all(feature_std > 0).item():
        raise ValueError("Checkpoint feature standard deviations must all be positive.")
    if float(head_weight.float().std()) <= 1e-8:
        raise ValueError("Classifier head weights are constant or collapsed.")
    if not lora:
        raise ValueError("Checkpoint contains no LoRA deltas.")
    for key, value in lora.items():
        if not isinstance(key, str):
            raise TypeError("LoRA tensor names must be strings.")
        tensor = require_tensor(value, f"lora.{key}")
        if tensor.numel() == 0 or tensor.is_floating_point() and not torch.any(tensor != 0):
            raise ValueError(f"LoRA entry {key!r} is empty or completely zero.")

    scale = checkpoint["lora_scale"]
    if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Checkpoint LoRA scale must be a finite positive number.")
    return checkpoint

def merge_lora(backbone: nn.Module, deltas: dict[str, torch.Tensor], scale: float) -> None:
    paired = set()
    for key, value in deltas.items():
        if key.endswith(".A"):
            module_name = key[:-2]
            pair_name = f"{module_name}.B"
            if pair_name not in deltas:
                raise ValueError(f"LoRA entry {pair_name!r} is missing.")
            paired.add(module_name)
            module = backbone.get_submodule(module_name)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"LoRA target {module_name!r} is not a Linear layer.")
            a = value
            b = deltas[pair_name]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f"LoRA matrices for {module_name!r} have invalid shapes.")
            if tuple(b.shape[0:1]) != (module.out_features,) or a.shape[1] != module.in_features:
                raise ValueError(
                    f"LoRA matrices for {module_name!r} do not match the backbone layer."
                )
            with torch.no_grad():
                update = (b @ a).to(dtype=module.weight.dtype, device=module.weight.device)
                if not torch.isfinite(update).all().item():
                    raise ValueError(f"LoRA delta for {module_name!r} is not finite.")
                module.weight.add_(update, alpha=scale)

    expected = {key[:-2] for key in deltas if key.endswith((".A", ".B"))}
    if paired != expected or len(deltas) != 2 * len(paired):
        raise ValueError("The checkpoint contains malformed or unsupported LoRA entries.")

def load_model(
    checkpoint_path: Path,
    backbone_dir: Path,
    requested_device: str,
    expected_checkpoint_sha256: str | None = None,
    expected_backbone_sha256: str | None = None,
) -> ModelBundle:
    checkpoint_path = checkpoint_path.resolve()
    backbone_dir = backbone_dir.resolve()
    weights_path = backbone_dir / "model.safetensors"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Backbone weights not found: {weights_path}")

    checkpoint_hash = verify_file_hash(
        checkpoint_path, expected_checkpoint_sha256, "Classifier checkpoint"
    )
    backbone_hash = verify_file_hash(
        weights_path, expected_backbone_sha256, "Backbone weights"
    )
    checkpoint = validate_checkpoint(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )

    backbone = timm.create_model(
        "vit_large_patch16_dinov3.lvd1689m",
        pretrained=False,
        num_classes=0,
    )
    backbone_state = load_file(str(weights_path), device="cpu")
    validate_backbone_state(backbone_state)
    backbone.load_state_dict(backbone_state, strict=True)
    del backbone_state
    merge_lora(backbone, checkpoint["lora"], float(checkpoint["lora_scale"]))

    device = resolve_device(requested_device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    backbone.to(device=device, dtype=dtype)
    backbone.eval()

    head = checkpoint["head"]
    classes = tuple(str(item) for item in checkpoint["classes"])
    head_weight = head["1.weight"].to(device=device, dtype=dtype)
    head_bias = head["1.bias"].to(device=device, dtype=dtype)
    crop = tuple(int(item) for item in checkpoint["crop"])
    if len(crop) != 2 or len(classes) != head_weight.shape[0]:
        raise ValueError("Checkpoint crop or class count is invalid.")

    return ModelBundle(
        backbone=backbone,
        head_weight=head_weight,
        head_bias=head_bias,
        feature_mean=checkpoint["mu"].to(device=device, dtype=dtype),
        feature_std=checkpoint["sd"].to(device=device, dtype=dtype),
        classes=classes,
        crop=(crop[0], crop[1]),
        device=device,
        dtype=dtype,
        checkpoint_sha256=checkpoint_hash,
        backbone_sha256=backbone_hash,
    )

def video_duration(capture: cv2.VideoCapture, video_path: Path) -> float:
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_second = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count > 0 and frames_per_second > 0:
        return frame_count / frames_per_second
    raise RuntimeError(f"Could not determine the duration of {video_path}.")

def crop_stereo_eye(frame: np.ndarray, eye: str) -> np.ndarray:
    if eye == "none":
        return frame
    frame_width = frame.shape[1]
    if frame_width < 2 or frame_width % 2:
        raise ValueError(
            f"Cannot split a {frame_width}-pixel-wide frame into side-by-side eyes."
        )
    eye_width = frame_width // 2
    if eye == "left":
        return frame[:, :eye_width]
    return frame[:, eye_width:]

def sample_video(
    video_path: Path,
    interval: float,
    stereo_eye: str,
    start: float = 0.0,
    end: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        duration = end if end is not None else video_duration(capture, video_path)
        timestamp = start
        while timestamp < duration:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Could not decode frame at {timestamp:.3f}s in {video_path}."
                )
            eye_frame = crop_stereo_eye(frame, stereo_eye)
            yield timestamp, cv2.cvtColor(eye_frame, cv2.COLOR_BGR2RGB)
            timestamp += interval
    finally:
        capture.release()

def center_crop_cover(frame: np.ndarray, crop_height: int, crop_width: int) -> np.ndarray:
    frame_height, frame_width = frame.shape[:2]
    scale = max(crop_height / frame_height, crop_width / frame_width)
    resized_width = max(crop_width, int(round(frame_width * scale)))
    resized_height = max(crop_height, int(round(frame_height * scale)))
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    left = (resized_width - crop_width) // 2
    top = (resized_height - crop_height) // 2
    return np.ascontiguousarray(
        resized[top : top + crop_height, left : left + crop_width]
    )

def preprocess_frame(frame: np.ndarray, crop: tuple[int, int]) -> torch.Tensor:
    cropped = center_crop_cover(frame, crop[0], crop[1])
    image = torch.from_numpy(cropped).permute(2, 0, 1).to(torch.float32).div_(255.0)
    image = image.sub_(IMAGE_MEAN).div_(IMAGE_STD)
    return torch.stack((image, torch.flip(image, dims=(2,))))

def classify_frames(
    frames: Sequence[np.ndarray],
    model: ModelBundle,
    timings: PipelineTimings | None = None,
) -> torch.Tensor:
    preprocess_started = time.perf_counter()
    inputs = torch.stack(
        [preprocess_frame(frame, model.crop) for frame in frames]
    ).flatten(0, 1)
    inputs = inputs.to(device=model.device, dtype=model.dtype)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    preprocess_finished = time.perf_counter()
    with torch.inference_mode():
        tokens = model.backbone.forward_features(inputs)
        prefix_count = model.backbone.num_prefix_tokens
        cls = tokens[:, 0]
        patches = tokens[:, prefix_count:].mean(dim=1)
        features = torch.cat((cls, patches), dim=1)
        features = features.reshape(len(frames), 2, -1).mean(dim=1)
        features = (features - model.feature_mean) / model.feature_std
        logits = F.linear(features, model.head_weight, model.head_bias)
        scores = torch.sigmoid(logits).float().cpu()
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    inference_finished = time.perf_counter()
    if timings is not None:
        timings.preprocessing_seconds += preprocess_finished - preprocess_started
        timings.inference_seconds += inference_finished - preprocess_finished
        timings.samples += len(frames)
    return scores

def batched(
    samples: Iterator[tuple[float, np.ndarray]],
    batch_size: int,
) -> Iterator[list[tuple[float, np.ndarray]]]:
    batch: list[tuple[float, np.ndarray]] = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

def collect_scores(
    video_path: Path,
    model: ModelBundle,
    interval: float,
    batch_size: int,
    stereo_eye: str,
    start: float = 0.0,
    end: float | None = None,
    timings: PipelineTimings | None = None,
) -> ScoreTimeline:
    samples = sample_video(video_path, interval, stereo_eye, start=start, end=end)
    timestamps: list[float] = []
    all_scores: list[np.ndarray] = []
    batches = iter(batched(samples, batch_size))
    while True:
        decode_started = time.perf_counter()
        try:
            batch = next(batches)
        except StopIteration:
            break
        if timings is not None:
            timings.decode_seconds += time.perf_counter() - decode_started
        scores = classify_frames([frame for _, frame in batch], model, timings)
        timestamps.extend(timestamp for timestamp, _ in batch)
        all_scores.extend(score.numpy() for score in scores)
    if not timestamps:
        raise RuntimeError(f"No frames were sampled from {video_path}.")
    timestamp_array = np.asarray(timestamps, dtype=np.float64)
    score_array = np.asarray(all_scores, dtype=np.float32)
    if not np.isfinite(score_array).all():
        raise RuntimeError("The model produced NaN or infinite classification scores.")

    if end is not None:
        duration = end
    else:
        duration_capture = cv2.VideoCapture(str(video_path))
        try:
            duration = video_duration(duration_capture, video_path)
        finally:
            duration_capture.release()
    return ScoreTimeline(timestamp_array, score_array, duration)

def median_smooth(scores: np.ndarray, window_seconds: float, interval: float) -> np.ndarray:
    if window_seconds <= 0 or len(scores) < 3:
        return scores.copy()
    radius = max(1, int(math.ceil(window_seconds / interval / 2)))
    smoothed = np.empty_like(scores)
    for index in range(len(scores)):
        left = max(0, index - radius)
        right = min(len(scores), index + radius + 1)
        smoothed[index] = np.median(scores[left:right], axis=0)
    return smoothed

def ignored_indices(classes: Sequence[str], ignored: set[str]) -> list[int]:
    unknown = ignored.difference(classes)
    if unknown:
        raise ValueError(f"Unknown ignored label(s): {sorted(unknown)}")
    return [index for index, name in enumerate(classes) if name in ignored]

def smooth_primary_observations(
    scores: np.ndarray,
    permitted: list[int],
    entry_threshold: float,
    score_margin: float,
) -> list[int | None]:
    if not permitted:
        raise ValueError("All model classes were excluded from event detection.")
    observations: list[int | None] = []
    for row in scores:
        ranking = sorted(permitted, key=lambda index: float(row[index]), reverse=True)
        best = ranking[0]
        second = float(row[ranking[1]]) if len(ranking) > 1 else 0.0
        if float(row[best]) >= entry_threshold and float(row[best]) - second >= score_margin:
            observations.append(best)
        else:
            observations.append(None)
    return observations

def debounce_states(
    observations: Sequence[int | None],
    scores: np.ndarray,
    exit_threshold: float,
    min_on_samples: int,
    min_off_samples: int,
) -> list[int | None]:
    states: list[int | None] = [None] * len(observations)
    current: int | None = None
    candidate: int | None = None
    candidate_start = 0
    candidate_count = 0
    for index, observed in enumerate(observations):
        proposed = observed
        if current is not None and float(scores[index, current]) >= exit_threshold:
            if proposed is None:
                proposed = current
        if proposed != candidate:
            candidate = proposed
            candidate_start = index
            candidate_count = 1
        else:
            candidate_count += 1
        required = min_off_samples if candidate is None else min_on_samples
        if candidate == current:
            if index >= candidate_start:
                states[index] = current
        elif candidate_count >= required:
            current = candidate
            for backfill in range(candidate_start, index + 1):
                states[backfill] = current
        states[index] = current
    return states

def state_segments(
    states: Sequence[int | None],
    timestamps: np.ndarray,
    duration: float,
) -> list[tuple[int | None, float, float]]:
    if not states:
        return []
    segments: list[tuple[int | None, float, float]] = []
    start_index = 0
    for index in range(1, len(states)):
        if states[index] != states[start_index]:
            segments.append(
                (states[start_index], float(timestamps[start_index]), float(timestamps[index]))
            )
            start_index = index
    segments.append((states[start_index], float(timestamps[start_index]), duration))
    return segments

def emit_primary_events(
    timeline: ScoreTimeline,
    model: ModelBundle,
    smoothed: np.ndarray,
    entry_threshold: float,
    exit_threshold: float,
    score_margin: float,
    min_on: float,
    min_off: float,
    min_segment: float,
    interval: float,
    ignored: set[str],
) -> list[dict[str, float | str]]:
    permitted = [
        index
        for index, name in enumerate(model.classes)
        if name not in ignored
    ]
    observations = smooth_primary_observations(
        smoothed, permitted, entry_threshold, score_margin
    )
    min_on_samples = max(2, int(math.ceil(min_on / interval)))
    min_off_samples = max(2, int(math.ceil(min_off / interval)))
    states = debounce_states(
        observations, smoothed, exit_threshold, min_on_samples, min_off_samples
    )
    segments = state_segments(states, timeline.timestamps, timeline.duration)
    events: list[dict[str, float | str]] = []
    current_output: int | None = None
    for segment_index, (state, start, end) in enumerate(segments):
        length = end - start
        is_only_segment = len(segments) == 1
        is_valid = (
            length >= min_segment
            or is_only_segment
            or (segment_index == len(segments) - 1 and length >= min_on)
        )
        if not is_valid:
            continue
        if state != current_output:
            current_output = state
            if state is not None:
                events.append({"name": model.classes[state], "ts": round(start, 3)})
    return events

def emit_multi_events(
    timeline: ScoreTimeline,
    model: ModelBundle,
    smoothed: np.ndarray,
    entry_threshold: float,
    exit_threshold: float,
    min_on: float,
    min_off: float,
    min_segment: float,
    interval: float,
    ignored: set[str],
) -> list[dict[str, float | str]]:
    events: list[dict[str, float | str]] = []
    min_on_samples = max(2, int(math.ceil(min_on / interval)))
    min_off_samples = max(2, int(math.ceil(min_off / interval)))
    for class_index, class_name in enumerate(model.classes):
        if class_name in ignored:
            continue
        current = False
        candidate: bool | None = None
        candidate_count = 0
        states = [False] * len(smoothed)
        for index, score in enumerate(smoothed[:, class_index]):
            observed = current
            if not current and score >= entry_threshold:
                observed = True
            elif current and score < exit_threshold:
                observed = False
            if observed != candidate:
                candidate = observed
                candidate_count = 1
            else:
                candidate_count += 1
            required = min_on_samples if candidate else min_off_samples
            if candidate_count >= required:
                current = bool(candidate)
            states[index] = current
        segments = state_segments(
            [class_index if state else None for state in states],
            timeline.timestamps,
            timeline.duration,
        )
        for segment_number, (state, start, end) in enumerate(segments):
            if state is None:
                continue
            length = end - start
            if (
                length >= min_segment
                or len(segments) == 1
                or (segment_number == len(segments) - 1 and length >= min_on)
            ):
                events.append({"name": class_name, "ts": round(start, 3)})
    class_order = {name: index for index, name in enumerate(model.classes)}
    return sorted(events, key=lambda event: (float(event["ts"]), class_order[str(event["name"])]))

def refine_event_boundaries(
    events: Sequence[dict[str, float | str]],
    video_path: Path,
    model: ModelBundle,
    args: argparse.Namespace,
    ignored: set[str],
    timings: PipelineTimings | None = None,
) -> list[dict[str, float | str]]:
    if not args.refine_boundaries or not events:
        return list(events)
    video_capture = cv2.VideoCapture(str(video_path))
    duration = video_duration(video_capture, video_path)
    video_capture.release()
    refined: list[dict[str, float | str]] = []
    permitted = [index for index, name in enumerate(model.classes) if name not in ignored]
    for event in events:
        timestamp = float(event["ts"])
        if timestamp <= 0:
            refined.append(dict(event))
            continue
        start = max(0.0, timestamp - args.refine_window)
        end = min(duration, timestamp + args.refine_window)
        local_timeline = collect_scores(
            video_path,
            model,
            args.refine_interval,
            args.batch_size,
            args.stereo_sbs,
            start=start,
            end=end,
            timings=timings,
        )
        local_smooth = median_smooth(
            local_timeline.scores, min(args.smooth_window, 2.0), args.refine_interval
        )
        target_index = model.classes.index(str(event["name"]))
        required = max(1, int(math.ceil(1.0 / args.refine_interval)))
        new_timestamp = timestamp
        run = 0
        run_start = 0
        if args.event_mode == "primary":
            observations: Sequence[int | None | bool] = smooth_primary_observations(
                local_smooth,
                permitted,
                args.entry_threshold,
                args.score_margin,
            )
        else:
            observations = [
                bool(score >= args.entry_threshold)
                for score in local_smooth[:, target_index]
            ]
        for index, observed in enumerate(observations):
            matched = observed == target_index if args.event_mode == "primary" else observed
            if matched:
                if run == 0:
                    run_start = index
                run += 1
                if run >= required:
                    new_timestamp = float(local_timeline.timestamps[run_start])
                    break
            else:
                run = 0
        refined.append({"name": str(event["name"]), "ts": round(new_timestamp, 3)})
    return refined

def score_health_report(
    scores: np.ndarray,
    classes: Sequence[str],
    ignored: set[str],
) -> list[str]:
    warnings: list[str] = []
    if len(scores) < 20:
        return warnings
    ranges = np.ptp(scores, axis=0)
    static_classes = [
        name for name, score_range in zip(classes, ranges) if float(score_range) < 1e-4
    ]
    if static_classes:
        warnings.append(
            "Unchanging model outputs suggest collapsed weights or an input issue: "
            + ", ".join(static_classes)
        )
    if np.mean(scores >= 0.999) > 0.5:
        warnings.append("More than half of all class scores are saturated at 1.0.")
    if np.mean(scores <= 0.001) > 0.5:
        warnings.append("More than half of all class scores are saturated at 0.0.")
    all_winners = np.argmax(scores, axis=1)
    excluded_winners = np.asarray(
        [classes[index] in ignored for index in all_winners], dtype=bool
    )
    if float(excluded_winners.mean()) >= 0.25:
        winner_counts = {
            name: int(np.count_nonzero(all_winners == classes.index(name)))
            for name in ignored
        }
        dominant_excluded = ", ".join(
            f"{name}={count}"
            for name, count in sorted(
                winner_counts.items(), key=lambda item: item[1], reverse=True
            )
            if count
        )
        warnings.append(
            "Excluded labels dominate many raw frames "
            f"({dominant_excluded}); primary events may be underconfident. "
            "Review the score timeline before trusting these timestamps."
        )
    return warnings

def classify_video(
    video_path: Path,
    model: ModelBundle,
    args: argparse.Namespace,
    score_output_path: Path | None = None,
) -> list[dict[str, float | str]]:
    coarse_timings = PipelineTimings()
    timeline = collect_scores(
        video_path,
        model,
        args.sample_interval,
        args.batch_size,
        args.stereo_sbs,
        timings=coarse_timings,
    )
    segmentation_started = time.perf_counter()
    smoothed = median_smooth(
        timeline.scores, args.smooth_window, args.sample_interval
    )
    ignored = set(args.ignore_label or DEFAULT_EXCLUDED_LABELS)
    ignored_indices(model.classes, ignored)
    if args.event_mode == "primary":
        events = emit_primary_events(
            timeline,
            model,
            smoothed,
            args.entry_threshold,
            args.exit_threshold,
            args.score_margin,
            args.min_on,
            args.min_off,
            args.min_segment,
            args.sample_interval,
            ignored,
        )
    else:
        events = emit_multi_events(
            timeline,
            model,
            smoothed,
            args.entry_threshold,
            args.exit_threshold,
            args.min_on,
            args.min_off,
            args.min_segment,
            args.sample_interval,
            ignored,
        )
    segmentation_seconds = time.perf_counter() - segmentation_started
    refinement_timings = PipelineTimings()
    events = refine_event_boundaries(
        events, video_path, model, args, ignored, refinement_timings
    )
    print_timing("Coarse pass", coarse_timings)
    print(
        f"  Segmentation: {segmentation_seconds:.2f}s for "
        f"{len(timeline.timestamps)} coarse samples."
    )
    if refinement_timings.samples:
        print_timing("Boundary refinement", refinement_timings)
    warnings = score_health_report(timeline.scores, model.classes, ignored)
    for warning in warnings:
        print(f"  WARNING: {warning}")
    if score_output_path:
        score_document = {
            "video": os.fspath(video_path),
            "classes": list(model.classes),
            "samples": [
                {
                    "ts": float(timestamp),
                    "raw": [float(value) for value in raw],
                    "smoothed": [float(value) for value in smooth],
                }
                for timestamp, raw, smooth in zip(
                    timeline.timestamps, timeline.scores, smoothed
                )
            ],
        }
        score_output_path.parent.mkdir(parents=True, exist_ok=True)
        with score_output_path.open("w", encoding="utf-8") as stream:
            json.dump(score_document, stream, indent=2)
            stream.write("\n")
    return events

def update_json(
    output_path: Path,
    results: Sequence[tuple[Path, list[dict[str, float | str]]]],
) -> None:
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
        if not isinstance(document, dict) or not isinstance(document.get("videos"), dict):
            raise ValueError(f"{output_path} does not have the expected example.json shape.")
    else:
        document = {"version": 1, "videos": {}}

    for video_path, timestamps in results:
        video_name = video_path.name
        current_entry = document["videos"].get(video_name, {})
        if not isinstance(current_entry, dict):
            raise TypeError(f"Existing video entry for {video_name!r} is not an object.")
        updated_entry = dict(current_entry)
        updated_entry.update(
            {
                "path": video_path.resolve().as_posix(),
                "timeStamps": timestamps,
            }
        )
        document["videos"][video_name] = updated_entry

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary_path, output_path)

def validate_args(args: argparse.Namespace) -> None:
    if args.sample_interval <= 0:
        raise ValueError("--sample-interval must be greater than zero.")
    if args.refine_interval <= 0:
        raise ValueError("--refine-interval must be greater than zero.")
    if not 0.0 <= args.entry_threshold <= 1.0:
        raise ValueError("--entry-threshold must be between 0 and 1.")
    if not 0.0 <= args.exit_threshold <= args.entry_threshold:
        raise ValueError("--exit-threshold must be between 0 and --entry-threshold.")
    if args.smooth_window < 0 or args.min_on < 0 or args.min_off < 0:
        raise ValueError("Smoothing and dwell durations cannot be negative.")
    if args.min_segment < 0 or args.score_margin < 0:
        raise ValueError("Minimum segment and score margin cannot be negative.")
    if args.refine_window < 0:
        raise ValueError("--refine-window cannot be negative.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    seen_names: set[str] = set()
    for video_path in args.videos:
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if video_path.name in seen_names:
            raise ValueError(
                f"Multiple inputs share the file name {video_path.name!r}; "
                "the example.json format cannot represent them separately."
            )
        seen_names.add(video_path.name)

def print_timing(label: str, timings: PipelineTimings) -> None:
    total = timings.total_seconds
    per_sample = total / timings.samples if timings.samples else 0.0
    print(
        f"  {label}: {timings.samples} samples in {total:.2f}s "
        f"({per_sample:.2f}s/sample); decode={timings.decode_seconds:.2f}s, "
        f"preprocess={timings.preprocessing_seconds:.2f}s, "
        f"inference={timings.inference_seconds:.2f}s."
    )

def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        print(f"Loading model on {args.device}...")
        model_load_started = time.perf_counter()
        model = load_model(
            args.checkpoint,
            args.backbone_dir,
            args.device,
            args.expected_checkpoint_sha256,
            args.expected_backbone_sha256,
        )
        print(
            f"Model loaded on {model.device} with {model.dtype} "
            f"in {time.perf_counter() - model_load_started:.2f}s."
        )
        print(f"Checkpoint SHA-256: {model.checkpoint_sha256}")
        print(f"Backbone SHA-256:   {model.backbone_sha256}")

        results = []
        for video_index, video_path in enumerate(args.videos):
            print(f"Classifying {video_path}...")
            score_output = args.score_output
            if score_output and len(args.videos) > 1:
                score_output = score_output.with_name(
                    f"{score_output.stem}.{video_index + 1}{score_output.suffix}"
                )
            timestamps = classify_video(video_path.resolve(), model, args, score_output)
            results.append((video_path, timestamps))
            print(f"  Found {len(timestamps)} act transition(s).")

        update_json(args.output, results)
        print(f"Wrote {args.output}.")
        return 0
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
