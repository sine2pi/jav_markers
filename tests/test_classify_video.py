import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import classify_video
import classify_ui


class ClassificationTests(unittest.TestCase):
    def test_checkpoint_discovery_and_ui_command(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            checkpoint = folder / "experiment.pt"
            video = folder / "video.mp4"
            output = folder / "library.json"
            checkpoint.write_bytes(b"")
            video.write_bytes(b"")
            (folder / "ignored.txt").write_text("not a model", encoding="utf-8")

            self.assertEqual(classify_ui.discover_checkpoints(folder), [checkpoint])
            command = classify_ui.build_classifier_command(
                [video],
                checkpoint,
                {
                    "output": str(output),
                    "score_output": "",
                    "sample_interval": "5",
                    "smooth_window": "10",
                    "min_on": "4",
                    "min_off": "4",
                    "min_segment": "15",
                    "entry_threshold": "0.6",
                    "exit_threshold": "0.4",
                    "score_margin": "0.05",
                    "batch_size": "2",
                    "stereo_sbs": "left",
                    "event_mode": "primary",
                    "device": "auto",
                    "refine_boundaries": False,
                    "refine_interval": "0.5",
                    "refine_window": "8",
                },
            )
            self.assertIn(str(checkpoint), command)
            self.assertIn("--stereo-sbs", command)
            self.assertNotIn("--refine-boundaries", command)

    def test_stereo_crop_selects_only_requested_eye(self):
        frame = np.zeros((4, 8, 3), dtype=np.uint8)
        frame[:, 4:, 0] = 200

        left = classify_video.crop_stereo_eye(frame, "left")
        right = classify_video.crop_stereo_eye(frame, "right")

        self.assertEqual(left.shape, (4, 4, 3))
        self.assertEqual(int(left[0, 0, 0]), 0)
        self.assertEqual(int(right[0, 0, 0]), 200)

    def test_primary_segmenter_rejects_single_sample_flicker(self):
        timestamps = np.arange(0.0, 20.0, 1.0)
        scores = np.zeros((len(timestamps), 3), dtype=np.float32)
        scores[:, 0] = 0.8
        scores[10, 0] = 0.1
        scores[10, 1] = 0.9
        timeline = classify_video.ScoreTimeline(timestamps, scores, 20.0)
        model = SimpleNamespace(classes=("act_a", "act_b", "not_sex"))

        events = classify_video.emit_primary_events(
            timeline,
            model,
            scores,
            entry_threshold=0.6,
            exit_threshold=0.4,
            score_margin=0.05,
            min_on=2.0,
            min_off=2.0,
            min_segment=3.0,
            interval=1.0,
            ignored={"not_sex"},
        )

        self.assertEqual(events, [{"name": "act_a", "ts": 0.0}])

    def test_primary_segmenter_emits_sustained_transition(self):
        timestamps = np.arange(0.0, 20.0, 1.0)
        scores = np.zeros((len(timestamps), 3), dtype=np.float32)
        scores[:10, 0] = 0.8
        scores[10:, 1] = 0.82
        timeline = classify_video.ScoreTimeline(timestamps, scores, 20.0)
        model = SimpleNamespace(classes=("act_a", "act_b", "not_sex"))

        events = classify_video.emit_primary_events(
            timeline,
            model,
            scores,
            entry_threshold=0.6,
            exit_threshold=0.4,
            score_margin=0.05,
            min_on=2.0,
            min_off=2.0,
            min_segment=3.0,
            interval=1.0,
            ignored={"not_sex"},
        )

        self.assertEqual(
            events,
            [{"name": "act_a", "ts": 0.0}, {"name": "act_b", "ts": 10.0}],
        )

    def test_master_json_update_preserves_video_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "vr_player_videos.json"
            output.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "videos": {
                            "video.mp4": {
                                "corrections": {"zoom": 0.7, "y": -8.1},
                                "path": "old",
                                "timeStamps": [{"name": "old", "ts": 0.0}],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            video = Path(directory) / "video.mp4"
            video.write_bytes(b"")

            classify_video.update_json(
                output, [(video, [{"name": "bj", "ts": 12.0}])]
            )

            result = json.loads(output.read_text(encoding="utf-8"))
            entry = result["videos"]["video.mp4"]
            self.assertEqual(entry["corrections"], {"zoom": 0.7, "y": -8.1})
            self.assertEqual(entry["timeStamps"], [{"name": "bj", "ts": 12.0}])
            self.assertEqual(entry["path"], video.resolve().as_posix())


if __name__ == "__main__":
    unittest.main()
