import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.compute_metrics import extra_metrics


class ExtraMetricsTest(unittest.TestCase):
    def test_full_video_references_leave_only_normalised_score_undefined(self):
        for prediction, miou in [((0, 10), 100.0), ((0, 5), 50.0)]:
            with self.subTest(prediction=prediction):
                scores = extra_metrics([((0, 10), prediction, 10)], miou)
                self.assertEqual(scores["Whole-video floor mIOU"], 100.0)
                self.assertTrue(math.isnan(scores["Floor-normalised mIOU"]))
                self.assertEqual(scores["Pred share of video (%)"], miou)
                self.assertEqual(scores["Parse failure (%)"], 0.0)

    def test_invalid_duration_only_skips_optional_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.json"
            for duration in (0, -1, "bad", False, float("inf"), float("nan"), 5):
                with self.subTest(duration=duration):
                    prediction = {"timestamps": [[0, 5]], "duration": duration}
                    path.write_text(json.dumps({"video>>>query>>>[0, 5]": prediction}))
                    result = subprocess.run(
                        [sys.executable, "-m", "evaluation.compute_metrics", "-f", str(path), "--extra_metrics"],
                        cwd=Path(__file__).resolve().parents[1],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("mIOU: 100.0", result.stdout)
                    if duration == 5:
                        self.assertIn("Pred share of video (%): 100.0", result.stdout)
                    else:
                        self.assertIn("Extra metrics skipped", result.stdout)
                        self.assertNotIn("Parse failure (%)", result.stdout)

    def test_mixed_references_still_use_the_overall_floor(self):
        rows = [((0, 10), (0, 10), 10), ((0, 5), (0, 5), 10)]
        scores = extra_metrics(rows, 100.0)
        self.assertEqual(scores["Whole-video floor mIOU"], 75.0)
        self.assertEqual(scores["Floor-normalised mIOU"], 1.0)
