import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.compute_metrics import extra_metrics


class ExtraMetricsTest(unittest.TestCase):
    def test_nonfinite_spans_do_not_score_or_skew_lengths(self):
        for value in (math.nan, math.inf, -math.inf):
            for span in ((value, 5), (0, value), (value, value)):
                with self.subTest(span=span):
                    scores = extra_metrics([((0, 5), span, 10), ((0, 5), (0, 5), 10)], 50.0)
                    self.assertEqual(scores["Parse failure (%)"], 50.0)
                    self.assertEqual(scores["cIOU"], 50.0)
                    self.assertEqual(scores["Pred share of video (%)"], 50.0)

    def test_nan_start_does_not_receive_full_iou(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({"video>>>query>>>[0,5]": {"timestamps": [[math.nan, 5]]}}))
            subprocess.run([sys.executable, "-m", "evaluation.compute_metrics", "-f", str(path)], check=True)
            report = path.with_suffix(".log").read_text()
            self.assertIn("mIOU: 0.0", report)
            self.assertIn("IOU 0.7: 0.0", report)

    def test_full_video_references_leave_only_normalised_score_undefined(self):
        for prediction, miou in [((0, 10), 100.0), ((0, 5), 50.0)]:
            with self.subTest(prediction=prediction):
                scores = extra_metrics([((0, 10), prediction, 10)], miou)
                self.assertEqual(scores["Whole-video floor mIOU"], 100.0)
                self.assertTrue(math.isnan(scores["Floor-normalised mIOU"]))
                self.assertEqual(scores["Pred share of video (%)"], miou)
                self.assertEqual(scores["Parse failure (%)"], 0.0)

    def test_mixed_references_still_use_the_overall_floor(self):
        rows = [((0, 10), (0, 10), 10), ((0, 5), (0, 5), 10)]
        scores = extra_metrics(rows, 100.0)
        self.assertEqual(scores["Whole-video floor mIOU"], 75.0)
        self.assertEqual(scores["Floor-normalised mIOU"], 1.0)
