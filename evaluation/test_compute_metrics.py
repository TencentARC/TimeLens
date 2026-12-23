import math
import unittest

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

    def test_mixed_references_still_use_the_overall_floor(self):
        rows = [((0, 10), (0, 10), 10), ((0, 5), (0, 5), 10)]
        scores = extra_metrics(rows, 100.0)
        self.assertEqual(scores["Whole-video floor mIOU"], 75.0)
        self.assertEqual(scores["Floor-normalised mIOU"], 1.0)
