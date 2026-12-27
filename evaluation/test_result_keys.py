import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ResultKeyTest(unittest.TestCase):
    def test_query_can_contain_the_result_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            for suffix, span in (("json", "[1, 3]"), ("jsonl", "(1, 3)")):
                with self.subTest(suffix=suffix):
                    path = Path(tmp) / f"predictions.{suffix}"
                    data = {
                        f"video.mp4>>>When does >>> appear?>>>{span}": {"timestamps": [[1, 3]]},
                        "other.mp4>>>another query>>>[0, 1]": {"timestamps": [[2, 3]]},
                    }
                    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, "-m", "evaluation.compute_metrics", "-f", str(path)],
                        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("mIOU: 50.0", result.stdout)
                    self.assertIn("IOU 0.7: 50.0", path.with_suffix(".log").read_text())
