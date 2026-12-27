import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from evaluation.eval_dataloader import parse_args


class ChunkArgumentsTest(unittest.TestCase):
    def parse(self, *options):
        argv = ["eval_dataloader", "--dataset", "data", "--model_path", "model", "--pred_path", "out"]
        with patch.object(sys, "argv", argv + list(options)):
            return parse_args()

    def test_defaults_and_last_worker(self):
        args = self.parse()
        self.assertEqual((args.chunk, args.index), (1, 0))
        args = self.parse("--chunk", "4", "--index", "3")
        self.assertEqual((args.chunk, args.index), (4, 3))

    def test_invalid_worker_is_rejected_by_the_parser(self):
        for chunks, index in [(0, 0), (-2, 0), (2, -1), (2, 2), (2, 3)]:
            with self.subTest(chunks=chunks, index=index):
                errors = io.StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                    self.parse("--chunk", str(chunks), "--index", str(index))
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--chunk" if chunks <= 0 else "--index", errors.getvalue())
