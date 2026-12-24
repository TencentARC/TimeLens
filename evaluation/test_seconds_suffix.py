import unittest

from timelens.utils import extract_time
from training.train.reward_funcs import tiou_reward
from training.utils.parser import extract_time as training_extract_time


class SecondsSuffixTest(unittest.TestCase):
    def test_keep_the_fraction_before_seconds_units(self):
        for parser in (extract_time, training_extract_time):
            for text in ("1.25s - 3.75s", "clip 4: 1.25s to 3.75s", "start: 1.25sec, end: 3.75sec"):
                with self.subTest(parser=parser.__module__, text=text):
                    self.assertEqual(parser(text), [(1.25, 3.75)])
            self.assertEqual(parser("1s - 3s"), [(1.0, 3.0)])
            self.assertEqual(parser("00:01.25 - 00:03.75"), [(1.25, 3.75)])
            self.assertEqual(parser("1.25 - 3.75 seconds"), [(1.25, 3.75)])

    def test_matching_interval_gets_full_training_reward(self):
        result = tiou_reward(
            prompts=[], completions=[[{"content": "1.25s to 3.75s"}]],
            completion_ids=[], anno=[{"span": [1.25, 3.75]}], prompt_text=["when?"],
        )
        self.assertEqual(result, [1.0])
