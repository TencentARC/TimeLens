import unittest

from timelens.utils import extract_time


class ExtractTimeTest(unittest.TestCase):
    def test_one_clock_is_not_a_span_in_seconds(self):
        for clock in ("01:23", "01:23.500", "00:01:23", "00:01:23.500"):
            with self.subTest(clock=clock):
                self.assertEqual(extract_time(f"The event starts at {clock}."), [])

    def test_unpaired_clock_does_not_supply_an_endpoint(self):
        self.assertEqual(extract_time("Start: 01:23, no end given in clip 4."), [])
        self.assertEqual(
            extract_time("Video length 01:23. Starts at 2.5 seconds, ends at 10 seconds."),
            [(2.5, 10.0)],
        )

    def test_complete_pairs_keep_their_priority(self):
        self.assertEqual(
            extract_time("1 - 2 seconds; corrected to 01:23.5 - 00:01:30."),
            [(83.5, 90.0)],
        )
        self.assertEqual(extract_time("01:23 clip, event from 2.5 to 10"), [(2.5, 10.0)])
