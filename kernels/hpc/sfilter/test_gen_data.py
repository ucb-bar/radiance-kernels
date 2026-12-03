"""Tests of the sfilter generator (python3 only; run with `make test`)."""

from pathlib import Path
import re
import unittest

import gen_data

UPSTREAM = Path(__file__).resolve().parents[2] / "sfilter"


def array_words(path: Path, symbol: str) -> list[int]:
    match = re.search(rf"{re.escape(symbol)}\[\]\s*=\s*\{{([^}}]*)\}};", path.read_text(), re.S)
    assert match is not None, f"{symbol} not found in {path}"
    return [int(token, 0) for token in match.group(1).replace("\n", " ").split(",")
            if token.strip()]


class SFilterGenTest(unittest.TestCase):
    def test_reference_keeps_zero_border_and_sums_nine_terms(self):
        output = gen_data.reference_output([gen_data.f32(1.0)] * (16 * 16), 16)
        for y in range(16):
            for x in range(16):
                interior = 0 < x < 15 and 0 < y < 15
                self.assertEqual(output[x + y * 16], 9.0 if interior else 0.0)

    def test_ownership_is_complete_disjoint_and_line_aligned(self):
        self.assertEqual(gen_data.validate_ownership(48, 4), [1, 13, 25, 36, 47])
        for sms in (1, 2, 4):
            boundaries = gen_data.validate_ownership(64, sms)
            self.assertEqual((boundaries[0], boundaries[-1]), (1, 63))

    def test_rejects_a_size_that_is_not_whole_lines(self):
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            gen_data.generate(49)

    @unittest.skipUnless((UPSTREAM / "data").is_file(), "kernels/sfilter not present")
    def test_48x48_matches_the_dataset_of_kernels_sfilter(self):
        source = gen_data.input_dataset(48)
        expected = gen_data.reference_output(source, 48)
        self.assertEqual([gen_data.float_word(v) for v in source],
                         array_words(UPSTREAM / "data", "src_raw"))
        self.assertEqual([gen_data.float_word(v) for v in expected],
                         array_words(UPSTREAM / "expected", "expected_sfilter_raw"))


if __name__ == "__main__":
    unittest.main()
