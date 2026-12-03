"""Unit tests of the Spatter generator (python3 only; writes nothing).

Run from this directory:  python3 -m unittest -v test_gen_data
"""

import json
import unittest
from pathlib import Path

import gen_data
from plan import execute_reference

HERE = Path(__file__).resolve().parent


class PatternTest(unittest.TestCase):
    def test_uniform_non_repeating_delta(self):
        pattern, delta = gen_data.parse_pattern("UNIFORM:8:2:NR", 0)
        self.assertEqual(list(pattern), [0, 2, 4, 6, 8, 10, 12, 14])
        self.assertEqual(delta, 16)

    def test_ms1_gaps(self):
        pattern, _ = gen_data.parse_pattern("MS1:8:4:32", 8)
        self.assertEqual(list(pattern), [0, 1, 2, 3, 35, 36, 37, 38])

    def test_laplacian_is_centred(self):
        pattern, delta = gen_data.parse_pattern("LAPLACIAN:2:1:100", 8)
        self.assertEqual(list(pattern), [0, 99, 100, 101, 200])
        self.assertEqual(delta, 1)

    def test_rejects_unknown_generator(self):
        with self.assertRaises(ValueError):
            gen_data.parse_pattern("RANDOM:8", 8)


class ReferenceTest(unittest.TestCase):
    def test_digest_matches_serial_execution(self):
        """The expected digest equals FNV-1a of a plain serial run of the address plan."""
        suite = json.loads((HERE / "smoke.json").read_text())
        for index, raw in enumerate(suite):
            with self.subTest(case=index):
                case = gen_data.normalize(dict(raw), HERE)
                case["source_index_base"] = 0
                expected, overlap = gen_data.reference(case)
                if overlap:
                    self.assertIsNone(expected)   # parallel collisions: no single answer
                    continue
                source = [gen_data.payload(case["payload_tag"], i)
                          for i in range(case["src_length"])]
                output = execute_reference(case, source)
                if case["kind"] in ("gather", "multigather"):
                    # Gather output slots keep the last iteration that wraps onto them.
                    self.assertEqual(len(output), case["dst_length"])
                self.assertEqual(expected, gen_data.fnv(output))

    def test_ordered_collisions_are_deterministic(self):
        raw = {"kernel": "Scatter", "pattern": [0, 0, 1, 1], "count": 1,
               "collision-policy": "ordered"}
        case = gen_data.normalize(raw, HERE)
        expected, overlap = gen_data.reference(case)
        self.assertTrue(overlap)
        self.assertIsNotNone(expected)


if __name__ == "__main__":
    unittest.main()
