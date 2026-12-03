"""Tests of the Pathfinder generator (python3 only).  Run: python3 -m unittest -v test_gen_data"""

import importlib.util
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SPEC = importlib.util.spec_from_file_location("pathfinder_gen_data", HERE / "gen_data.py")
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class PathfinderGenDataTest(unittest.TestCase):
    def test_wall_is_the_glibc_rand_stream(self):
        # srand(9); rand() % 10 on glibc
        self.assertEqual(gen.fixture_wall(2, 16), [
            5, 4, 5, 7, 0, 3, 0, 8, 2, 2, 6, 3, 8, 9, 7, 5,
            9, 0, 6, 9, 5, 0, 1, 5, 9, 4, 4, 3, 9, 9, 0, 4,
        ])

    def test_cpu_oracle_three_neighbor_and_edge_semantics(self):
        wall = [5, 1, 9, 3, 4, 8, 2, 7, 6, 0, 5, 1]
        # row 1: [5, 9, 3, 10]; row 2: [11, 3, 8, 4]
        self.assertEqual(gen.cpu_oracle(wall, 3, 4), [11, 3, 8, 4])

    def test_partitioned_model_matches_independent_oracle(self):
        for rows, cols in ((2, 64), (7, 64), (16, 64), (17, 128)):
            wall = gen.fixture_wall(rows, cols)
            expected = gen.cpu_oracle(wall, rows, cols)
            for sms in (1, 2, 4):
                actual, owners = gen.partitioned_model(wall, rows, cols, sms)
                self.assertEqual(actual, expected)
                self.assertEqual(len(owners), cols)

    def test_partitions_are_exact_and_line_exclusive(self):
        for cols in (64, 128, 4096):
            for sms in (1, 2, 4):
                owners, boundaries = gen.ownership(cols, sms)
                self.assertEqual(boundaries[0], 0)
                self.assertEqual(boundaries[-1], cols)
                self.assertEqual(set(owners), set(range(sms)))
                for boundary in boundaries:
                    self.assertEqual(boundary % 16, 0)
                for begin in range(0, cols, 16):
                    self.assertEqual(len(set(owners[begin:begin + 16])), 1)

    def test_parameter_validation(self):
        with self.assertRaisesRegex(ValueError, "one cache line per cluster"):
            gen.validate_parameters(16, 32, 4, 8)
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            gen.validate_parameters(16, 70, 2, 8)


if __name__ == "__main__":
    unittest.main()
