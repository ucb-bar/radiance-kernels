"""Tests of the spmv_jds generator (python3 only; run with `make test`).

The 1138_bus test reads Parboil's matrix from Vortex and runs only when VORTEX_ROOT is set
(see ../vortex_root.py).
"""

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import gen_data as gen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import vortex_root  # noqa: E402


class SpmvJdsGenTest(unittest.TestCase):
    def test_jds_equation_keeps_per_row_order(self):
        rows = [
            [(0, gen.f32(1.0e20)), (1, gen.f32(1.0)), (2, gen.f32(-1.0e20))],
            [(1, gen.f32(2.0))],
            [(2, gen.f32(3.0))],
        ] + [[(row, gen.f32(1.0))] for row in range(3, 64)]
        jds = gen.build_jds(rows)
        output = gen.reference_output(jds, [gen.f32(1.0)] * 64)
        self.assertEqual(gen.float_word(output[0]), gen.float_word(0.0))
        self.assertEqual(gen.float_word(output[1]), gen.float_word(2.0))
        self.assertEqual(jds.group_bounds[jds.row_to_jds[0] // gen.JDS_WARP_SIZE], 3)

    def test_nonzero_balanced_boundaries_are_line_safe_and_complete(self):
        costs = [1] * 128
        costs[:32] = [20] * 32
        boundaries = gen.balanced_boundaries(costs, 4)
        gen.validate_boundaries(boundaries, len(costs), 4)
        self.assertTrue(all(value % 16 == 0 for value in boundaries[1:-1]))
        work = gen.partition_work(costs, boundaries)
        self.assertEqual(sum(work), sum(costs))
        self.assertLess(max(work), sum(costs[:32]))

    def test_block_cyclic_ranges_are_line_safe_disjoint_and_complete(self):
        dimension = 146689
        ownership = gen.block_cyclic_ranges(dimension, 4, 4080)
        visits = [0] * dimension
        for ranges in ownership:
            for begin, end in ranges:
                self.assertEqual(begin % gen.OUTPUT_LINE_FLOATS, 0)
                if end != dimension:
                    self.assertEqual(end % gen.OUTPUT_LINE_FLOATS, 0)
                for row in range(begin, end):
                    visits[row] += 1
        self.assertEqual(visits, [1] * dimension)

    def test_block_cyclic_schedule_computes_the_same_output(self):
        dataset = gen.fixture_dataset(4096, 7)
        jds = gen.build_jds(dataset.rows)
        expected = gen.reference_output(jds, dataset.vector)
        ranged, visits = gen.ranged_reference_output(
            jds, dataset.vector, gen.block_cyclic_ranges(jds.dimension, 4, 512))
        self.assertEqual(visits, [1] * jds.dimension)
        self.assertEqual(list(map(gen.float_word, ranged)), list(map(gen.float_word, expected)))

    def test_block_cyclic_rows_must_cover_the_threadblock(self):
        with self.assertRaisesRegex(ValueError, "thread block"):
            gen.generate(gen.fixture_dataset(1024, 7), preset="4sm_pipe",
                         block_cyclic_rows=128)

    def test_matrix_market_import_mirrors_and_validates_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix, vector, gold = root / "tiny.mtx", root / "tiny.vec", root / "tiny.gold"
            matrix.write_text(
                "%%MatrixMarket matrix coordinate real symmetric\n% tiny\n64 64 66\n" +
                "".join(f"{i} {i} 2.0\n" for i in range(1, 65)) + "1 2 0.5\n2 3 -0.25\n")
            vector.write_bytes(struct.pack("<64f", *([1.0] * 64)))
            rows, stored = gen.read_matrix_market(matrix)
            expected = gen.reference_output(gen.build_jds(rows), [1.0] * 64)
            gold.write_bytes(struct.pack("<I64f", 64, *expected))
            dataset = gen.imported_dataset(matrix, vector, gold, "tiny")
            self.assertEqual(stored, 66)
            self.assertEqual(sum(len(row) for row in dataset.rows), 68)
            self.assertEqual(gen.compare_upstream(expected, dataset.upstream_gold)["bad"], 0)

    @unittest.skipUnless(os.environ.get(vortex_root.ENV_VAR), "VORTEX_ROOT is not set")
    def test_parboil_1138_bus_matches_its_gold_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for kind in ("mtx", "vec", "gold"):
                paths[kind] = Path(directory) / f"1138_bus.{kind}"
                paths[kind].write_bytes(vortex_root.read(f"tests/opencl/spmv/1138_bus.{kind}"))
            dataset = gen.imported_dataset(paths["mtx"], paths["vec"], paths["gold"], "1138_bus")
        jds = gen.build_jds(dataset.rows)
        expected = gen.reference_output(jds, dataset.vector)
        validation = gen.compare_upstream(expected, dataset.upstream_gold)
        self.assertEqual((validation["bad"], validation["max_abs_diff"]), (0, 0.0))
        self.assertEqual((sum(jds.row_nnz), len(jds.data)), (4054, 4448))
        self.assertEqual(gen.digest(map(gen.float_word, expected)), 0xE532B7DE1538E91C)


if __name__ == "__main__":
    unittest.main()
