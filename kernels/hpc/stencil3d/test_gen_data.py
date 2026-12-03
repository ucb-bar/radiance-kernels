"""Tests of the stencil3d generator (python3 only).  Run: python3 -m unittest -v test_gen_data"""

import importlib.util
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SPEC = importlib.util.spec_from_file_location("stencil3d_gen_data", HERE / "gen_data.py")
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class Stencil3dGenDataTest(unittest.TestCase):
    def test_input_is_reproducible(self):
        self.assertEqual(gen.reference_input(64), gen.reference_input(64))

    def test_boundary_replication_matches_constant_volume(self):
        output = gen.reference_output([gen.f32(0.25)] * 8, 2)
        self.assertEqual([gen.float_word(value) for value in output],
                         [gen.float_word(gen.f32(0.25))] * 8)

    def test_host_poison_and_reference_digest_gates_are_present(self):
        host = (HERE / "host.cpp").read_text()
        self.assertIn("got[i] = 0x7fc00000u", host)
        self.assertIn("reference_digest == STENCIL3D_EXPECTED_DIGEST", host)
        self.assertIn("poison == 0", host)


if __name__ == "__main__":
    unittest.main()
