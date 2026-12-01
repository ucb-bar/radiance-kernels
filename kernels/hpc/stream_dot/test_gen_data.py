"""Tests of the Dot generator's float32 oracle (python3 only; the adder test also uses a
native C++ compiler if one is installed).  Run: python3 -m unittest -v test_gen_data
"""

import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hpc_presets  # noqa: E402

SPEC = importlib.util.spec_from_file_location("stream_dot_gen_data", HERE / "gen_data.py")
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class StreamDotGenDataTest(unittest.TestCase):
    def test_partition_covers_each_element_once(self):
        for preset in hpc_presets.SM_SCALING_PRESETS:
            sms = hpc_presets.resolve(preset).clusters
            ranges = [gen.partition(1048592, sms, sm) for sm in range(sms)]
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], 1048592)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))
            self.assertTrue(all(begin % 16 == 0 for begin, _ in ranges))

    def test_host_final_reduction_is_integer_only(self):
        source = (HERE / "host.cpp").read_text()
        self.assertIn("add_positive_finite_f32_rne", source)
        self.assertNotRegex(source, re.compile(r"\bfloat\b"))
        self.assertNotIn("FloatWord", source)

    def test_integer_binary32_adder_matches_native_rne(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.skipTest("no native C++ compiler")
        program = r'''
#include <stdint.h>
#include <stdio.h>
#include "softfloat_positive_f32.h"

union WordFloat { uint32_t word; float value; };

static uint32_t native_add(uint32_t a, uint32_t b) {
  WordFloat left = {.word = a};
  WordFloat right = {.word = b};
  volatile float sum = left.value + right.value;
  WordFloat result = {.value = sum};
  return result.word;
}

int main() {
  uint32_t state = 0x6d2b79f5u;
  for (uint32_t i = 0; i < 200000u; ++i) {
    state = state * 1664525u + 1013904223u;
    const uint32_t a = (((state >> 24u) % 250u) + 1u) << 23u |
        (state & 0x007fffffu);
    state = state * 1664525u + 1013904223u;
    const uint32_t b = (((state >> 24u) % 250u) + 1u) << 23u |
        (state & 0x007fffffu);
    bool valid = true;
    const uint32_t actual =
        stream_dot_add_positive_finite_f32_rne(a, b, &valid);
    const uint32_t expected = native_add(a, b);
    if (!valid || actual != expected) {
      fprintf(stderr, "%08x + %08x: actual=%08x expected=%08x valid=%d\n",
              a, b, actual, expected, valid);
      return 1;
    }
  }
  return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "test.cpp"
            binary = root / "test"
            source.write_text(program)
            subprocess.run(
                [compiler, "-std=c++20", "-O2", "-fno-fast-math",
                 "-I", str(HERE), str(source), "-o", str(binary)],
                check=True,
            )
            subprocess.run([str(binary)], check=True)

    def test_sm_count_changes_only_reduction_partition(self):
        one = gen.expected_partials(1024, 1, 8)
        two = gen.expected_partials(1024, 2, 8)
        four = gen.expected_partials(1024, 4, 8)
        self.assertEqual((len(one), len(two), len(four)), (1, 2, 4))
        self.assertEqual(two[0], two[1])
        self.assertTrue(all(value == four[0] for value in four))

    def test_block_cyclic_chunks_cover_each_element_once(self):
        elements = 1048592
        for preset in hpc_presets.SM_SCALING_PRESETS:
            sms = hpc_presets.resolve(preset).clusters
            owners = [0] * elements
            chunk_elements = 2048
            chunks = (elements + chunk_elements - 1) // chunk_elements
            for sm in range(sms):
                for chunk in range(sm, chunks, sms):
                    begin = chunk * chunk_elements
                    end = min(elements, begin + chunk_elements)
                    for index in range(begin, end):
                        owners[index] += 1
            self.assertTrue(all(owner == 1 for owner in owners))

    def test_partials_get_one_cache_line_each(self):
        """The device store index, the data.S reservation and the host read index share a stride."""
        self.assertEqual(gen.PARTIAL_STRIDE_FLOATS * 4, gen.LINE_BYTES)
        kernel = (HERE / "kernel.cpp").read_text()
        self.assertIn(
            "stream_dot_partial[block_id * STREAM_DOT_PARTIAL_STRIDE_FLOATS]", kernel)
        host = (HERE / "host.cpp").read_text()
        self.assertIn("partial[sm * STREAM_DOT_PARTIAL_STRIDE_FLOATS]", host)
        self.assertNotIn("partial[sm]", host)

    def test_oracle_words_are_pinned(self):
        """Pin the oracle's words for 1 Mi elements, 8 warps, 2048-element chunks."""
        pinned = {
            1: (0x46A3D627, "0f359ab682d35266", 0x46A3D627),
            2: (0x4623D7CE, "c8eb6d25dcfd422d", 0x46A3D7CE),
            4: (0x45A3D79C, "025818571ba57725", 0x46A3D79C),
        }
        for sms, (word, expected_digest, final) in pinned.items():
            partials = gen.expected_partials(1 << 20, sms, 8, 2048)
            words = [gen.float_word(value) for value in partials]
            self.assertEqual(words, [word] * sms)
            self.assertEqual(f"{gen.digest(words):016x}", expected_digest)
            self.assertEqual(
                gen.float_word(gen.expected_final_sum(partials)), final)


if __name__ == "__main__":
    unittest.main()
