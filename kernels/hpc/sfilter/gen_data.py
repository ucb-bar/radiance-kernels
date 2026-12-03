#!/usr/bin/env python3
"""Generate data for the sfilter kernel (Vortex tests/opencl/sfilter, 3x3 spatial filter).

  dst[x + y*size] = sum over dy, dx in -1..1 of src[(x+dx) + (y+dy)*size] * m[dy][dx]

for every interior pixel; the one-pixel border of dst stays zero.  The nine products are summed
left to right in float32 with no FMA contraction, as Vortex writes it, and the expected output is
computed in that order.  Inputs are uniform in [0, 100) from Python's random.Random(0), the mask is
all ones; at --size 48 this is the dataset of kernels/sfilter.

Each cluster owns a contiguous run of whole interior rows (SFILTER_SM_ROW_BOUNDARIES).  size is a
multiple of 16 floats, so every row, and every ownership boundary, starts on a 64-byte line.

Writes data.S (input and expected in .data, the output with its guards in .bss) and
generated/{config.h,input.bin,expected.bin}.  Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
from pathlib import Path
import random
import struct
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)

GENERATED = ROOT / "generated"

DEFAULT_SIZE = 48
SEED = 0
MASK = [1.0] * 9
MAX_ULP = 4
FLOATS_PER_CACHE_LINE = 16

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def digest(words: Iterable[int]) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ word) * FNV_PRIME) & MASK64
    return value


def input_dataset(size: int) -> list[float]:
    rng = random.Random(SEED)
    return [f32(rng.uniform(0.0, 100.0)) for _ in range(size * size)]


def reference_output(source: list[float], size: int) -> list[float]:
    """The Vortex equation in ordered float32 operations."""
    if len(source) != size * size:
        raise ValueError("source length does not match size")
    mask = [f32(value) for value in MASK]
    output = [f32(0.0)] * (size * size)
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            addr = x + y * size
            terms = (
                f32(source[addr - 1 - size] * mask[0]),
                f32(source[addr - size] * mask[1]),
                f32(source[addr + 1 - size] * mask[2]),
                f32(source[addr - 1] * mask[3]),
                f32(source[addr] * mask[4]),
                f32(source[addr + 1] * mask[5]),
                f32(source[addr - 1 + size] * mask[6]),
                f32(source[addr + size] * mask[7]),
                f32(source[addr + 1 + size] * mask[8]),
            )
            total = f32(0.0)
            for term in terms:
                total = f32(total + term)
            output[addr] = total
    return output


def row_boundaries(size: int, sms: int) -> list[int]:
    """Balance complete interior rows over the clusters."""
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    rows = size - 2
    base, extra = divmod(rows, sms)
    boundaries = [1]
    for sm in range(sms):
        boundaries.append(boundaries[-1] + base + (sm < extra))
    assert boundaries[-1] == size - 1
    return boundaries


def validate_ownership(size: int, sms: int) -> list[int]:
    """Every interior pixel owned exactly once, every boundary on a 64-byte line."""
    boundaries = row_boundaries(size, sms)
    pixels = []
    for begin, end in zip(boundaries, boundaries[1:]):
        if (begin * size * 4) % 64 or (end * size * 4) % 64:
            raise ValueError("cluster ownership boundary is not cache-line aligned")
        for y in range(begin, end):
            pixels.extend(x + y * size for x in range(1, size - 1))
    expected = [x + y * size for y in range(1, size - 1)
                for x in range(1, size - 1)]
    if pixels != expected or len(pixels) != len(set(pixels)):
        raise ValueError("cluster ownership skips or duplicates interior pixels")
    return boundaries


def write_u32(path: Path, words: Iterable[int]) -> None:
    data = array("I", words)
    if data.itemsize != 4:
        raise RuntimeError("native unsigned int is not 32 bits")
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


def generate(size: int = DEFAULT_SIZE, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if size < 16 or size % FLOATS_PER_CACHE_LINE != 0:
        raise ValueError("size must be at least 16 and a multiple of 16 floats")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")

    source = input_dataset(size)
    expected = reference_output(source, size)
    source_words = [float_word(value) for value in source]
    expected_words = [float_word(value) for value in expected]
    boundaries = validate_ownership(size, sms)

    GENERATED.mkdir(exist_ok=True)
    write_u32(GENERATED / "input.bin", source_words)
    write_u32(GENERATED / "expected.bin", expected_words)
    expected_digest = digest(expected_words)
    boundary_initializer = "{" + ",".join(f"{value}u" for value in boundaries) + "}"
    mask_words = [float_word(value) for value in MASK]
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define SFILTER_SIZE {size}u",
        f"#define SFILTER_ELEMENTS {size * size}u",
        f"#define SFILTER_MAX_ULP {MAX_ULP}u",
        f"#define SFILTER_FLOATS_PER_CACHE_LINE {FLOATS_PER_CACHE_LINE}u",
        f"#define SFILTER_SM_ROW_BOUNDARIES {boundary_initializer}",
        f"#define SFILTER_EXPECTED_DIGEST 0x{expected_digest:016x}ULL",
    ]
    config.extend(
        f"#define SFILTER_M{index}_BITS 0x{word:08x}u"
        for index, word in enumerate(mask_words)
    )
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")

    assembly = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl sfilter_input', 'sfilter_input:',
        '.incbin "generated/input.bin"',
        '.balign 64', '.globl sfilter_expected', 'sfilter_expected:',
        '.incbin "generated/expected.bin"',
        '.section .bss,"aw",@nobits', '.balign 64',
        '.globl sfilter_guard_before', 'sfilter_guard_before:', '.zero 64',
        '.globl sfilter_output', 'sfilter_output:', f'.zero {size * size * 4}',
        '.balign 64',
        '.globl sfilter_guard_after', 'sfilter_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(assembly) + "\n")
    return {"size": size, "sms": sms, "boundaries": boundaries,
            "expected_digest": expected_digest,
            "input_words": source_words, "expected_words": expected_words}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE,
                        help="image edge in pixels (a multiple of 16, at least 16)")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8)
    args = parser.parse_args()
    case = generate(args.size, args.preset, args.warps_per_core)
    print(f"sfilter: {case['size']}x{case['size']}, {case['sms']} cluster(s), "
          f"rows {case['boundaries']}")


if __name__ == "__main__":
    main()
