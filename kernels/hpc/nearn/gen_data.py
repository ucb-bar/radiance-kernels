#!/usr/bin/env python3
"""Generate data for the Rodinia/Vortex nearest-neighbour distance kernel.

  dist[i] = sqrtf(fmaf(dx, dx, dy * dy))     dx = qlat - lat[i], dy = qlng - lng[i]

The records and the query point are float32 values drawn uniformly from [0, 100) by Python's
random.Random(0).  The expected distances follow the same float32 operation order as the device
(one fused multiply-add, one correctly rounded square root), computed here in exact rational
arithmetic and rounded to float32, so they do not depend on the host's libm.

Writes data.S (the records and the expected distances in .data, the output with guards in .bss)
and generated/{config.h,input.bin,expected.bin}.  Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
from fractions import Fraction
import math
from pathlib import Path
import random
import struct
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)

GENERATED = ROOT / "generated"
SEED = 0
TOP_K = 5


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def word_float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


def round_f32(exact: Fraction) -> float:
    """`exact` rounded to the nearest float32, ties to even (finite, nonzero results)."""
    first = f32(float(exact))
    if Fraction(first) == exact or math.isinf(first):
        return first
    # float(exact) is within half a double ulp of exact, so the correctly rounded float32 is
    # either its float32 rounding or that value's neighbour on the side of exact.
    word = float_word(first)
    toward_larger_magnitude = (exact > Fraction(first)) == (first > 0.0 or
                                                           (first == 0.0 and exact > 0))
    other = word_float(word + 1 if toward_larger_magnitude else word - 1)
    d_first, d_other = abs(Fraction(first) - exact), abs(Fraction(other) - exact)
    if d_other < d_first or (d_other == d_first and float_word(other) % 2 == 0):
        return other
    return first


def fmaf(a: float, b: float, c: float) -> float:
    return round_f32(Fraction(a) * Fraction(b) + Fraction(c))


def sqrtf(x: float) -> float:
    # The double square root of a float32 is correctly rounded, and rounding it again to float32
    # is still correct (53 >= 2 * 24 + 2).
    return f32(math.sqrt(x))


def dataset(records: int) -> tuple[float, float, list[tuple[float, float]]]:
    rng = random.Random(SEED)
    query_lat = f32(rng.uniform(0.0, 100.0))
    query_lng = f32(rng.uniform(0.0, 100.0))
    locations = [
        (f32(rng.uniform(0.0, 100.0)), f32(rng.uniform(0.0, 100.0)))
        for _ in range(records)
    ]
    return query_lat, query_lng, locations


def expected_distances(query_lat: float, query_lng: float,
                       locations: list[tuple[float, float]]) -> list[float]:
    output = []
    for lat, lng in locations:
        dx = f32(query_lat - lat)
        dy = f32(query_lng - lng)
        dy_sq = f32(dy * dy)
        output.append(sqrtf(fmaf(dx, dx, dy_sq)))
    return output


def write_f32(path: Path, values) -> None:
    data = array("f", values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


def generate(records: int, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8, max_ulp: int = 1) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if records < TOP_K or records > 8_000_000:
        raise ValueError(f"records must be between {TOP_K} and 8000000")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    if max_ulp < 0:
        raise ValueError("max_ulp must be nonnegative")
    if records * 16 + 0x200000 > 0x70000000:
        raise ValueError("nearn arrays exceed the GPU DRAM address window")

    GENERATED.mkdir(exist_ok=True)
    query_lat, query_lng, locations = dataset(records)
    expected = expected_distances(query_lat, query_lng, locations)
    write_f32(GENERATED / "input.bin",
              (coordinate for location in locations for coordinate in location))
    write_f32(GENERATED / "expected.bin", expected)
    top = sorted(range(records), key=lambda index: (expected[index], index))[:TOP_K]
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define NEARN_RECORDS {records}u",
        f"#define NEARN_QUERY_LAT {query_lat.hex()}f",
        f"#define NEARN_QUERY_LNG {query_lng.hex()}f",
        f"#define NEARN_MAX_ULP {max_ulp}u",
        f"#define NEARN_TOP_K {TOP_K}u",
        "#define NEARN_EXPECTED_TOP {" + ",".join(f"{index}u" for index in top) + "}",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    asm = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl nearn_locations', 'nearn_locations:',
        '.incbin "generated/input.bin"',
        '.balign 64', '.globl nearn_expected', 'nearn_expected:',
        '.incbin "generated/expected.bin"',
        '.section .bss,"aw",@nobits', '.balign 64',
        '.globl nearn_guard_before', 'nearn_guard_before:', '.zero 64',
        '.globl nearn_distances', 'nearn_distances:', f'.zero {records * 4}',
        '.globl nearn_guard_after', 'nearn_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"records": records, "sms": sms, "top": top}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=int, default=4096)
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--max-ulp", type=int, default=1,
                        help="largest distance error, in float32 ulps, the host accepts")
    args = parser.parse_args()
    case = generate(args.records, args.preset, args.warps_per_core, args.max_ulp)
    print(f"nearn: {case['records']} records, {case['sms']} cluster(s), top {case['top']}")


if __name__ == "__main__":
    main()
