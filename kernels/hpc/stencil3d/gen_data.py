#!/usr/bin/env python3
"""Generate data for the Vortex stencil3d kernel: a 27-point box average with boundary
replication over a size^3 float32 volume.

  out[z][y][x] = (sum_{dz,dy,dx in -1..1} in[clamp(z+dz)][clamp(y+dy)][clamp(x+dx)]) / 27

The input follows the Vortex host (tests/regression/stencil3d, revision
b447578d9f3bb116d658c614cf3407153f0536da): srand(50), then float(rand()) / RAND_MAX in float32,
with glibc's rand() reproduced in pure Python (../glibc_rand.py).  The expected output sums the
27 neighbours in the device's order in float32.

Writes data.S (input and expected output in .data, the output with guards in .bss) and
generated/{config.h,input.bin,expected.bin}.  Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)
from glibc_rand import RAND_MAX, GlibcRand  # noqa: E402

GENERATED = ROOT / "generated"
SEED = 50
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def digest(words: list[int]) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ word) * FNV_PRIME) & MASK64
    return value


def reference_input(elements: int) -> list[float]:
    # float(rand()) / RAND_MAX, with both operands converted to float first.
    rng = GlibcRand(SEED)
    denominator = f32(float(RAND_MAX))
    return [f32(f32(float(rng.rand())) / denominator) for _ in range(elements)]


def reference_output(values: list[float], size: int) -> list[float]:
    plane = size * size
    output: list[float] = []
    for z in range(size):
        for y in range(size):
            for x in range(size):
                total = f32(0.0)
                for dz in (-1, 0, 1):
                    nz = min(size - 1, max(0, z + dz))
                    for dy in (-1, 0, 1):
                        ny = min(size - 1, max(0, y + dy))
                        for dx in (-1, 0, 1):
                            nx = min(size - 1, max(0, x + dx))
                            total = f32(total + values[nz * plane + ny * size + nx])
                output.append(f32(total / f32(27.0)))
    return output


def write_f32(path: Path, values: list[float]) -> None:
    data = array("f", values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


def generate(size: int, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8, max_ulp: int = 6) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if size < 2 or size > 256:
        raise ValueError("size must be between 2 and 256")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    if max_ulp < 0:
        raise ValueError("max_ulp must be nonnegative")
    elements = size ** 3
    if elements * 12 + 0x200000 > 0x70000000:
        raise ValueError("stencil arrays exceed the GPU DRAM address window")

    GENERATED.mkdir(exist_ok=True)
    source = reference_input(elements)
    expected = reference_output(source, size)
    write_f32(GENERATED / "input.bin", source)
    write_f32(GENERATED / "expected.bin", expected)
    expected_digest = digest([float_word(value) for value in expected])
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define STENCIL3D_SIZE {size}u",
        f"#define STENCIL3D_ELEMENTS {elements}u",
        f"#define STENCIL3D_MAX_ULP {max_ulp}u",
        f"#define STENCIL3D_EXPECTED_DIGEST 0x{expected_digest:016x}ULL",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    asm = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl stencil3d_input', 'stencil3d_input:',
        '.incbin "generated/input.bin"',
        '.balign 64', '.globl stencil3d_expected', 'stencil3d_expected:',
        '.incbin "generated/expected.bin"',
        '.section .bss,"aw",@nobits', '.balign 64',
        '.globl stencil3d_guard_before', 'stencil3d_guard_before:', '.zero 64',
        '.globl stencil3d_output', 'stencil3d_output:', f'.zero {elements * 4}',
        '.globl stencil3d_guard_after', 'stencil3d_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"size": size, "sms": sms, "expected_digest": expected_digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=8, help="edge of the cubic volume (2..256)")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--max-ulp", type=int, default=6,
                        help="largest error, in float32 ulps, the host accepts "
                             "(Vortex's own tolerance is 6)")
    args = parser.parse_args()
    case = generate(args.size, args.preset, args.warps_per_core, args.max_ulp)
    print(f"stencil3d: {case['size']}^3, {case['sms']} cluster(s)")


if __name__ == "__main__":
    main()
