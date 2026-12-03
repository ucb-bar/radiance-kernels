#!/usr/bin/env python3
"""Generate data for one STREAM operation (Copy, Scale, Add or Triad, float32).

  Copy   c = a          Scale  b = scalar * c
  Add    c = a + b      Triad  a = b + scalar * c

The inputs are small exact integers in float32 (a[i] = i % 1024 + 1, b[i] = 3i % 1024 + 2,
c[i] = 5i % 1024 + 3), so every result is exact and the expected digest does not depend on
rounding.  The host checks an FNV-1a digest of the output array (all of it up to 1024 elements,
64 evenly spaced samples above that unless --full-host-check) plus guard bands on both sides.

Writes data.S (the two inputs in .data, the output with its guards in .bss) and
generated/{config.h,a.bin,b.bin,c.bin}.  Deterministic: no random numbers.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)

GENERATED = ROOT / "generated"
KINDS = {"copy": 0, "scale": 1, "add": 2, "triad": 3}
OUTPUT = {"copy": "c", "scale": "b", "add": "c", "triad": "a"}
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1


def input_value(name: str, i: int) -> float:
    if name == "a":
        return float(i % 1024 + 1)
    if name == "b":
        return float((3 * i) % 1024 + 2)
    return float((5 * i) % 1024 + 3)


def result_value(kind: str, i: int, scalar: float) -> float:
    a, b, c = (input_value(name, i) for name in "abc")
    return {"copy": a, "scale": scalar * c, "add": a + b,
            "triad": b + scalar * c}[kind]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def digest(words) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ word) * FNV_PRIME) & MASK64
    return value


def write_input(path: Path, name: str, elements: int) -> None:
    with path.open("wb") as stream:
        for start in range(0, elements, 32768):
            words = [input_value(name, i)
                     for i in range(start, min(start + 32768, elements))]
            stream.write(struct.pack(f"<{len(words)}f", *words))


def generate(kind: str, elements: int,
             preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 4, scalar: float = 3.0,
             full_host_check: bool = False,
             block_cyclic_lines: bool = False,
             block_cyclic_chunk_lines: int = 0,
             array_offset_bytes: int = 0) -> dict:
    if elements < 2 or elements & 1:
        raise ValueError("elements must be an even integer of at least 2")
    if elements * 12 + 0x100000 + 2 * array_offset_bytes > 0x70000000:
        raise ValueError("STREAM arrays exceed the GPU DRAM address window")
    # The GPU address hash (soc/scramble_gpu_elf.py) sends consecutive units round-robin to the
    # L2 slices, each with its own DRAM channel.  A multiple of 128 keeps an offset a whole number
    # of units in every slice, so the arrays stay line-aligned in slice-local space.
    if array_offset_bytes < 0 or array_offset_bytes % 128:
        raise ValueError("array_offset_bytes must be a nonnegative multiple of 128")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError("scalar must be finite and greater than zero")
    sms = hpc_presets.resolve(preset).clusters
    if block_cyclic_lines and block_cyclic_chunk_lines:
        raise ValueError("select only one STREAM block-cyclic schedule")
    if block_cyclic_chunk_lines < 0:
        raise ValueError("block-cyclic chunk lines must be nonnegative")
    GENERATED.mkdir(exist_ok=True)
    output = OUTPUT[kind]
    for name in "abc":
        if name != output:
            write_input(GENERATED / f"{name}.bin", name, elements)
        else:
            (GENERATED / f"{name}.bin").write_bytes(b"")
    values = [float_word(result_value(kind, i, scalar)) for i in range(elements)]
    expected = digest(values)
    samples = min(64, elements) if elements > 1024 and not full_host_check else 0
    positions = [i * (elements - 1) // (samples - 1) for i in range(samples)] if samples else []
    expected_sample = digest(values[i] for i in positions) if samples else None
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define STREAM_KIND {KINDS[kind]}",
        f"#define STREAM_ELEMENTS {elements}u",
        f"#define STREAM_SCALAR {scalar.hex()}f",
        f"#define STREAM_READBACK_SAMPLES {samples}u",
        f"#define STREAM_EXPECTED_READBACK_DIGEST 0x{(expected_sample or expected):016x}ULL",
        f"#define STREAM_BLOCK_CYCLIC_CHUNK_LINES {block_cyclic_chunk_lines}u",
        f"#define STREAM_BLOCK_CYCLIC_LINES {int(block_cyclic_lines)}",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    # Array k (in link order: the two .data inputs, then the .bss output) is pushed
    # k * array_offset_bytes further along.  The padding goes before stream_guard_before so the
    # guard band stays adjacent to the output array and still detects an overrun.
    asm = ['.section .data,"aw",@progbits']
    for index, name in enumerate(n for n in "abc" if n != output):
        if index and array_offset_bytes:
            asm += [f".zero {array_offset_bytes}"]
        asm += [".balign 64", f".globl stream_{name}", f"stream_{name}:",
                f'.incbin "generated/{name}.bin"']
    asm += ['.section .bss,"aw",@nobits']
    if array_offset_bytes:
        asm += [".balign 64", f".zero {array_offset_bytes}"]
    asm += [
        '.balign 64',
        '.globl stream_guard_before', 'stream_guard_before:', '.zero 64',
        f'.globl stream_{output}', f'stream_{output}:', f'.zero {elements * 4}',
        '.globl stream_guard_after', 'stream_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"kind": kind, "elements": elements, "sms": sms,
            "expected_digest": expected, "readback_samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=KINDS, default="copy")
    parser.add_argument("--elements", type=int, default=256)
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--scalar", type=float, default=3.0,
                        help="Scale/Triad scalar (STREAM v5.10 uses 3.0)")
    parser.add_argument("--full-host-check", action="store_true",
                        help="digest every output word on the host, not 64 samples")
    parser.add_argument("--block-cyclic-lines", action="store_true",
                        help="round-robin single 64-byte lines across clusters")
    parser.add_argument("--block-cyclic-chunk-lines", type=int, default=0,
                        help="round-robin chunks of this many 64-byte lines across clusters")
    parser.add_argument("--array-offset-bytes", type=int, default=0,
                        help="push array k of 3 by k*N bytes (multiple of 128)")
    args = parser.parse_args()
    case = generate(args.kind, args.elements, args.preset, args.warps_per_core, args.scalar,
                    args.full_host_check, args.block_cyclic_lines,
                    args.block_cyclic_chunk_lines, args.array_offset_bytes)
    print(f"stream {case['kind']}: {case['elements']} elements, {case['sms']} cluster(s)")


if __name__ == "__main__":
    main()
