#!/usr/bin/env python3
"""Generate data for the BabelStream-derived float32 Dot reduction.

  sum = sum_i a[i] * b[i]        a[i] = 0.1f, b[i] = 0.2f

Each cluster accumulates a strided per-thread partial over the input lines it owns, reduces its
threads' partials with a shared-memory tree, and stores one float32 partial; the host adds the
partials in cluster order.  The generator emulates that exact float32 operation order (which
depends on the cluster count and on the warps per core), so the host can check every partial,
their digest and the final scalar bit for bit.

Writes data.S (a and b in .data, the per-cluster partials -- one 64-byte line each -- with guards
in .bss) and generated/{config.h,a.bin,b.bin}.  Deterministic: no random numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)

GENERATED = ROOT / "generated"
START_A = 0.1
START_B = 0.2
MU_NUM_CORES = 2
MU_NUM_THREADS = 16
LINE_BYTES = 64
# One float32 partial per cluster, one 64-byte line apart, so no two clusters write the same line;
# the device and the host index stream_dot_partial at this stride.
PARTIAL_STRIDE_FLOATS = LINE_BYTES // 4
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


def partition(total: int, count: int, index: int, granule: int = 16) -> tuple[int, int]:
    chunks = (total + granule - 1) // granule
    base, extra = divmod(chunks, count)
    begin_chunk = index * base + min(index, extra)
    owned = base + (1 if index < extra else 0)
    return min(total, begin_chunk * granule), min(total, (begin_chunk + owned) * granule)


def expected_partials(elements: int, sms: int, warps_per_core: int,
                      block_cyclic_chunk_elements: int = 0) -> list[float]:
    threads = warps_per_core * MU_NUM_CORES * MU_NUM_THREADS
    product = f32(f32(START_A) * f32(START_B))
    partials = []
    for sm in range(sms):
        scratch = [f32(0.0) for _ in range(threads)]
        ranges = []
        if block_cyclic_chunk_elements:
            chunks = (elements + block_cyclic_chunk_elements - 1) // block_cyclic_chunk_elements
            for chunk in range(sm, chunks, sms):
                begin = chunk * block_cyclic_chunk_elements
                end = min(elements, begin + block_cyclic_chunk_elements)
                ranges.append((begin, end))
        else:
            ranges.append(partition(elements, sms, sm))
        for tid in range(threads):
            for begin, end in ranges:
                for _ in range(begin + tid, end, threads):
                    scratch[tid] = f32(scratch[tid] + product)
        offset = threads // 2
        while offset:
            for tid in range(offset):
                scratch[tid] = f32(scratch[tid] + scratch[tid + offset])
            offset //= 2
        partials.append(scratch[0])
    return partials


def expected_final_sum(partials: list[float]) -> float:
    """The host's ordered binary32 sum of the device partials."""
    result = f32(0.0)
    for value in partials:
        result = f32(result + value)
    return result


def write_constant(path: Path, value: float, elements: int) -> None:
    word = struct.pack("<f", f32(value))
    with path.open("wb") as stream:
        block = word * min(elements, 65536)
        left = elements
        while left:
            count = min(left, 65536)
            stream.write(block[:count * 4])
            left -= count


def generate(elements: int, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8, block_cyclic_chunk_elements: int = 0) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if elements < 256 or elements % 16:
        raise ValueError("elements must be a multiple of 16 and at least 256")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    if (block_cyclic_chunk_elements < 0 or
            (block_cyclic_chunk_elements and
             (block_cyclic_chunk_elements < 16 or
              block_cyclic_chunk_elements % 16))):
        raise ValueError(
            "block-cyclic chunk elements must be zero or a positive multiple of 16")
    if elements * 8 + 0x100000 > 0x70000000:
        raise ValueError("Dot arrays exceed the GPU DRAM address window")

    GENERATED.mkdir(exist_ok=True)
    write_constant(GENERATED / "a.bin", START_A, elements)
    write_constant(GENERATED / "b.bin", START_B, elements)
    partials = expected_partials(
        elements, sms, warps_per_core, block_cyclic_chunk_elements)
    words = [float_word(value) for value in partials]
    expected_digest = digest(words)
    expected_final = expected_final_sum(partials)
    expected_words = ", ".join(f"0x{word:08x}u" for word in words)
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define STREAM_DOT_ELEMENTS {elements}u",
        f"#define STREAM_DOT_BLOCK_CYCLIC_CHUNK_ELEMENTS {block_cyclic_chunk_elements}u",
        f"#define STREAM_DOT_PARTIAL_STRIDE_FLOATS {PARTIAL_STRIDE_FLOATS}u",
        f"#define STREAM_DOT_EXPECTED_WORDS {{{expected_words}}}",
        f"#define STREAM_DOT_EXPECTED_DIGEST 0x{expected_digest:016x}ULL",
        f"#define STREAM_DOT_EXPECTED_FINAL_WORD 0x{float_word(expected_final):08x}u",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    asm = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl stream_dot_a', 'stream_dot_a:',
        '.incbin "generated/a.bin"',
        '.balign 64', '.globl stream_dot_b', 'stream_dot_b:',
        '.incbin "generated/b.bin"',
        '.section .bss,"aw",@nobits', '.balign 64',
        '.globl stream_dot_guard_before', 'stream_dot_guard_before:', '.zero 64',
        # One 64-byte line per cluster: each cluster's only store lands at byte 0 of its own line.
        '.globl stream_dot_partial', 'stream_dot_partial:',
        f'.zero {LINE_BYTES * sms}',
        '.balign 64',
        '.globl stream_dot_guard_after', 'stream_dot_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"elements": elements, "sms": sms, "final_word": float_word(expected_final)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--elements", type=int, default=256,
                        help="input length, a multiple of 16 and at least 256")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8,
                        help="must match OCC: the expected partials follow the thread count")
    parser.add_argument("--block-cyclic-chunk-elements", type=int, default=0,
                        help="round-robin chunks of this many elements (multiple of 16) "
                             "across clusters instead of one contiguous range each")
    args = parser.parse_args()
    case = generate(args.elements, args.preset, args.warps_per_core,
                    args.block_cyclic_chunk_elements)
    print(f"stream_dot: {case['elements']} elements, {case['sms']} cluster(s), "
          f"final 0x{case['final_word']:08x}")


if __name__ == "__main__":
    main()
