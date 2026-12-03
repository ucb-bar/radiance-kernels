#!/usr/bin/env python3
"""Generate data for the Rodinia/Vortex Pathfinder kernel: a minimum-cost path down a wall.

  cost[0][c] = wall[0][c]
  cost[r][c] = wall[r][c] + min(cost[r-1][c-1], cost[r-1][c], cost[r-1][c+1])
  (a missing neighbour at either edge is replaced by cost[r-1][c]); output = cost[rows-1]

The wall follows the Vortex host (tests/opencl/pathfinder, revision
b447578d9f3bb116d658c614cf3407153f0536da): srand(9), then rand() % 10 per cell, with glibc's
rand() reproduced in pure Python (../glibc_rand.py).  The expected final row comes from a plain
full-row dynamic program, and is cross-checked here against a model of the device's partition
(each cluster advances the contracting dependency cone of its own 64-byte-aligned output
columns).

Fixtures: upstream-canary (16 x 64, the Vortex default), meaningful (256 x 4096), custom
(--rows/--cols).  Writes data.S (wall and expected row in .data; per-cluster ping-pong scratch,
output, owner map and guards) and generated/{config.h,wall.bin,expected.bin}.  Deterministic.
"""

from __future__ import annotations

import argparse
from array import array
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)
from glibc_rand import GlibcRand  # noqa: E402

GENERATED = ROOT / "generated"
SEED = 9
FIXTURES = {"upstream-canary": (16, 64), "meaningful": (256, 4096)}
INTS_PER_CACHE_LINE = 16
PHASE_BARRIER_ID = 12
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def fnv64(words) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ (int(word) & MASK32)) * FNV_PRIME) & MASK64
    return value


def write_i32(path: Path, values) -> None:
    packed = array("i", values)
    if packed.itemsize != 4:
        raise RuntimeError("host int is not 32 bits")
    if sys.byteorder != "little":
        packed.byteswap()
    path.write_bytes(packed.tobytes())


def fixture_wall(rows: int, cols: int) -> list[int]:
    """The Vortex host's srand(9); rand() % 10 stream."""
    rng = GlibcRand(SEED)
    return [rng.rand() % 10 for _ in range(rows * cols)]


def cpu_oracle(wall: list[int], rows: int, cols: int) -> list[int]:
    """Full-row dynamic program, as the upstream host reference."""
    previous = list(wall[:cols])
    for row in range(1, rows):
        current = [0] * cols
        base = row * cols
        for column in range(cols):
            up = previous[column]
            left = previous[column - 1] if column > 0 else up
            right = previous[column + 1] if column + 1 < cols else up
            current[column] = wall[base + column] + min(left, up, right)
        previous = current
    return previous


def partition_boundaries(cols: int, sms: int) -> list[int]:
    chunks = cols // INTS_PER_CACHE_LINE
    base, extra = divmod(chunks, sms)
    boundaries = [0]
    cursor = 0
    for sm in range(sms):
        cursor += base + int(sm < extra)
        boundaries.append(cursor * INTS_PER_CACHE_LINE)
    return boundaries


def ownership(cols: int, sms: int) -> tuple[list[int], list[int]]:
    boundaries = partition_boundaries(cols, sms)
    owners = [-1] * cols
    visits = [0] * cols
    for sm, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        for column in range(begin, end):
            owners[column] = sm
            visits[column] += 1
    if visits != [1] * cols:
        raise ValueError("partition does not own every final-row value once")
    for begin in range(0, cols, INTS_PER_CACHE_LINE):
        if len(set(owners[begin:begin + INTS_PER_CACHE_LINE])) != 1:
            raise ValueError("partition splits a final-row cache line")
    return owners, boundaries


def partitioned_model(wall: list[int], rows: int, cols: int,
                      sms: int) -> tuple[list[int], list[int]]:
    """The device's independent contracting cones, one per cluster."""
    owners, boundaries = ownership(cols, sms)
    output = [None] * cols
    for owned_begin, owned_end in zip(boundaries, boundaries[1:]):
        previous = [0] * cols
        following = [0] * cols
        halo = rows - 1
        begin = max(0, owned_begin - halo)
        end = min(cols, owned_end + halo)
        previous[begin:end] = wall[begin:end]
        for row in range(1, rows):
            remaining = rows - 1 - row
            begin = max(0, owned_begin - remaining)
            end = min(cols, owned_end + remaining)
            base = row * cols
            for column in range(begin, end):
                up = previous[column]
                left = previous[column - 1] if column > 0 else up
                right = previous[column + 1] if column + 1 < cols else up
                following[column] = wall[base + column] + min(left, up, right)
            previous, following = following, previous
        output[owned_begin:owned_end] = previous[owned_begin:owned_end]
    if any(value is None for value in output):
        raise ValueError("partitioned model left final-row values unwritten")
    return [int(value) for value in output], owners


def validate_parameters(rows: int, cols: int, sms: int, warps_per_core: int) -> None:
    if rows < 2 or rows > 1_000_000:
        raise ValueError("rows must be between 2 and 1000000")
    if cols < sms * INTS_PER_CACHE_LINE:
        raise ValueError("cols needs at least one cache line per cluster")
    if cols % INTS_PER_CACHE_LINE:
        raise ValueError("cols must be a multiple of 16 int32 values")
    if rows * cols > 16_777_216:
        raise ValueError("workload exceeds the 16M-cell generation limit")
    if rows * 9 > 0x7fffffff:
        raise ValueError("maximum path cost does not fit int32_t")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")


def generate(rows: int, cols: int, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    validate_parameters(rows, cols, sms, warps_per_core)
    wall = fixture_wall(rows, cols)
    expected = cpu_oracle(wall, rows, cols)
    modeled, owners = partitioned_model(wall, rows, cols, sms)
    if modeled != expected:
        raise ValueError("partitioned device model disagrees with the CPU oracle")

    GENERATED.mkdir(exist_ok=True)
    write_i32(GENERATED / "wall.bin", wall)
    write_i32(GENERATED / "expected.bin", expected)
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define PATHFINDER_ROWS {rows}u",
        f"#define PATHFINDER_COLS {cols}u",
        f"#define PATHFINDER_INTS_PER_LINE {INTS_PER_CACHE_LINE}u",
        f"#define PATHFINDER_PHASE_BARRIER_ID {PHASE_BARRIER_ID}u",
        f"#define PATHFINDER_OUTPUT_DIGEST 0x{fnv64(expected):016x}ULL",
        f"#define PATHFINDER_OWNER_DIGEST 0x{fnv64(owners):016x}ULL",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    assembly = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl pathfinder_wall', 'pathfinder_wall:',
        '.incbin "generated/wall.bin"',
        '.balign 64', '.globl pathfinder_expected', 'pathfinder_expected:',
        '.incbin "generated/expected.bin"',
        '.balign 64', '.globl pathfinder_scratch', 'pathfinder_scratch:',
        f'.zero {sms * 2 * cols * 4}',
        '.balign 64', '.globl pathfinder_guard_before',
        'pathfinder_guard_before:',
        *(f'.long 0x{(0xFAEE0000 ^ index):08x}' for index in range(16)),
        '.globl pathfinder_output', 'pathfinder_output:',
        f'.zero {cols * 4}',
        '.balign 64', '.globl pathfinder_guard_middle',
        'pathfinder_guard_middle:',
        *(f'.long 0x{(0xFADD0000 ^ index):08x}' for index in range(16)),
        '.globl pathfinder_owners', 'pathfinder_owners:',
        f'.zero {cols * 4}',
        '.balign 64', '.globl pathfinder_guard_after',
        'pathfinder_guard_after:',
        *(f'.long 0x{(0xFAAA0000 ^ index):08x}' for index in range(16)),
    ]
    (ROOT / "data.S").write_text("\n".join(assembly) + "\n")
    return {"rows": rows, "cols": cols, "sms": sms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", choices=(*FIXTURES, "custom"), default="upstream-canary")
    parser.add_argument("--rows", type=int, help="with --fixture custom")
    parser.add_argument("--cols", type=int, help="with --fixture custom; a multiple of 16")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8)
    args = parser.parse_args()
    if args.fixture == "custom":
        if args.rows is None or args.cols is None:
            parser.error("--fixture custom requires --rows and --cols")
        rows, cols = args.rows, args.cols
    else:
        if args.rows is not None or args.cols is not None:
            parser.error("--rows/--cols are valid only with --fixture custom")
        rows, cols = FIXTURES[args.fixture]
    case = generate(rows, cols, args.preset, args.warps_per_core)
    print(f"pathfinder: {case['rows']} x {case['cols']}, {case['sms']} cluster(s)")


if __name__ == "__main__":
    main()
