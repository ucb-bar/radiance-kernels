#!/usr/bin/env python3
"""Generate data for the spmv_jds kernel (Parboil spmv, JDS format, as in Vortex tests/opencl/spmv).

  for each JDS row r (output row perm[r]):
    sum = 0; for k < group_bound[r / 32]: j = jds_ptr[k] + r; sum += data[j] * x[index[j]]
    y[perm[r]] = sum

The matrix is converted to JDS exactly as Parboil's convert_dataset.c does (rows sorted by
descending nonzero count, groups of 32 rows, zero padding), except that a padding term gets index
0 instead of -1, so it no longer reads x[-1]; its value is still 0.0f.  The expected output is
computed in the kernel's float32 order (multiply, then add, increasing k, no contraction).

The default matrix is a deterministic symmetric fixture (a diagonal plus about 2.1 off-diagonal
pairs per row, --fixture-rows / --fixture-seed).  A real symmetric MatrixMarket matrix can be used
instead with --matrix/--vector/--gold (Parboil's .mtx, .vec and .gold); its gold output must then
also agree with the generated oracle within Parboil's tolerance.

Each cluster owns a contiguous range of output rows, balanced by nonzeros and cut on 16-row
(64-byte) boundaries; --block-cyclic-rows N deals out N-row chunks round-robin instead.

Writes data.S and generated/{config.h,ops.h,data.bin,indices.bin,row_to_jds.bin,x.bin,
jds_ptr.bin,group_bounds.bin,expected.bin}.  Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
import sys
from typing import Iterable


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)

GENERATED = ROOT / "generated"
JDS_WARP_SIZE = 32
OUTPUT_LINE_FLOATS = 16
ABS_TOL_SCALE = 1.0e-4
REL_TOL = 0.002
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
        value = ((value ^ int(word)) * FNV_PRIME) & MASK64
    return value


@dataclass
class Dataset:
    name: str
    rows: list[list[tuple[int, float]]]
    vector: list[float]
    stored_nnz: int
    upstream_gold: list[float] | None = None


@dataclass
class Jds:
    dimension: int
    data: list[float]
    indices: list[int]
    row_to_jds: list[int]
    pointers: list[int]
    group_bounds: list[int]
    row_nnz: list[int]
    padded_rows: int


def fixture_dataset(rows: int, seed: int) -> Dataset:
    if rows < 64 or rows > 1_000_000:
        raise ValueError("fixture rows must be between 64 and 1000000")
    expanded: list[list[tuple[int, float]]] = [[] for _ in range(rows)]
    stored = 0
    for row in range(rows):
        diagonal = f32(2.0 + ((row * 17 + seed) % 11) / 8.0)
        expanded[row].append((row, diagonal))
        stored += 1

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for row in range(rows):
        offsets = [1]
        if row % 2 == 0:
            offsets.append(3)
        if row % 3 == 0:
            offsets.append(7)
        if row % 5 == 0:
            offsets.append(13)
        if row % 11 == 0:
            offsets.append(29)
        for offset in offsets:
            col = (row + offset) % rows
            pair = (min(row, col), max(row, col))
            if pair[0] != pair[1] and pair not in seen:
                seen.add(pair)
                pairs.append(pair)
    for ordinal, (row, col) in enumerate(pairs):
        numerator = ((row * 31 + col * 17 + ordinal * 7 + seed) % 23) - 11
        if numerator == 0:
            numerator = 1
        value = f32(numerator / 16.0)
        expanded[row].append((col, value))
        expanded[col].append((row, value))
        stored += 1

    vector = [f32((((index * 13 + seed) % 29) + 1) / 17.0)
              for index in range(rows)]
    return Dataset(
        name=f"fixture-{rows}-seed-{seed}", rows=expanded, vector=vector,
        stored_nnz=stored,
    )


def read_matrix_market(path: Path) -> tuple[list[list[tuple[int, float]]], int]:
    with path.open("r", encoding="ascii") as stream:
        banner = stream.readline().strip().lower().split()
        if banner != ["%%matrixmarket", "matrix", "coordinate", "real", "symmetric"]:
            raise ValueError("expected a real symmetric coordinate MatrixMarket file")
        line = stream.readline()
        while line.startswith("%"):
            line = stream.readline()
        dimensions = line.split()
        if len(dimensions) != 3:
            raise ValueError("invalid MatrixMarket dimensions")
        row_count, col_count, declared = map(int, dimensions)
        if row_count != col_count or row_count <= 0:
            raise ValueError("SpMV input must be a nonempty square matrix")
        rows: list[list[tuple[int, float]]] = [[] for _ in range(row_count)]
        stored = 0
        for line in stream:
            if not line.strip() or line.startswith("%"):
                continue
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"invalid MatrixMarket entry: {line.rstrip()}")
            row = int(fields[0]) - 1
            col = int(fields[1]) - 1
            if not (0 <= row < row_count and 0 <= col < col_count):
                raise ValueError("MatrixMarket index outside declared dimensions")
            value = f32(float(fields[2]))
            rows[row].append((col, value))
            if row != col:
                rows[col].append((row, value))
            stored += 1
        if stored != declared:
            raise ValueError(f"declared {declared} entries but read {stored}")
    return rows, stored


def read_raw_f32(path: Path, count: int) -> list[float]:
    data = path.read_bytes()
    if len(data) != count * 4:
        raise ValueError(f"{path} has {len(data)} bytes; expected {count * 4}")
    return list(struct.unpack(f"<{count}f", data))


def read_gold(path: Path, count: int) -> list[float]:
    data = path.read_bytes()
    if len(data) < 4:
        raise ValueError(f"{path} is too short")
    (declared,) = struct.unpack_from("<I", data)
    if declared != count or len(data) != 4 + count * 4:
        raise ValueError(
            f"{path} declares {declared} floats and has {len(data)} bytes; "
            f"expected {count} floats")
    return list(struct.unpack_from(f"<{count}f", data, 4))


def imported_dataset(matrix: Path, vector: Path, gold: Path,
                     name: str) -> Dataset:
    rows, stored = read_matrix_market(matrix)
    dimension = len(rows)
    return Dataset(
        name=name, rows=rows, vector=read_raw_f32(vector, dimension),
        stored_nnz=stored,
        upstream_gold=read_gold(gold, dimension),
    )


def build_jds(rows: list[list[tuple[int, float]]]) -> Jds:
    dimension = len(rows)
    if dimension == 0:
        raise ValueError("matrix cannot be empty")
    for entries in rows:
        for column, value in entries:
            if not 0 <= column < dimension:
                raise ValueError("column outside matrix")
            if not (-3.4028235e38 <= value <= 3.4028235e38):
                raise ValueError("matrix contains a non-finite value")

    # Python's stable sort gives the deterministic form of the two upstream
    # row-only qsorts: descending nnz, then original row order for ties.
    permutation = sorted(range(dimension), key=lambda row: -len(rows[row]))
    padded_rows = ((dimension + JDS_WARP_SIZE - 1) // JDS_WARP_SIZE) * JDS_WARP_SIZE
    permutation.extend([-1] * (padded_rows - dimension))
    row_to_jds = [0] * dimension
    for jds_row, original in enumerate(permutation):
        if original >= 0:
            row_to_jds[original] = jds_row

    group_bounds = []
    for begin in range(0, padded_rows, JDS_WARP_SIZE):
        original = permutation[begin]
        group_bounds.append(len(rows[original]) if original >= 0 else 0)
    depth = group_bounds[0]
    data: list[float] = []
    indices: list[int] = []
    pointers: list[int] = []
    for k in range(depth):
        pointers.append(len(data))
        for group, bound in enumerate(group_bounds):
            if bound <= k:
                break
            begin = group * JDS_WARP_SIZE
            for jds_row in range(begin, begin + JDS_WARP_SIZE):
                original = permutation[jds_row]
                if original >= 0 and k < len(rows[original]):
                    column, value = rows[original][k]
                    data.append(f32(value))
                    indices.append(column)
                else:
                    # Parboil's convert_dataset.c writes index=-1 for this zero.
                    # Index 0 removes its undefined x[-1] access while retaining
                    # the exact zero term and group-bound loop iteration.
                    data.append(f32(0.0))
                    indices.append(0)

    jds = Jds(
        dimension=dimension, data=data, indices=indices,
        row_to_jds=row_to_jds, pointers=pointers,
        group_bounds=group_bounds, row_nnz=[len(row) for row in rows],
        padded_rows=padded_rows,
    )
    validate_jds(jds)
    return jds


def validate_jds(jds: Jds) -> None:
    if sorted(jds.row_to_jds) != list(range(jds.dimension)):
        # The JDS positions include padded rows, so compare only real positions.
        positions = sorted(jds.row_to_jds)
        if len(positions) != jds.dimension or len(set(positions)) != jds.dimension:
            raise ValueError("row-to-JDS mapping is not one-to-one")
    if len(jds.data) != len(jds.indices):
        raise ValueError("JDS data/index length mismatch")
    for row, jds_row in enumerate(jds.row_to_jds):
        bound = jds.group_bounds[jds_row // JDS_WARP_SIZE]
        if bound < jds.row_nnz[row]:
            raise ValueError("JDS group bound omits a real matrix entry")
        for k in range(bound):
            address = jds.pointers[k] + jds_row
            if not 0 <= address < len(jds.data):
                raise ValueError("JDS pointer arithmetic is outside data")


def reference_row(jds: Jds, vector: list[float], row: int) -> float:
    jds_row = jds.row_to_jds[row]
    bound = jds.group_bounds[jds_row // JDS_WARP_SIZE]
    total = f32(0.0)
    for k in range(bound):
        address = jds.pointers[k] + jds_row
        product = f32(jds.data[address] * vector[jds.indices[address]])
        total = f32(total + product)
    return total


def reference_output(jds: Jds, vector: list[float]) -> list[float]:
    if len(vector) != jds.dimension:
        raise ValueError("vector length does not match matrix")
    return [reference_row(jds, vector, row) for row in range(jds.dimension)]


def partitioned_reference_output(jds: Jds, vector: list[float],
                                 boundaries: list[int]) -> tuple[list[float], list[int]]:
    output = [f32(float("nan"))] * jds.dimension
    visits = [0] * jds.dimension
    for sm in range(len(boundaries) - 1):
        for row in range(boundaries[sm], boundaries[sm + 1]):
            output[row] = reference_row(jds, vector, row)
            visits[row] += 1
    return output, visits


def balanced_boundaries(row_nnz: list[int], sms: int,
                        granule: int = OUTPUT_LINE_FLOATS) -> list[int]:
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    dimension = len(row_nnz)
    chunks = (dimension + granule - 1) // granule
    if chunks < sms:
        raise ValueError("matrix needs at least one output cache line per SM")
    prefix = [0]
    for value in row_nnz:
        prefix.append(prefix[-1] + value)
    total = prefix[-1]
    boundaries = [0]
    previous_chunk = 0
    for part in range(1, sms):
        minimum = previous_chunk + 1
        maximum = chunks - (sms - part)
        target = total * part / sms
        chunk = min(
            range(minimum, maximum + 1),
            key=lambda candidate: (abs(prefix[min(dimension, candidate * granule)] - target),
                                   candidate),
        )
        boundaries.append(min(dimension, chunk * granule))
        previous_chunk = chunk
    boundaries.append(dimension)
    return boundaries


def partition_work(row_nnz: list[int], boundaries: list[int]) -> list[int]:
    return [sum(row_nnz[boundaries[i]:boundaries[i + 1]])
            for i in range(len(boundaries) - 1)]


def block_cyclic_ranges(dimension: int, sms: int,
                        chunk_rows: int) -> list[list[tuple[int, int]]]:
    chunks = (dimension + chunk_rows - 1) // chunk_rows
    return [[(chunk * chunk_rows, min(dimension, (chunk + 1) * chunk_rows))
             for chunk in range(sm, chunks, sms)]
            for sm in range(sms)]


def ranged_reference_output(jds: Jds, vector: list[float],
                            ownership: list[list[tuple[int, int]]]
                            ) -> tuple[list[float], list[int]]:
    output = [f32(float("nan"))] * jds.dimension
    visits = [0] * jds.dimension
    for ranges in ownership:
        for begin, end in ranges:
            for row in range(begin, end):
                output[row] = reference_row(jds, vector, row)
                visits[row] += 1
    return output, visits


def ranged_work(costs: list[int],
                ownership: list[list[tuple[int, int]]]) -> list[int]:
    return [sum(sum(costs[begin:end]) for begin, end in ranges)
            for ranges in ownership]


def validate_boundaries(boundaries: list[int], dimension: int, sms: int) -> None:
    if len(boundaries) != sms + 1 or boundaries[0] != 0 or boundaries[-1] != dimension:
        raise ValueError("partition does not cover the output domain")
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("partition contains an empty or overlapping range")
    if any(value % OUTPUT_LINE_FLOATS for value in boundaries[1:-1]):
        raise ValueError("internal partition boundary splits a 64-byte output line")


def oracle_tolerance(expected: list[float]) -> tuple[float, float]:
    return f32(ABS_TOL_SCALE * max(abs(value) for value in expected)), f32(REL_TOL)


def compare_upstream(expected: list[float], gold: list[float]) -> dict:
    if len(expected) != len(gold):
        raise ValueError("gold length mismatch")
    abs_tol = f32(ABS_TOL_SCALE * max(abs(value) for value in gold))
    bad = 0
    max_diff = 0.0
    for actual, reference in zip(expected, gold):
        diff = abs(f32(reference - actual))
        max_diff = max(max_diff, diff)
        if not (diff <= abs_tol or diff < REL_TOL * abs(reference)):
            bad += 1
    if bad:
        raise ValueError(f"generated ordered JDS oracle disagrees with upstream gold at {bad} rows")
    return {"checked": len(gold), "bad": bad, "max_abs_diff": max_diff,
            "absolute_tolerance": abs_tol, "relative_tolerance": REL_TOL}


def write_array(path: Path, typecode: str, values: Iterable[int | float]) -> None:
    data = array(typecode, values)
    if data.itemsize != 4:
        raise RuntimeError(f"array type {typecode} is not 32-bit")
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


def generate(dataset: Dataset, *, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8, block_cyclic_rows: int = 0) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    threads_per_block = warps_per_core * 2 * 16
    if (block_cyclic_rows < 0 or
            (block_cyclic_rows and
             (block_cyclic_rows % OUTPUT_LINE_FLOATS or
              block_cyclic_rows < threads_per_block))):
        raise ValueError(
            "block-cyclic rows must be zero or a cache-line multiple at least "
            "as large as the thread block")

    jds = build_jds(dataset.rows)
    expected = reference_output(jds, dataset.vector)
    expected_words = [float_word(value) for value in expected]
    expected_digest = digest(expected_words)
    boundaries = balanced_boundaries(jds.row_nnz, sms)
    validate_boundaries(boundaries, jds.dimension, sms)
    ownership = None
    loop_costs = [jds.group_bounds[row // JDS_WARP_SIZE]
                  for row in jds.row_to_jds]
    if block_cyclic_rows:
        ownership = block_cyclic_ranges(jds.dimension, sms,
                                        block_cyclic_rows)
        work = ranged_work(jds.row_nnz, ownership)
        loop_work = ranged_work(loop_costs, ownership)
        partitioned, visits = ranged_reference_output(
            jds, dataset.vector, ownership)
    else:
        work = partition_work(jds.row_nnz, boundaries)
        loop_work = partition_work(loop_costs, boundaries)
        partitioned, visits = partitioned_reference_output(
            jds, dataset.vector, boundaries)
    if sum(work) != sum(jds.row_nnz):
        raise ValueError("partition does not execute every real nonzero exactly once")
    if visits != [1] * jds.dimension:
        raise ValueError("partition does not execute every output exactly once")
    if [float_word(value) for value in partitioned] != expected_words:
        raise ValueError("partitioned model changes the ordered JDS result")
    upstream_validation = None
    if dataset.upstream_gold is not None:
        upstream_validation = compare_upstream(expected, dataset.upstream_gold)

    abs_tol, rel_tol = oracle_tolerance(expected)
    GENERATED.mkdir(exist_ok=True)
    write_array(GENERATED / "data.bin", "f", jds.data)
    write_array(GENERATED / "indices.bin", "I", jds.indices)
    write_array(GENERATED / "row_to_jds.bin", "I", jds.row_to_jds)
    write_array(GENERATED / "x.bin", "f", dataset.vector)
    write_array(GENERATED / "jds_ptr.bin", "I", jds.pointers)
    write_array(GENERATED / "group_bounds.bin", "I", jds.group_bounds)
    write_array(GENERATED / "expected.bin", "f", expected)

    total_bytes = (len(jds.data) * 8 + jds.dimension * 16 +
                   len(jds.pointers) * 4 + len(jds.group_bounds) * 4 + 256)
    if total_bytes + 0x200000 > 0x70000000:
        raise ValueError("JDS SpMV arrays exceed the GPU DRAM address window")

    boundary_initializer = "{" + ",".join(f"{value}u" for value in boundaries) + "}"
    config = [
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define SPMV_DIMENSION {jds.dimension}u",
        f"#define SPMV_JDS_WARP_SIZE {JDS_WARP_SIZE}u",
        f"#define SPMV_JDS_DEPTH {len(jds.pointers)}u",
        f"#define SPMV_BLOCK_CYCLIC_ROWS {block_cyclic_rows}u",
        f"#define SPMV_SM_BOUNDARIES {boundary_initializer}",
        f"#define SPMV_ABS_TOL_BITS 0x{float_word(abs_tol):08x}u",
        f"#define SPMV_REL_TOL_BITS 0x{float_word(rel_tol):08x}u",
        f"#define SPMV_EXPECTED_DIGEST 0x{expected_digest:016x}ULL",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    # Host-only operation counts (generated/ops.h is included by host.cpp only).  The expanded
    # nnz is not recoverable on the device: group_bounds records only the maximum nnz of each
    # 32-row group, and a real matrix entry may itself be 0.0f.
    ops = [
        "#pragma once",
        f"#define SPMV_EXPANDED_NNZ {sum(jds.row_nnz)}u",
        f"#define SPMV_STORED_NNZ {dataset.stored_nnz}u",
        f"#define SPMV_JDS_PADDED_ENTRIES {len(jds.data)}u",
    ]
    (GENERATED / "ops.h").write_text("\n".join(ops) + "\n")
    asm = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl spmv_jds_data', 'spmv_jds_data:',
        '.incbin "generated/data.bin"',
        '.balign 64', '.globl spmv_jds_indices', 'spmv_jds_indices:',
        '.incbin "generated/indices.bin"',
        '.balign 64', '.globl spmv_jds_row_to_jds', 'spmv_jds_row_to_jds:',
        '.incbin "generated/row_to_jds.bin"',
        '.balign 64', '.globl spmv_jds_x', 'spmv_jds_x:',
        '.incbin "generated/x.bin"',
        '.balign 64', '.globl spmv_jds_ptr', 'spmv_jds_ptr:',
        '.incbin "generated/jds_ptr.bin"',
        '.balign 64', '.globl spmv_jds_group_bounds', 'spmv_jds_group_bounds:',
        '.incbin "generated/group_bounds.bin"',
        '.balign 64', '.globl spmv_jds_expected', 'spmv_jds_expected:',
        '.incbin "generated/expected.bin"',
        '.section .bss,"aw",@nobits', '.balign 64',
        '.globl spmv_jds_guard_before', 'spmv_jds_guard_before:', '.zero 64',
        '.globl spmv_jds_output', 'spmv_jds_output:', f'.zero {jds.dimension * 4}',
        '.balign 64',
        '.globl spmv_jds_guard_after', 'spmv_jds_guard_after:', '.zero 64',
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"dimension": jds.dimension, "sms": sms, "expanded_nnz": sum(jds.row_nnz),
            "boundaries": boundaries, "ownership": ownership, "work": work,
            "loop_work": loop_work, "expected_digest": expected_digest,
            "upstream_validation": upstream_validation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture-rows", type=int, default=257)
    parser.add_argument("--fixture-seed", type=int, default=7)
    parser.add_argument("--matrix", type=Path, help="real symmetric MatrixMarket matrix")
    parser.add_argument("--vector", type=Path, help="raw float32 input vector")
    parser.add_argument("--gold", type=Path, help="Parboil gold output (count + float32)")
    parser.add_argument("--dataset-name", default="imported")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--block-cyclic-rows", type=int, default=0,
                        help="deal out chunks of this many output rows round-robin "
                             "(a multiple of 16, at least one threadblock)")
    args = parser.parse_args()
    supplied = [args.matrix is not None, args.vector is not None, args.gold is not None]
    if any(supplied) and not all(supplied):
        parser.error("--matrix, --vector, and --gold must be supplied together")
    if args.matrix is not None:
        dataset = imported_dataset(args.matrix, args.vector, args.gold, args.dataset_name)
    else:
        dataset = fixture_dataset(args.fixture_rows, args.fixture_seed)
    case = generate(dataset, preset=args.preset, warps_per_core=args.warps_per_core,
                    block_cyclic_rows=args.block_cyclic_rows)
    print(f"spmv_jds {dataset.name}: {case['dimension']} rows, {case['expanded_nnz']} nonzeros, "
          f"{case['sms']} cluster(s), nonzeros per cluster {case['work']}")


if __name__ == "__main__":
    main()
