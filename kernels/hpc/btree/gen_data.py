#!/usr/bin/env python3
"""Generate data for the B+Tree kernel (point and inclusive-range lookups).

Reproduces the Vortex OpenCL btree test (vortexgpgpu/vortex tests/opencl/btree, from Rodinia),
revision b447578d9f3bb116d658c614cf3407153f0536da: an order-16 B+Tree over sorted even keys
0, 2, 4, ... with record payload key + 100000, queried by one srand(23)/rand() stream
(kernels/hpc/glibc_rand.py, identical to glibc's).

  point:  out = record[k]       if key k is present, else -1
  range:  out = (start, length) of the exact-endpoint inclusive range [k0, k1], else (-1, 0)

Profiles: canary (the reference default: 256 keys, 32 point and 16 range queries, span 8) and
performance (1 Mi keys, 256 Ki point and 128 Ki range queries, span 1024); --keys etc. override.
Expected results come from Python bisect_left, which never walks the tree; generation also walks
the flattened tree like the device does and fails if the two disagree.  Output records are 16
bytes, four per 64-byte line, and each cluster owns whole lines.

Writes data.S and generated/{config.h,nodes.bin,records.bin,point_queries.bin,range_queries.bin,
point_expected.bin,range_expected.bin}.  Deterministic.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
import struct
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)
from glibc_rand import GlibcRand  # noqa: E402

GENERATED = ROOT / "generated"

ORDER = 16
LEAF_CAPACITY = ORDER - 1
PAYLOAD_BASE = 100_000
REFERENCE_SEED = 23
DEFAULT_KEYS = 256
DEFAULT_POINT_QUERIES = 32
DEFAULT_RANGE_QUERIES = 16
DEFAULT_RANGE_SPAN = 8
PERFORMANCE_KEYS = 1_048_576
PERFORMANCE_POINT_QUERIES = 262_144
PERFORMANCE_RANGE_QUERIES = 131_072
PERFORMANCE_RANGE_SPAN = 1_024
OUTPUT_RECORD_BYTES = 16
CACHE_LINE_BYTES = 64
OUTPUT_RECORDS_PER_LINE = CACHE_LINE_BYTES // OUTPUT_RECORD_BYTES
POINT_TAG = 0xB7010000
RANGE_TAG = 0xB7020000
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
NODE_STRUCT = struct.Struct("<i17i17iII")


@dataclass
class TmpNode:
    is_leaf: bool
    min_key: int
    keys: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)
    recids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class WireNode:
    location: int
    indices: tuple[int, ...]
    keys: tuple[int, ...]
    is_leaf: int
    num_keys: int

    def pack(self) -> bytes:
        if len(self.indices) != ORDER + 1 or len(self.keys) != ORDER + 1:
            raise ValueError("wire node arrays must have ORDER+1 entries")
        return NODE_STRUCT.pack(
            self.location, *self.indices, *self.keys,
            self.is_leaf, self.num_keys,
        )


def fnv64(words) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ (int(word) & MASK32)) * FNV_PRIME) & MASK64
    return value


def write_i32(path: Path, values) -> None:
    values = list(values)
    path.write_bytes(struct.pack(f"<{len(values)}i", *values))


def fixture_keys(count: int) -> tuple[list[int], list[int]]:
    keys = [2 * index for index in range(count)]
    records = [key + PAYLOAD_BASE for key in keys]
    return keys, records


def fixture_queries(key_count: int, point_count: int, range_count: int,
                    range_span: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Reproduce the reference host's single srand(23)/rand() stream exactly."""
    rng = GlibcRand(REFERENCE_SEED)
    points = [rng.rand() % (2 * key_count) for _ in range(point_count)]
    ranges = []
    for _ in range(range_count):
        start_rank = rng.rand() % key_count
        end_rank = min(key_count - 1,
                       start_rank + (rng.rand() % range_span))
        ranges.append((2 * start_rank, 2 * end_rank))
    return points, ranges


def build_tree(keys: list[int]) -> tuple[list[TmpNode], int]:
    if not keys or any(lhs >= rhs for lhs, rhs in zip(keys, keys[1:])):
        raise ValueError("keys must be nonempty, sorted, and unique")
    pool: list[TmpNode] = []
    level: list[int] = []
    for begin in range(0, len(keys), LEAF_CAPACITY):
        leaf_keys = keys[begin:begin + LEAF_CAPACITY]
        pool.append(TmpNode(
            is_leaf=True, min_key=leaf_keys[0], keys=leaf_keys,
            recids=list(range(begin, begin + len(leaf_keys))),
        ))
        level.append(len(pool) - 1)
    while len(level) > 1:
        next_level = []
        for begin in range(0, len(level), ORDER):
            children = level[begin:begin + ORDER]
            separators = [pool[child].min_key for child in children[1:]]
            pool.append(TmpNode(
                is_leaf=False, min_key=pool[children[0]].min_key,
                keys=separators, children=children,
            ))
            next_level.append(len(pool) - 1)
        level = next_level
    return pool, level[0]


def tree_height(pool: list[TmpNode], root: int) -> int:
    height = 0
    node = root
    while not pool[node].is_leaf:
        node = pool[node].children[0]
        height += 1
    return height


def flatten_tree(pool: list[TmpNode], root: int) -> list[WireNode]:
    bfs = []
    queue = [root]
    for node in queue:
        bfs.append(node)
        queue.extend(pool[node].children)
    bfs_index = {node: index for index, node in enumerate(bfs)}
    output = []
    for node_index in bfs:
        node = pool[node_index]
        indices = [0] * (ORDER + 1)
        wire_keys = [INT32_MAX] * (ORDER + 1)
        wire_keys[0] = INT32_MIN
        if node.is_leaf:
            for slot, (key, record) in enumerate(
                    zip(node.keys, node.recids), start=1):
                wire_keys[slot] = key
                indices[slot] = record
            num_keys = len(node.keys) + 2
        else:
            for slot, key in enumerate(node.keys, start=1):
                wire_keys[slot] = key
            for slot, child in enumerate(node.children):
                indices[slot] = bfs_index[child]
            num_keys = len(node.keys) + 2
        output.append(WireNode(
            location=bfs_index[node_index], indices=tuple(indices),
            keys=tuple(wire_keys), is_leaf=int(node.is_leaf),
            num_keys=num_keys,
        ))
    return output


def point_oracle(keys: list[int], records: list[int], query: int) -> int:
    """Independent sorted-array lower_bound oracle; it never walks the tree."""
    index = bisect_left(keys, query)
    return records[index] if index < len(keys) and keys[index] == query else -1


def range_oracle(keys: list[int], start: int, end: int) -> tuple[int, int]:
    """Inclusive exact-key range result using two independent lower_bounds."""
    start_index = bisect_left(keys, start)
    end_index = bisect_left(keys, end)
    if (start_index == len(keys) or keys[start_index] != start or
            end_index == len(keys) or keys[end_index] != end or
            end_index < start_index):
        return -1, 0
    return start_index, end_index - start_index + 1


def descend(nodes: list[WireNode], height: int, query: int) -> int:
    node_index = 0
    for _ in range(height):
        node = nodes[node_index]
        next_index = node_index
        for slot in range(ORDER):
            if node.keys[slot] <= query < node.keys[slot + 1]:
                candidate = node.indices[slot]
                if 0 <= candidate < len(nodes):
                    next_index = candidate
                break
        node_index = next_index
    return node_index


def model_record_index(nodes: list[WireNode], height: int,
                       query: int) -> int:
    leaf = nodes[descend(nodes, height, query)]
    for slot in range(ORDER):
        if leaf.keys[slot] == query:
            return leaf.indices[slot]
    return -1


def model_point(nodes: list[WireNode], records: list[int], height: int,
                query: int) -> int:
    record = model_record_index(nodes, height, query)
    return records[record] if 0 <= record < len(records) else -1


def partition_boundaries(total: int, sms: int,
                         granule: int = OUTPUT_RECORDS_PER_LINE) -> list[int]:
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if total <= 0 or granule <= 0:
        raise ValueError("partition sizes must be positive")
    chunks = (total + granule - 1) // granule
    base, extra = divmod(chunks, sms)
    boundaries = [0]
    cursor = 0
    for sm in range(sms):
        cursor += base + int(sm < extra)
        boundaries.append(min(total, cursor * granule))
    return boundaries


def ownership(total: int, sms: int) -> tuple[list[int], list[int]]:
    boundaries = partition_boundaries(total, sms)
    owners = [-1] * total
    visits = [0] * total
    for sm, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        for index in range(begin, end):
            owners[index] = sm
            visits[index] += 1
    if visits != [1] * total:
        raise ValueError("partition does not own every output exactly once")
    for line in range((total + OUTPUT_RECORDS_PER_LINE - 1) //
                      OUTPUT_RECORDS_PER_LINE):
        begin = line * OUTPUT_RECORDS_PER_LINE
        end = min(total, begin + OUTPUT_RECORDS_PER_LINE)
        if len(set(owners[begin:end])) != 1:
            raise ValueError("partition splits an output cache line")
    return owners, boundaries


def output_records(point_expected: list[int], range_expected: list[tuple[int, int]],
                   sms: int) -> tuple[list[tuple[int, int, int, int]],
                                      list[tuple[int, int, int, int]],
                                      dict]:
    point_owners, point_boundaries = ownership(len(point_expected), sms)
    range_owners, range_boundaries = ownership(len(range_expected), sms)
    points = [
        (value, index, point_owners[index], POINT_TAG ^ index)
        for index, value in enumerate(point_expected)
    ]
    ranges = [
        (start, length, range_owners[index], RANGE_TAG ^ index)
        for index, (start, length) in enumerate(range_expected)
    ]
    return points, ranges, {
        "point_boundaries": point_boundaries,
        "range_boundaries": range_boundaries,
        "point_owners": point_owners,
        "range_owners": range_owners,
    }


def validate_parameters(key_count: int, point_count: int, range_count: int,
                        range_span: int, sms: int,
                        warps_per_core: int) -> None:
    if key_count < 2 or key_count > 2_000_000:
        raise ValueError("keys must be between 2 and 2000000")
    if 2 * (key_count - 1) > INT32_MAX - PAYLOAD_BASE:
        raise ValueError("keys and payloads must fit int32_t")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    for name, count in (("point_queries", point_count),
                        ("range_queries", range_count)):
        if count < sms * OUTPUT_RECORDS_PER_LINE:
            raise ValueError(f"{name} needs at least one cache line per SM")
        if count % OUTPUT_RECORDS_PER_LINE:
            raise ValueError(f"{name} must be a multiple of four records")
    if range_span < 1:
        raise ValueError("range_span must be positive")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")


def profile_parameters(profile: str) -> tuple[int, int, int, int]:
    if profile == "canary":
        return (DEFAULT_KEYS, DEFAULT_POINT_QUERIES,
                DEFAULT_RANGE_QUERIES, DEFAULT_RANGE_SPAN)
    if profile == "performance":
        return (PERFORMANCE_KEYS, PERFORMANCE_POINT_QUERIES,
                PERFORMANCE_RANGE_QUERIES, PERFORMANCE_RANGE_SPAN)
    raise ValueError(f"unknown workload profile: {profile}")


def generate(key_count: int, point_count: int, range_count: int,
             range_span: int, *, preset: str = hpc_presets.DEFAULT_PRESET,
             warps_per_core: int = 8) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    validate_parameters(key_count, point_count, range_count, range_span,
                        sms, warps_per_core)
    keys, records = fixture_keys(key_count)
    point_queries, range_queries = fixture_queries(
        key_count, point_count, range_count, range_span)
    pool, root = build_tree(keys)
    height = tree_height(pool, root)
    nodes = flatten_tree(pool, root)
    data_bytes = (
        len(nodes) * NODE_STRUCT.size + len(records) * 4
        + point_count * 4 + range_count * 8
        + point_count * 4 + range_count * 8
        + point_count * OUTPUT_RECORD_BYTES
        + range_count * OUTPUT_RECORD_BYTES + 3 * CACHE_LINE_BYTES
    )
    if data_bytes + 0x00200000 > 0x70000000:
        raise ValueError("B+Tree arrays exceed the GPU DRAM address window")
    point_expected = [point_oracle(keys, records, query)
                      for query in point_queries]
    range_expected = [range_oracle(keys, start, end)
                      for start, end in range_queries]

    model_points = [model_point(nodes, records, height, query)
                    for query in point_queries]
    model_ranges = []
    for start, end in range_queries:
        begin = model_record_index(nodes, height, start)
        finish = model_record_index(nodes, height, end)
        model_ranges.append((begin, finish - begin + 1
                             if begin >= 0 and finish >= begin else 0))
    if model_points != point_expected or model_ranges != range_expected:
        raise ValueError("flattened-tree model does not match lower_bound oracle")

    point_records, range_records, partition = output_records(
        point_expected, range_expected, sms)
    point_words = [word for record in point_records for word in record]
    range_words = [word for record in range_records for word in record]

    GENERATED.mkdir(exist_ok=True)
    (GENERATED / "nodes.bin").write_bytes(b"".join(node.pack() for node in nodes))
    write_i32(GENERATED / "records.bin", records)
    write_i32(GENERATED / "point_queries.bin", point_queries)
    write_i32(GENERATED / "range_queries.bin",
              (word for pair in range_queries for word in pair))
    write_i32(GENERATED / "point_expected.bin", point_expected)
    write_i32(GENERATED / "range_expected.bin",
              (word for pair in range_expected for word in pair))

    point_digest = fnv64(point_words)
    range_digest = fnv64(range_words)
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define BTREE_ORDER {ORDER}u",
        f"#define BTREE_HEIGHT {height}u",
        f"#define BTREE_NODE_COUNT {len(nodes)}u",
        f"#define BTREE_RECORD_COUNT {len(records)}u",
        f"#define BTREE_POINT_QUERY_COUNT {len(point_queries)}u",
        f"#define BTREE_RANGE_QUERY_COUNT {len(range_queries)}u",
        f"#define BTREE_OUTPUT_RECORDS_PER_LINE {OUTPUT_RECORDS_PER_LINE}u",
        f"#define BTREE_POINT_TAG 0x{POINT_TAG:08x}u",
        f"#define BTREE_RANGE_TAG 0x{RANGE_TAG:08x}u",
        f"#define BTREE_POINT_OUTPUT_DIGEST 0x{point_digest:016x}ULL",
        f"#define BTREE_RANGE_OUTPUT_DIGEST 0x{range_digest:016x}ULL",
    ]
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    assembly = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl btree_nodes', 'btree_nodes:',
        '.incbin "generated/nodes.bin"',
        '.balign 64', '.globl btree_records', 'btree_records:',
        '.incbin "generated/records.bin"',
        '.balign 64', '.globl btree_point_queries', 'btree_point_queries:',
        '.incbin "generated/point_queries.bin"',
        '.balign 64', '.globl btree_range_queries', 'btree_range_queries:',
        '.incbin "generated/range_queries.bin"',
        '.balign 64', '.globl btree_point_expected', 'btree_point_expected:',
        '.incbin "generated/point_expected.bin"',
        '.balign 64', '.globl btree_range_expected', 'btree_range_expected:',
        '.incbin "generated/range_expected.bin"',
        # The guards are initialized in the image as well as by host.cpp, so a
        # device-only run (e.g. on cyclotron, without the RV64 host) can check them too.
        '.balign 64', '.globl btree_guard_before', 'btree_guard_before:',
        *(f'.long 0x{(0xB7EE0000 ^ index):08x}' for index in range(16)),
        '.globl btree_point_outputs', 'btree_point_outputs:',
        f'.zero {len(point_queries) * OUTPUT_RECORD_BYTES}',
        '.balign 64', '.globl btree_guard_middle', 'btree_guard_middle:',
        *(f'.long 0x{(0xB7DD0000 ^ index):08x}' for index in range(16)),
        '.globl btree_range_outputs', 'btree_range_outputs:',
        f'.zero {len(range_queries) * OUTPUT_RECORD_BYTES}',
        '.balign 64', '.globl btree_guard_after', 'btree_guard_after:',
        *(f'.long 0x{(0xB7AA0000 ^ index):08x}' for index in range(16)),
    ]
    (ROOT / "data.S").write_text("\n".join(assembly) + "\n")
    return {"sms": sms, "nodes": len(nodes), "height": height,
            "partition": partition}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=("canary", "performance"),
                        default="canary")
    parser.add_argument("--keys", type=int)
    parser.add_argument("--point-queries", type=int)
    parser.add_argument("--range-queries", type=int)
    parser.add_argument("--range-span", type=int)
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8),
                        default=8)
    args = parser.parse_args()
    defaults = profile_parameters(args.profile)
    key_count = args.keys if args.keys is not None else defaults[0]
    point_count = (args.point_queries if args.point_queries is not None
                   else defaults[1])
    range_count = (args.range_queries if args.range_queries is not None
                   else defaults[2])
    range_span = (args.range_span if args.range_span is not None
                  else defaults[3])
    case = generate(key_count, point_count, range_count, range_span,
                    preset=args.preset, warps_per_core=args.warps_per_core)
    print(f"btree: {key_count} keys, {case['nodes']} nodes, height {case['height']}, "
          f"{point_count} point / {range_count} range queries, {case['sms']} cluster(s)")


if __name__ == "__main__":
    main()
