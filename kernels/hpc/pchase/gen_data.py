#!/usr/bin/env python3
"""Generate a random single-cycle pointer chase of a chosen footprint.

Each node occupies one full, 64-byte-aligned line, and the nodes form ONE random cycle covering
all of them, so the chase is a dependent load chain on a single lane:

  * one outstanding miss at a time -- it measures latency, not bandwidth;
  * the order is random, so a next-line or stride prefetcher cannot predict it;
  * sweeping the footprint walks the chase through each level of the memory hierarchy.

--nodes (or PC_NODES from the Makefile) sets the node count; the footprint is nodes * 64 bytes.
ITERS, the timed warm hop count, is the same for every footprint so cycles per hop compare
directly; it is a power of two at least as large as the biggest node count, so the chase always
lands back on node 0.

Writes generated/nodes.h (the node array, included by kernel.cpp) and generated/iters.h.
Deterministic: the permutation comes from random.Random(SEED).
"""
import argparse
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINE = 64
ITERS = 65536          # constant across all footprints (16..65536 nodes divide it)
UNROLL = 16
PAYLOAD = 0x13579BDF
SEED = 20261111


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", type=int, default=int(os.environ.get("PC_NODES", "64")),
                        help="node count, a power of two >= 16 (footprint = nodes * 64 B)")
    nodes = parser.parse_args().nodes
    if nodes < UNROLL or (nodes & (nodes - 1)) != 0:
        raise SystemExit(f"nodes must be a power of two >= {UNROLL}, got {nodes}")
    if ITERS % nodes != 0 or ITERS % UNROLL != 0:
        raise SystemExit(f"ITERS={ITERS} must be a multiple of nodes={nodes} and UNROLL={UNROLL}")

    # One single cycle through every node, in random order.
    order = list(range(nodes))
    random.Random(SEED).shuffle(order)
    succ = [0] * nodes
    for i, n in enumerate(order):
        succ[n] = order[(i + 1) % nodes]

    # Self-check: a single cycle (back on node 0 after exactly `nodes` hops, never before).
    i = 0
    for k in range(1, nodes + 1):
        i = succ[i]
        assert (i == 0) == (k == nodes), "permutation is not a single cycle"

    rows = ",\n".join(
        f"  {{ &pointerchase_nodes[{succ[i]}], 0x{PAYLOAD:08x}, {{}} }}"
        for i in range(nodes)
    )
    (ROOT / "generated").mkdir(exist_ok=True)
    (ROOT / "generated" / "nodes.h").write_text(
        f"__global PointerChaseNode pointerchase_nodes[{nodes}] = {{\n{rows}\n}};\n"
    )
    (ROOT / "generated" / "iters.h").write_text(
        f"#pragma once\n#define POINTERCHASE_ITERS {ITERS}u\n"
        f"#define POINTERCHASE_NODES {nodes}u\n"
        f"#define POINTERCHASE_FOOTPRINT_BYTES {nodes * LINE}u\n"
        f"#define POINTERCHASE_SEED {SEED}u\n"
    )
    print(f"nodes={nodes} footprint={nodes * LINE} B ({nodes * LINE / 1024:g} KiB) iters={ITERS}")


if __name__ == "__main__":
    main()
