#!/usr/bin/env python3
"""Skew the array bases in a generated data.S so they stop sharing cache sets.

The generators emit arrays back to back, 64-byte aligned.  When an array's size
is a multiple of the L0d aliasing stride -- and a power-of-two size usually is --
the next array starts in the *same L0d set* as the one before it.  The L0d is
16 KiB **direct-mapped** (256 sets x 1 way x 64 B), so two such arrays evict each
other on every access: a kernel reading a[i] and b[i] in one loop misses L0d on
every element instead of once per 16, and the misses serialise behind one
primary miss per set.  That is invisible to unrolling, which is why adding ILP
to such a kernel buys nothing at all.

The fix is to push array k forward by k*skew bytes, so no two arrays share a set
index.  Guard bands are deliberately left adjacent to the array they guard --
padding between a guard and its array would stop it detecting an overrun.

Usage:  apply_data_skew.py <data.S> <skew-bytes>
Idempotent: a file already carrying the marker is left untouched.
"""
import pathlib, re, sys

MARKER = "# data-skew applied:"
GUARD = re.compile(r"guard", re.IGNORECASE)
GLOBL = re.compile(r"^\s*\.globl\s+(\S+)\s*$")

def apply(path: pathlib.Path, skew: int) -> int:
    if skew < 0 or skew % 64:
        raise SystemExit("skew must be a nonnegative multiple of 64")
    text = path.read_text()
    if MARKER in text:
        return 0
    if skew == 0:
        return 0
    out, k, prev_guard, moved = [], 0, False, 0
    for line in text.splitlines():
        m = GLOBL.match(line)
        if m:
            name = m.group(1)
            is_guard = bool(GUARD.search(name))
            # Skew only real arrays, and never break guard/array adjacency.
            if not is_guard and not prev_guard:
                if k:
                    out += [f".zero {k * skew}", ".balign 64"]
                    moved += 1
                k += 1
            prev_guard = is_guard
        out.append(line)
    path.write_text(f"{MARKER} {skew} bytes/array\n" + "\n".join(out) + "\n")
    return moved

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    n = apply(pathlib.Path(sys.argv[1]), int(sys.argv[2]))
    print(f"skewed {n} array(s) in {sys.argv[1]}")
