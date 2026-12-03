#!/usr/bin/env python3
"""Linked addresses of the Spatter arrays for the RV64 checker.

Which arrays are the output and the source depends on the operation (SPATTER_KIND): Gather and
MultiGather (0, 3) read sparse and write dense, Scatter and MultiScatter (1, 4) the reverse, and
GS (2) gathers from sparse_gather into sparse_scatter.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpc_symbols import config_value, emit  # noqa: E402  (kernels/hpc)

KIND = config_value("SPATTER_KIND")
OUTPUT = "spatter_dense" if KIND in (0, 3) else ("spatter_sparse_scatter" if KIND == 2 else "spatter_sparse")
SOURCE = "spatter_sparse" if KIND in (0, 3) else ("spatter_sparse_gather" if KIND == 2 else "spatter_dense")

emit("spatter_", {
    "SPATTER_OUTPUT_ADDR": OUTPUT,
    "SPATTER_SOURCE_ADDR": SOURCE,
    "SPATTER_PATTERN_ADDR": "spatter_pattern",
    "SPATTER_GUARD_BEFORE_ADDR": "spatter_guard_before",
    "SPATTER_GUARD_AFTER_ADDR": "spatter_guard_after",
})
