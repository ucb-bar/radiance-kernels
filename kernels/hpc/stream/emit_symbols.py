#!/usr/bin/env python3
"""Linked addresses of the STREAM output and guards for the RV64 checker.

The output array depends on the operation: Copy and Add write c, Scale writes b, Triad writes a.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpc_symbols import config_value, emit  # noqa: E402  (kernels/hpc)

OUTPUT = ("stream_c", "stream_b", "stream_c", "stream_a")[config_value("STREAM_KIND")]

emit("stream_", {
    "STREAM_OUTPUT_ADDR": OUTPUT,
    "STREAM_GUARD_BEFORE_ADDR": "stream_guard_before",
    "STREAM_GUARD_AFTER_ADDR": "stream_guard_after",
})
