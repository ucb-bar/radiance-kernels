"""Named hardware presets for the HPC kernels.

The same table as ``presets.mk``, for the data generators.  A preset fixes
the cluster count and the L1 coherence mode together, because both are
properties of the bitstream rather than choices a kernel makes.

A kernel's ``gen_data.py`` resolves ``--preset`` here to learn how many
clusters to partition the data for; the build defines themselves are applied
by ``hpc.mk``, so the generated ``config.h`` carries only the shape of the
data.

Keep this in step with ``presets.mk`` and ``hpc.mk``: ``test_hpc_presets.py``
fails if they drift.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    clusters: int
    #: Cluster L1 banks when the L1 is incoherent; 0 means coherent, no flush.
    l1_banks: int
    #: What the memory system is.  Not a device define.
    memory_model: str
    note: str


#: The end-of-kernel protocol hpc.mk builds with (lib/include/nightly/README.md):
#: END is published after every warp is fenced, one at a time, and L0d and L1
#: are drained; the device then spins until the host resets it.
DRAIN = {
    "NIGHTLY_ROBUST_GMEM_END": 1,
    "NIGHTLY_ROBUST_SPIN_UNTIL_RESET": 1,
    "NIGHTLY_ROBUST_SERIAL_FENCE": 1,
    "NIGHTLY_ROBUST_POST_SPIN": 20000,
}

PRESETS = {
    p.name: p
    for p in (
        Preset("1sm_pipe", 1, 0, "latency-pipe",
               "30-cycle fixed return, no DRAM model"),
        Preset("2sm_pipe", 2, 0, "latency-pipe",
               "30-cycle fixed return, no DRAM model"),
        Preset("4sm_pipe", 4, 0, "latency-pipe",
               "30-cycle fixed return, no DRAM model"),
        Preset("2sm_ddr3", 2, 0, "DDR3", "first-generation DDR3 timing"),
        Preset("2sm_hbm", 2, 0, "HBM2", "first-generation HBM2 timing"),
        Preset("2sm_ddr3_v2", 2, 0, "DDR3_v2", "DDR3 QuadRank"),
        Preset("2sm_hbm_v2", 2, 0, "HBM2_v2", "HBM2 QuadChannel"),
        Preset("2sm_ddr3_v3", 2, 4, "DDR3_v3",
               "64-byte transactions, incoherent 4-bank cluster L1"),
        Preset("2sm_hbm_v3", 2, 4, "HBM2_v3",
               "64-byte transactions, incoherent 4-bank cluster L1"),
        Preset("2sm_hbm_v3_deepmem", 2, 4, "HBM2_v3_deepmem",
               "as 2sm_hbm_v3 for the build -- same 64-byte hash granule over "
               "4 slices, same incoherent 4-bank L1 -- but 32 bytes per memory "
               "beat instead of 8, so the GPU-side roof is 128 B/cycle rather "
               "than 32"),
    )
}

DEFAULT_PRESET = "2sm_ddr3_v2"

#: Cluster counts only ever vary on the latency-pipe bitstreams, so an SM
#: scaling sweep and a real-DRAM timing arm cannot be crossed.  Anything that
#: reads an SM axis as a real-memory result is reading it wrong.
SM_SCALING_PRESETS = ("1sm_pipe", "2sm_pipe", "4sm_pipe")


def resolve(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(
            f"unknown preset {name!r}; choose one of {', '.join(PRESETS)}"
        ) from None
