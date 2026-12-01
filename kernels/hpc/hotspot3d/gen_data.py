#!/usr/bin/env python3
"""Generate data for the Hotspot3D kernel (Rodinia hotspot3D, hotspotOpt1).

Reproduces the Vortex OpenCL hotspot3D test (vortexgpgpu/vortex tests/opencl/hotspot3D, from
Rodinia), revision b447578d9f3bb116d658c614cf3407153f0536da: a 7-point thermal stencil on an
nx x ny x nz grid with clamped boundaries, float32, one GPU launch per iteration:

  t'[c] = cc*t[c] + cw*t[w] + ce*t[e] + cs*t[s] + cn*t[n] + cb*t[b] + ct*t[t]
          + step_div_cap*p[c] + ct*ambient

with the reference's coefficients (computed in the same mix of float and double as its C
source) and inputs from srand(7)/rand() (kernels/hpc/glibc_rand.py, bit-identical to glibc).
Profiles: canary 16x16x4 x2, meaningful 64x64x8 x4, bench 256x256x8 x2.  An independent binary32
oracle computes every state; each cluster owns whole 16-column (64-byte) lines of the xy plane.

Writes data.S and generated/{config.h,power.bin,initial.bin,expected.bin,model_inputs.bin}
(model_inputs: the oracle's input state of every iteration).  Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
from pathlib import Path
import struct
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)
from glibc_rand import GlibcRand  # noqa: E402

GENERATED = ROOT / "generated"
PROFILES = {
    "canary": {"nx": 16, "ny": 16, "nz": 4, "iterations": 2},
    "meaningful": {"nx": 64, "ny": 64, "nz": 8, "iterations": 4},
    # The DRAM-resident size (HPC_SIZE=bench): power/initial/output/scratch are
    # 2 MiB each, 8 MiB touched per sweep.  "meaningful" (32768 cells) fits in
    # the caches.  Two iterations: the oracle is pure Python, and each one costs
    # another full sweep and another 2 MiB of model_inputs.
    "bench": {"nx": 256, "ny": 256, "nz": 8, "iterations": 2},
}
MAX_PD = 3.0e6
PRECISION = 0.001
SPEC_HEAT_SI = 1.75e6
K_SI = 100
FACTOR_CHIP = 0.5
T_CHIP = 0.0005
CHIP_HEIGHT = 0.016
CHIP_WIDTH = 0.016
AMBIENT = 80.0
REFERENCE_SEED = 7
RAND_MAX = 2147483647
COLUMNS_PER_LINE = 16
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1
GUARDS = {
    "before": 0x483D0000,
    "middle_a": 0x483D1000,
    "middle_b": 0x483D2000,
    "after": 0x483D3000,
}
OUTPUT_POISON = 0x7FC00048
OWNER_POISON = 0xFFFFFFFF
MODEL_STAGE_FLAG = 0x80000000


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fmul(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) * f32(rhs))


def fadd(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) + f32(rhs))


def fnv64(words) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ (int(word) & 0xFFFFFFFF)) * FNV_PRIME) & MASK64
    return value


def write_f32(path: Path, values: list[float]) -> None:
    data = array("f", values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


def coefficients(nx: int, ny: int, nz: int) -> dict[str, float]:
    # Match the source's effective C types: FACTOR_CHIP, SPEC_HEAT_SI,
    # MAX_PD, and PRECISION are unsuffixed (double), while geometry and the
    # remaining stencil arithmetic are binary32.
    dx = f32(f32(CHIP_HEIGHT) / nx)
    dy = f32(f32(CHIP_WIDTH) / ny)
    dz = f32(f32(T_CHIP) / nz)
    cap = f32(FACTOR_CHIP * SPEC_HEAT_SI * f32(T_CHIP) * dx * dy)
    rx_den = fmul(fmul(fmul(f32(2.0), f32(K_SI)), f32(T_CHIP)), dx)
    rx = f32(dy / rx_den)
    ry_den = fmul(fmul(fmul(f32(2.0), f32(K_SI)), f32(T_CHIP)), dy)
    ry = f32(dx / ry_den)
    rz_den = fmul(fmul(f32(K_SI), dx), dy)
    rz = f32(dz / rz_den)
    max_slope = f32(MAX_PD / (FACTOR_CHIP * f32(T_CHIP) * SPEC_HEAT_SI))
    dt = f32(PRECISION / max_slope)
    step_div_cap = f32(dt / cap)
    ce = f32(step_div_cap / rx)
    cw = ce
    cn = f32(step_div_cap / ry)
    cs = cn
    ct = f32(step_div_cap / rz)
    cb = ct
    cc = f32(f32(1.0) - fadd(fadd(fmul(f32(2.0), ce),
                                       fmul(f32(2.0), cn)),
                                  fmul(f32(3.0), ct)))
    return {"step_div_cap": step_div_cap, "ce": ce, "cw": cw,
            "cn": cn, "cs": cs, "ct": ct, "cb": cb, "cc": cc}


def reference_inputs(elements: int) -> tuple[list[float], list[float]]:
    rng = GlibcRand(REFERENCE_SEED)
    temperature: list[float] = []
    power: list[float] = []
    for _ in range(elements):
        temp_fraction = f32((rng.rand() % 25000) / f32(1000.0))
        temperature.append(fadd(f32(300.0), temp_fraction))
        power.append(f32((rng.rand() % 1000) / f32(1000.0)))
    return power, temperature


def reference_states(power: list[float], initial: list[float], nx: int,
                     ny: int, nz: int, iterations: int,
                     coeff: dict[str, float]) -> list[list[float]]:
    """All full-field oracle states; deliberately does not z-sweep/reuse."""
    plane = nx * ny
    source = list(initial)
    states = [source]
    for _ in range(iterations):
        target = [f32(0.0)] * len(source)
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    center = x + y * nx + z * plane
                    west = center if x == 0 else center - 1
                    east = center if x + 1 == nx else center + 1
                    north = center if y == 0 else center - nx
                    south = center if y + 1 == ny else center + nx
                    bottom = center if z == 0 else center - plane
                    top = center if z + 1 == nz else center + plane
                    value = fmul(coeff["cc"], source[center])
                    value = fadd(value, fmul(coeff["cw"], source[west]))
                    value = fadd(value, fmul(coeff["ce"], source[east]))
                    value = fadd(value, fmul(coeff["cs"], source[south]))
                    value = fadd(value, fmul(coeff["cn"], source[north]))
                    value = fadd(value, fmul(coeff["cb"], source[bottom]))
                    value = fadd(value, fmul(coeff["ct"], source[top]))
                    value = fadd(
                        value, fmul(coeff["step_div_cap"], power[center]))
                    value = fadd(value, fmul(coeff["ct"], f32(AMBIENT)))
                    target[center] = value
        source = target
        states.append(source)
    return states


def reference_output(power: list[float], initial: list[float], nx: int,
                     ny: int, nz: int, iterations: int,
                     coeff: dict[str, float]) -> list[float]:
    return reference_states(
        power, initial, nx, ny, nz, iterations, coeff)[-1]


def partition_boundaries(columns: int, sms: int) -> list[int]:
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if columns <= 0 or columns % COLUMNS_PER_LINE:
        raise ValueError("column count must be a positive multiple of 16")
    chunks = columns // COLUMNS_PER_LINE
    base, extra = divmod(chunks, sms)
    boundaries = [0]
    cursor = 0
    for sm in range(sms):
        cursor += base + int(sm < extra)
        boundaries.append(cursor * COLUMNS_PER_LINE)
    return boundaries


def ownership(columns: int, sms: int) -> tuple[list[int], list[int]]:
    boundaries = partition_boundaries(columns, sms)
    owners = [-1] * columns
    visits = [0] * columns
    for sm, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        for column in range(begin, end):
            owners[column] = sm
            visits[column] += 1
    if visits != [1] * columns:
        raise ValueError("partition does not own each column exactly once")
    for begin in range(0, columns, COLUMNS_PER_LINE):
        if len(set(owners[begin:begin + COLUMNS_PER_LINE])) != 1:
            raise ValueError("partition splits an output cache line")
    return owners, boundaries


def generate(profile: str, preset: str, *, warps_per_core: int = 8) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    dims = PROFILES[profile]
    nx, ny, nz = dims["nx"], dims["ny"], dims["nz"]
    iterations = dims["iterations"]
    columns = nx * ny
    elements = columns * nz
    if elements * 5 * 4 + columns * 4 + 0x200000 > 0x70000000:
        raise ValueError("Hotspot3D arrays exceed the GPU DRAM address window")
    owners, boundaries = ownership(columns, sms)
    coeff = coefficients(nx, ny, nz)
    power, initial = reference_inputs(elements)
    states = reference_states(
        power, initial, nx, ny, nz, iterations, coeff)
    expected = states[-1]
    model_inputs = [value for state in states[:-1] for value in state]
    expected_words = [float_word(value) for value in expected]
    expected_digest = fnv64(expected_words)
    owner_digest = fnv64(owners)
    max_ulp = max(32, 16 * iterations)

    GENERATED.mkdir(exist_ok=True)
    write_f32(GENERATED / "power.bin", power)
    write_f32(GENERATED / "initial.bin", initial)
    write_f32(GENERATED / "expected.bin", expected)
    write_f32(GENERATED / "model_inputs.bin", model_inputs)
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define HOTSPOT3D_NX {nx}u",
        f"#define HOTSPOT3D_NY {ny}u",
        f"#define HOTSPOT3D_NZ {nz}u",
        f"#define HOTSPOT3D_COLUMNS {columns}u",
        f"#define HOTSPOT3D_ELEMENTS {elements}u",
        f"#define HOTSPOT3D_ITERATIONS {iterations}u",
        f"#define HOTSPOT3D_COLUMNS_PER_LINE {COLUMNS_PER_LINE}u",
        f"#define HOTSPOT3D_MAX_ULP {max_ulp}u",
        f"#define HOTSPOT3D_MODEL_STAGE_FLAG 0x{MODEL_STAGE_FLAG:08x}u",
        f"#define HOTSPOT3D_STEP_DIV_CAP {coeff['step_div_cap'].hex()}f",
        f"#define HOTSPOT3D_CE {coeff['ce'].hex()}f",
        f"#define HOTSPOT3D_CW {coeff['cw'].hex()}f",
        f"#define HOTSPOT3D_CN {coeff['cn'].hex()}f",
        f"#define HOTSPOT3D_CS {coeff['cs'].hex()}f",
        f"#define HOTSPOT3D_CT {coeff['ct'].hex()}f",
        f"#define HOTSPOT3D_CB {coeff['cb'].hex()}f",
        f"#define HOTSPOT3D_CC {coeff['cc'].hex()}f",
        f"#define HOTSPOT3D_AMBIENT {f32(AMBIENT).hex()}f",
        f"#define HOTSPOT3D_EXPECTED_DIGEST 0x{expected_digest:016x}ULL",
        f"#define HOTSPOT3D_OWNER_DIGEST 0x{owner_digest:016x}ULL",
        f"#define HOTSPOT3D_OUTPUT_POISON 0x{OUTPUT_POISON:08x}u",
        f"#define HOTSPOT3D_OWNER_POISON 0x{OWNER_POISON:08x}u",
    ]
    for name, pattern in GUARDS.items():
        config.append(
            f"#define HOTSPOT3D_GUARD_{name.upper()}_PATTERN "
            f"0x{pattern:08x}u"
        )
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")
    asm = [
        '.section .data,"aw",@progbits',
        '.balign 64', '.globl hotspot3d_power', 'hotspot3d_power:',
        '.incbin "generated/power.bin"',
        '.balign 64', '.globl hotspot3d_initial', 'hotspot3d_initial:',
        '.incbin "generated/initial.bin"',
        '.balign 64', '.globl hotspot3d_expected', 'hotspot3d_expected:',
        '.incbin "generated/expected.bin"',
        '.balign 64', '.globl hotspot3d_model_inputs',
        'hotspot3d_model_inputs:', '.incbin "generated/model_inputs.bin"',
        '.balign 64', '.globl hotspot3d_guard_before',
        'hotspot3d_guard_before:',
        *(f'.long 0x{(GUARDS["before"] ^ index):08x}'
          for index in range(16)),
        '.globl hotspot3d_output', 'hotspot3d_output:',
        f'.zero {elements * 4}',
        '.globl hotspot3d_guard_middle_a', 'hotspot3d_guard_middle_a:',
        *(f'.long 0x{(GUARDS["middle_a"] ^ index):08x}'
          for index in range(16)),
        '.globl hotspot3d_scratch', 'hotspot3d_scratch:',
        f'.zero {elements * 4}',
        '.globl hotspot3d_guard_middle_b', 'hotspot3d_guard_middle_b:',
        *(f'.long 0x{(GUARDS["middle_b"] ^ index):08x}'
          for index in range(16)),
        '.globl hotspot3d_owners', 'hotspot3d_owners:',
        f'.zero {columns * 4}',
        '.globl hotspot3d_guard_after', 'hotspot3d_guard_after:',
        *(f'.long 0x{(GUARDS["after"] ^ index):08x}'
          for index in range(16)),
    ]
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"nx": nx, "ny": ny, "nz": nz, "iterations": iterations, "sms": sms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="canary")
    parser.add_argument("--preset", choices=tuple(hpc_presets.PRESETS),
                        default=hpc_presets.DEFAULT_PRESET,
                        help="target bitstream; fixes the cluster count")
    parser.add_argument("--warps-per-core", type=int, choices=(1, 2, 4, 8),
                        default=8)
    args = parser.parse_args()
    case = generate(args.profile, args.preset, warps_per_core=args.warps_per_core)
    print(f"hotspot3d {args.profile}: {case['nx']}x{case['ny']}x{case['nz']}, "
          f"{case['iterations']} launches, {case['sms']} cluster(s)")


if __name__ == "__main__":
    main()
