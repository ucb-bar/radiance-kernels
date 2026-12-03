#!/usr/bin/env python3
"""Generate data for the Gaussian elimination kernel (Rodinia gaussian, Fan1 + Fan2).

Reproduces the Vortex OpenCL `guassian` test (vortexgpgpu/vortex tests/opencl/guassian, from
Rodinia), revision b447578d9f3bb116d658c614cf3407153f0536da: forward elimination without
pivoting of A x = b, float32, one GPU launch per stage, for t = 0 .. n-2:

  Fan1(t):  m[r][t] = a[r][t] / a[t][t]                              r > t
  Fan2(t):  a[r][c] -= m[r][t] * a[t][c],  b[r] -= m[r][t] * b[t]     r > t, c >= t

Profiles: canary (the reference's 4x4 example matrix) and meaningful (64x64; A and b from
srand(7)/rand() / RAND_MAX, reproduced bit-for-bit by kernels/hpc/glibc_rand.py, with n added
to the diagonal as the reference does).  An independent binary32 oracle runs the whole sequence
and records every intermediate state; it must reach a solution whose relative backward error is
below 64 n u, or generation fails.  Rows are owned in 16-row (64-byte) blocks, round-robin over
the clusters.

Writes data.S and generated/{config.h,original_a.bin,original_b.bin,expected_a.bin,
expected_b.bin,expected_m.bin,expected_solution.bin,model_a.bin,model_b.bin,model_m.bin}.
Deterministic.
"""

from __future__ import annotations

from array import array
import argparse
import math
from pathlib import Path
import struct
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import hpc_presets  # noqa: E402  (kernels/hpc)
from glibc_rand import GlibcRand  # noqa: E402

GENERATED = ROOT / "generated"
PROFILES = {"canary": 4, "meaningful": 64}
REFERENCE_SEED = 7
RAND_MAX = 2147483647
ROWS_PER_LINE = 16
MODEL_STAGE_FLAG = 0x80000000
OWNER_POISON = 0xFFFFFFFF
MAX_ULP = 1
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1
GUARDS = {
    "before": 0x6A550000,
    "middle": 0x6A551000,
    "model": 0x6A552000,
    "after": 0x6A553000,
}


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fadd(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def fsub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def fmul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def fdiv(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def fnv64(words) -> int:
    value = FNV_OFFSET
    for word in words:
        value = ((value ^ (int(word) & 0xFFFFFFFF)) * FNV_PRIME) & MASK64
    return value


def write_f32(path: Path, values) -> None:
    packed = array("f", values)
    if packed.itemsize != 4:
        raise RuntimeError("host float is not binary32")
    if sys.byteorder != "little":
        packed.byteswap()
    path.write_bytes(packed.tobytes())


def fixture(profile: str) -> tuple[list[float], list[float]]:
    size = PROFILES[profile]
    if profile == "canary":
        a = [
            -0.6, -0.5, 0.7, 0.3,
            -0.3, -0.9, 0.3, 0.7,
            -0.4, -0.5, -0.3, -0.8,
             0.0, -0.1, 0.2, 0.9,
        ]
        b = [-0.85, -0.68, 0.24, -0.53]
        return [f32(v) for v in a], [f32(v) for v in b]
    rng = GlibcRand(REFERENCE_SEED)
    denominator = f32(float(RAND_MAX))
    a = [fdiv(f32(float(rng.rand())), denominator)
         for _ in range(size * size)]
    b = [fdiv(f32(float(rng.rand())), denominator) for _ in range(size)]
    # The reference host's no-pivot stability rule: make the matrix diagonally dominant.
    for row in range(size):
        a[row * size + row] = fadd(a[row * size + row], f32(float(size)))
    return a, b


def fan1(a: list[float], m: list[float], size: int, t: int) -> None:
    pivot = a[t * size + t]
    for row in range(t + 1, size):
        m[row * size + t] = fdiv(a[row * size + t], pivot)


def fan2(a: list[float], b: list[float], m: list[float],
         size: int, t: int) -> None:
    pivot_b = b[t]
    for row in range(t + 1, size):
        factor = m[row * size + t]
        for col in range(t, size):
            offset = row * size + col
            a[offset] = fsub(a[offset], fmul(factor, a[t * size + col]))
        b[row] = fsub(b[row], fmul(factor, pivot_b))


def oracle(original_a: list[float], original_b: list[float], size: int) -> dict:
    """Independent complete binary32 Fan1/Fan2 sequence and all pre-states."""
    a, b = list(original_a), list(original_b)
    m = [f32(0.0)] * (size * size)
    model_a, model_b, model_m = [], [], []
    stage_digests = []
    for t in range(size - 1):
        for phase in (0, 1):
            model_a.extend(a)
            model_b.extend(b)
            model_m.extend(m)
            if phase == 0:
                fan1(a, m, size, t)
            else:
                fan2(a, b, m, size, t)
            stage_digests.append({
                "a": f"{fnv64(map(float_word, a)):016x}",
                "b": f"{fnv64(map(float_word, b)):016x}",
                "m": f"{fnv64(map(float_word, m)):016x}",
            })
    return {"a": a, "b": b, "m": m, "model_a": model_a,
            "model_b": model_b, "model_m": model_m,
            "stage_digests": stage_digests}


def back_substitution(a: list[float], b: list[float], size: int) -> list[float]:
    x = [f32(0.0)] * size
    for row in range(size - 1, -1, -1):
        value = b[row]
        for col in range(row + 1, size):
            value = fsub(value, fmul(a[row * size + col], x[col]))
        x[row] = fdiv(value, a[row * size + row])
    return x


def relative_backward_error(a: list[float], b: list[float],
                            x: list[float], size: int) -> float:
    residual_inf = 0.0
    a_inf = 0.0
    for row in range(size):
        dot = math.fsum(float(a[row * size + col]) * float(x[col])
                        for col in range(size))
        residual_inf = max(residual_inf, abs(dot - float(b[row])))
        a_inf = max(a_inf, math.fsum(abs(float(a[row * size + col]))
                                     for col in range(size)))
    x_inf = max(abs(float(value)) for value in x)
    b_inf = max(abs(float(value)) for value in b)
    denominator = a_inf * x_inf + b_inf
    return residual_inf / denominator if denominator else residual_inf


def owner_stride(size: int) -> int:
    return ((size + ROWS_PER_LINE - 1) // ROWS_PER_LINE) * ROWS_PER_LINE


def stage_owners(size: int, sms: int, stage: int) -> list[int]:
    stride = owner_stride(size)
    t = stage // 2
    return [((row // ROWS_PER_LINE) % sms if row < size and row > t
             else OWNER_POISON) for row in range(stride)]


def validate_ownership(size: int, sms: int) -> dict:
    stride = owner_stride(size)
    stages = 2 * (size - 1)
    all_owners = []
    for stage in range(stages):
        owners = stage_owners(size, sms, stage)
        all_owners.extend(owners)
        t = stage // 2
        visits = [0] * size
        for block in range((size + ROWS_PER_LINE - 1) // ROWS_PER_LINE):
            owner = block % sms
            for row in range(block * ROWS_PER_LINE,
                             min(size, (block + 1) * ROWS_PER_LINE)):
                if row > t:
                    if owners[row] != owner:
                        raise ValueError("owner model mismatch")
                    visits[row] += 1
        if any(visits[row] != (1 if row > t else 0) for row in range(size)):
            raise ValueError("row partition is not exact-once")
        for begin in range(0, stride, ROWS_PER_LINE):
            active = [owners[row] for row in range(begin, begin + ROWS_PER_LINE)
                      if row < size and row > t]
            if active and len(set(active)) != 1:
                raise ValueError("row partition splits a cache line")
    return {"stride": stride, "all": all_owners,
            "digest": f"{fnv64(all_owners):016x}"}


def generate(profile: str, preset: str, *, warps_per_core: int = 8) -> dict:
    sms = hpc_presets.resolve(preset).clusters
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    if sms not in (1, 2, 4):
        raise ValueError("sms must be 1, 2, or 4")
    if warps_per_core not in (1, 2, 4, 8):
        raise ValueError("warps_per_core must be 1, 2, 4, or 8")
    size = PROFILES[profile]
    original_a, original_b = fixture(profile)
    expected = oracle(original_a, original_b, size)
    owners = validate_ownership(size, sms)
    solution = back_substitution(expected["a"], expected["b"], size)
    residual = relative_backward_error(original_a, original_b, solution, size)
    # A conservative first-order no-pivot binary32 bound: 64*n*u.  The
    # diagonally-dominant meaningful input is expected to be far below it.
    residual_tolerance = 64.0 * size * (2.0 ** -24)
    if not math.isfinite(residual) or residual > residual_tolerance:
        raise ValueError(
            f"CPU oracle residual {residual} exceeds {residual_tolerance}")
    tolerance_factor = 64 * size
    if tolerance_factor & (tolerance_factor - 1) or tolerance_factor > (1 << 24):
        raise ValueError("residual tolerance must be an exact power of two")
    residual_tolerance_shift = 24 - (tolerance_factor.bit_length() - 1)
    stages = 2 * (size - 1)
    matrix_words = size * size

    GENERATED.mkdir(exist_ok=True)
    binaries = {
        "original_a.bin": original_a, "original_b.bin": original_b,
        "expected_a.bin": expected["a"], "expected_b.bin": expected["b"],
        "expected_m.bin": expected["m"],
        "expected_solution.bin": solution,
        "model_a.bin": expected["model_a"],
        "model_b.bin": expected["model_b"], "model_m.bin": expected["model_m"],
    }
    for name, values in binaries.items():
        write_f32(GENERATED / name, values)

    residual_e18 = round(residual * 1e18)
    tolerance_e18 = round(residual_tolerance * 1e18)
    config = [
        "#pragma once",
        # The cluster count the data was partitioned for; the kernel static_asserts that it
        # equals NIGHTLY_CLUSTERS (from the preset), so a mismatch fails the build.
        f"#define HPC_SM_COUNT {sms}u",
        f"#define GAUSSIAN_SIZE {size}u",
        f"#define GAUSSIAN_MATRIX_WORDS {matrix_words}u",
        f"#define GAUSSIAN_STAGES {stages}u",
        f"#define GAUSSIAN_ROWS_PER_LINE {ROWS_PER_LINE}u",
        f"#define GAUSSIAN_OWNER_STRIDE {owners['stride']}u",
        f"#define GAUSSIAN_OWNER_POISON 0x{OWNER_POISON:08x}u",
        f"#define GAUSSIAN_MODEL_STAGE_FLAG 0x{MODEL_STAGE_FLAG:08x}u",
        f"#define GAUSSIAN_MAX_ULP {MAX_ULP}u",
        f"#define GAUSSIAN_OWNER_DIGEST 0x{owners['digest']}ULL",
        f"#define GAUSSIAN_ORIGINAL_A_DIGEST 0x{fnv64(map(float_word, original_a)):016x}ULL",
        f"#define GAUSSIAN_ORIGINAL_B_DIGEST 0x{fnv64(map(float_word, original_b)):016x}ULL",
        f"#define GAUSSIAN_ORACLE_RESIDUAL_E18 {residual_e18}ULL",
        f"#define GAUSSIAN_RESIDUAL_TOLERANCE_E18 {tolerance_e18}ULL",
        f"#define GAUSSIAN_RESIDUAL_TOLERANCE_SHIFT {residual_tolerance_shift}u",
    ]
    for name, pattern in GUARDS.items():
        config.append(f"#define GAUSSIAN_GUARD_{name.upper()}_PATTERN "
                      f"0x{pattern:08x}u")
    (GENERATED / "config.h").write_text("\n".join(config) + "\n")

    asm = ['.section .data,"aw",@progbits', '.balign 64']
    def incbin(symbol: str, filename: str) -> None:
        asm.extend([f'.globl {symbol}', f'{symbol}:',
                    f'.incbin "generated/{filename}"', '.balign 64'])
    incbin("gaussian_original_a", "original_a.bin")
    incbin("gaussian_original_b", "original_b.bin")
    asm.extend(['.globl gaussian_guard_before', 'gaussian_guard_before:'])
    asm.extend(f'.long 0x{GUARDS["before"] ^ i:08x}' for i in range(16))
    asm.append('.balign 64')
    incbin("gaussian_a", "original_a.bin")
    incbin("gaussian_b", "original_b.bin")
    asm.extend(['.globl gaussian_m', 'gaussian_m:', f'.zero {matrix_words * 4}',
                '.balign 64', '.globl gaussian_guard_middle',
                'gaussian_guard_middle:'])
    asm.extend(f'.long 0x{GUARDS["middle"] ^ i:08x}' for i in range(16))
    asm.append('.balign 64')
    incbin("gaussian_expected_a", "expected_a.bin")
    incbin("gaussian_expected_b", "expected_b.bin")
    incbin("gaussian_expected_m", "expected_m.bin")
    asm.extend(['.globl gaussian_guard_model', 'gaussian_guard_model:'])
    asm.extend(f'.long 0x{GUARDS["model"] ^ i:08x}' for i in range(16))
    asm.append('.balign 64')
    incbin("gaussian_model_a", "model_a.bin")
    incbin("gaussian_model_b", "model_b.bin")
    incbin("gaussian_model_m", "model_m.bin")
    asm.extend(['.globl gaussian_owners', 'gaussian_owners:',
                f'.fill {stages * owners["stride"]},4,0xffffffff',
                '.balign 64', '.globl gaussian_guard_after',
                'gaussian_guard_after:'])
    asm.extend(f'.long 0x{GUARDS["after"] ^ i:08x}' for i in range(16))
    (ROOT / "data.S").write_text("\n".join(asm) + "\n")
    return {"size": size, "stages": stages, "sms": sms, "residual": residual}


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
    print(f"gaussian {args.profile}: n={case['size']}, {case['stages']} launches, "
          f"{case['sms']} cluster(s), oracle backward error {case['residual']:.3g}")


if __name__ == "__main__":
    main()
