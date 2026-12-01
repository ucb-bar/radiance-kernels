"""Export a device ELF's array addresses to a header for the RV64 host.

The host reads and writes device arrays at their linked addresses, and those differ between the
variants of a kernel because each variant has its own code size.  hpc.mk links every variant and
then runs the kernel's emit_symbols.py as `emit_symbols.py NM ELF OUTPUT`; that script names the
symbols its host needs and calls emit(), which writes one `#define <MACRO> 0x<address>u` per
symbol to OUTPUT (generated/symbols-<variant>.h).
"""

import subprocess
import sys
from pathlib import Path


def _args() -> tuple[str, str, str]:
    if len(sys.argv) != 4:
        raise SystemExit("usage: emit_symbols.py NM ELF OUTPUT")
    nm, elf, output = sys.argv[1:]
    return nm, elf, output


def config_value(name: str) -> int:
    """An integer #define from the generated/config.h beside OUTPUT."""
    config = Path(_args()[2]).parent / "config.h"
    for line in config.read_text().splitlines():
        if line.startswith(f"#define {name} "):
            return int(line.split()[-1])
    raise SystemExit(f"{name} is not defined in {config}")


def emit(prefix: str, defines: dict[str, str]) -> None:
    """Write `#define MACRO address` for each MACRO -> symbol pair, in order.

    Only symbols starting with `prefix` are read; a missing one stops the build.
    """
    _write(*_args(), prefix, defines)


def _write(nm: str, elf: str, output: str, prefix: str, defines: dict[str, str]) -> None:
    symbols = {}
    for line in subprocess.check_output([nm, "-n", elf], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2].startswith(prefix):
            symbols[fields[2]] = int(fields[0], 16)
    missing = [symbol for symbol in defines.values() if symbol not in symbols]
    if missing:
        raise SystemExit(f"missing symbols in {elf}: {', '.join(missing)}")
    Path(output).write_text("#pragma once\n" + "".join(
        f"#define {macro} 0x{symbols[symbol]:08x}u\n" for macro, symbol in defines.items()))


def addresses(*symbols: str) -> dict[str, str]:
    """The usual naming: symbol `foo_bar` becomes macro `FOO_BAR_ADDR`."""
    return {f"{symbol.upper()}_ADDR": symbol for symbol in symbols}


if __name__ == "__main__":
    # hpc.mk, for a kernel whose Makefile lists its symbols in HPC_SYMBOLS:
    #   hpc_symbols.py NM ELF OUTPUT PREFIX ITEM...   ITEM = symbol (-> SYMBOL_ADDR) or MACRO=symbol
    if len(sys.argv) < 6:
        raise SystemExit("usage: hpc_symbols.py NM ELF OUTPUT PREFIX ITEM...")
    defines = {}
    for item in sys.argv[5:]:
        macro, _, symbol = item.rpartition("=")
        defines.update({macro: symbol} if macro else addresses(symbol))
    _write(*sys.argv[1:5], defines)
