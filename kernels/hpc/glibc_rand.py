"""glibc's srand()/rand(), in pure Python.

Several of the original benchmarks (Rodinia, Vortex tests) seed their inputs with srand(seed) and
draw them with rand().  The generators here reproduce those inputs exactly, so they need glibc's
generator rather than Python's: the additive feedback generator of random_r.c (TYPE_3, degree 31,
separation 3), whose state is seeded by a Lehmer generator and then advanced 310 steps.

    rng = GlibcRand(7)
    rng.rand()          # == the first rand() after srand(7) on glibc
"""

from __future__ import annotations

RAND_MAX = 0x7FFFFFFF
_DEGREE = 31
_SEPARATION = 3


class GlibcRand:
    def __init__(self, seed: int = 1) -> None:
        self.srand(seed)

    def srand(self, seed: int) -> None:
        seed &= 0xFFFFFFFF
        if seed == 0:
            seed = 1
        state = [0] * _DEGREE
        state[0] = seed if seed < 0x80000000 else seed - (1 << 32)
        for i in range(1, _DEGREE):
            # 16807 * state[i-1] % 2147483647, in glibc's overflow-free form (Schrage).
            word = state[i - 1]
            hi, lo = int(word / 127773), word % 127773 if word >= 0 else -((-word) % 127773)
            word = 16807 * lo - 2836 * hi
            if word < 0:
                word += 2147483647
            state[i] = word
        self._state = [w & 0xFFFFFFFF for w in state]
        self._front = _SEPARATION
        self._rear = 0
        for _ in range(10 * _DEGREE):
            self._next()

    def _next(self) -> int:
        state = self._state
        state[self._front] = (state[self._front] + state[self._rear]) & 0xFFFFFFFF
        result = state[self._front] >> 1
        self._front = (self._front + 1) % _DEGREE
        self._rear = (self._rear + 1) % _DEGREE
        return result

    def rand(self) -> int:
        """The next value in [0, RAND_MAX], as glibc's rand()."""
        return self._next()
