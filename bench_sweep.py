"""Dev-only tuning harness (not part of the submission): sweeps the
valu<->alu balance knobs and prints bundle counts (== scored cycles, since the
kernel is branch-free). Correctness is validated separately via
tests/submission_tests.py."""
import sys
from perf_takehome import KernelBuilder


def bundles(x, y):
    kb = KernelBuilder()
    kb.build_kernel(10, 2047, 256, 16, x_alu=x, y_mad=y)
    return len(kb.instrs)


if __name__ == "__main__":
    results = []
    seen = set()
    for cx, cy in [(562, 328), (767, 360)]:
        for y in range(max(0, cy - 8), min(384, cy + 8) + 1, 2):
            for x in range(cx - 12, cx + 13, 2):
                if x < 0 or (x, y) in seen:
                    continue
                seen.add((x, y))
                results.append((bundles(x, y), x, y))
    results.sort()
    for c, x, y in results[:15]:
        print(c, "x=", x, "y=", y)
