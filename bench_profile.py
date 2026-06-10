"""Dev-only: per-decile engine occupancy of the built kernel (static bundle
analysis; no simulation needed since the kernel is branch-free)."""
from perf_takehome import KernelBuilder
from problem import SLOT_LIMITS

kb = KernelBuilder()
kb.build_kernel(10, 2047, 256, 16)
n = len(kb.instrs)
print("bundles:", n)
engines = ["valu", "alu", "load", "flow", "store"]
DEC = 10
for e in engines:
    row = []
    for d in range(DEC):
        lo, hi = n * d // DEC, n * (d + 1) // DEC
        used = sum(len(b.get(e, ())) for b in kb.instrs[lo:hi])
        cap = (hi - lo) * SLOT_LIMITS[e]
        row.append(f"{100*used/cap:5.1f}")
    total = sum(len(b.get(e, ())) for b in kb.instrs)
    print(f"{e:6s} tot={total:6d} floor={-(-total//SLOT_LIMITS[e]):5d} |", " ".join(row))
