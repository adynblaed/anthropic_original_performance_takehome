"""Dev-only: extended unseeded correctness sweep (beyond the 8 trials the
scored test runs), per the CLEANCOMPUTE verification protocol. Builds the
kernel once (shapes only) and checks final inp_values against
reference_kernel2 on many independently seeded random instances."""
import random
import sys

sys.path.insert(0, "tests")
from frozen_problem import (
    Machine, build_mem_image, reference_kernel2, Tree, Input, N_CORES,
)
from perf_takehome import KernelBuilder

kb = KernelBuilder()
kb.build_kernel(10, 2047, 256, 16)
print("bundles:", len(kb.instrs))

ok = 0
TRIALS = 60
for t in range(TRIALS):
    random.seed(20000 + t)
    forest = Tree.generate(10)
    inp = Input.generate(forest, 256, 16)
    mem = build_mem_image(forest, inp)
    machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=N_CORES)
    machine.enable_pause = False
    machine.enable_debug = False
    machine.run()
    for ref_mem in reference_kernel2(mem):
        pass
    p = ref_mem[6]
    if machine.mem[p:p + 256] == ref_mem[p:p + 256]:
        ok += 1
    else:
        print("FAIL on trial", t)
print(f"correct: {ok}/{TRIALS}, cycles = {machine.cycle}")
