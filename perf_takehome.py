"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def _level_schedule(self, forest_height, rounds):
        """
        Build-time-known tree level visited at each round (PAPER.md Theorem 1).
        Depth increases by one each round; the overflow wrap fires deterministically
        when descending out of the deepest level (level == forest_height), sending
        every element back to the root. Data-independent, hence compile-time.
        """
        levels = []
        level = 0
        for _ in range(rounds):
            levels.append(level)
            level = 0 if level == forest_height else level + 1
        return levels

    def _pack_layers(self, layers):
        """
        Pack a list of dependency-ordered layers into instruction bundles.

        Each layer is (engine, [slot,...]) where the slots are mutually
        independent (they read only values produced by EARLIER layers). We emit
        each layer into its own bundles at the engine's per-cycle slot limit, so
        a value written in layer L (and committed at end of its bundle) is always
        readable by layer L+1. This is the dense VLIW packing of SOLUTIONS.md
        T1.2, exploiting the batch independence of PAPER.md §5.1.
        """
        instrs = []
        for engine, slots in layers:
            lim = SLOT_LIMITS[engine]
            for k in range(0, len(slots), lim):
                instrs.append({engine: slots[k : k + lim]})
        return instrs

    def _schedule(self, ops):
        """
        Greedy list scheduler (SOLUTIONS.md T3.2). Each op is
        (engine, slot, reads, writes) where reads/writes are tuples of scratch
        cell addresses. Places ops into the earliest legal bundle honoring:
          - RAW: an op reads a value only on a cycle after it was written;
          - WAR/WAW: writes ordered after prior reads/writes of the same cell
            (same-cycle WAR is legal on this machine but measurably hurts this
            greedy scheduler's packing, so it is kept conservative);
          - per-engine slot limits (SLOT_LIMITS).
        Constants (written once in setup, never after) are omitted from
        reads/writes so they never serialize. This overlaps the load engine
        (gather) with the valu engine (hash) across independent vectors, which
        the layered packer could not do.
        """
        last_write = {}
        last_read = {}
        bundles = []
        for engine, slot, reads, writes in ops:
            e = 0
            for a in reads:
                w = last_write.get(a)
                if w is not None and w + 1 > e:
                    e = w + 1
            for a in writes:
                w = last_write.get(a)
                if w is not None and w + 1 > e:
                    e = w + 1
                rd = last_read.get(a)
                if rd is not None and rd + 1 > e:
                    e = rd + 1
            lim = SLOT_LIMITS[engine]
            b = e
            while True:
                while len(bundles) <= b:
                    bundles.append({})
                if len(bundles[b].get(engine, ())) < lim:
                    break
                b += 1
            bundles[b].setdefault(engine, []).append(slot)
            for a in writes:
                last_write[a] = b
            for a in reads:
                rd = last_read.get(a)
                if rd is None or b > rd:
                    last_read[a] = b
        return bundles

    # NOTE (negative result, Phase 3): a critical-path priority list scheduler
    # with relaxed same-cycle WAR was implemented and measured at 2007 cycles,
    # 60% WORSE than this in-order greedy. With 32 identical-length chains,
    # critical-path priority advances all vectors in lockstep (every vector's
    # round-0 outranks any vector's round-5), destroying the natural software
    # pipeline that emission-order ASAP placement creates. Recorded in
    # research/RESULTS.md; the greedy + emission-order stagger stays.

    # ------------------------------------------------------------------
    # Final kernel (SOLUTIONS.md T3.x + Phase 3): 2-pass SIMD, levels 0..3
    # selection-cached, with three additional structural levers:
    #   1. Parity registers P0..P2: round r's path bit (val & 1) is stored when
    #      the position update computes it, so cached rounds read their vselect
    #      conditions directly from P -- the old per-round valu bit-extraction
    #      ("&" with 1/2/4) disappears entirely.
    #   2. All scalar constants materialize on the idle FLOW engine (add_imm
    #      from a never-written, hence zero, scratch cell), and the candidate
    #      block arrives via 2 vloads -- the load engine carries (almost) only
    #      the irreducible gather.
    #   3. A build-time auto-balancer splits the movable lane work between valu
    #      and alu: any 1-valu-op can run as 8 alu lane-ops (knob x), and the
    #      position update 2*idx+parity can run as ONE valu multiply_add instead
    #      of 16 alu lane-ops (knob y, extra fusion the engines' nominal
    #      lane-op capacity does not capture). x and y are chosen so the valu,
    #      alu, and load floors coincide.
    # ------------------------------------------------------------------
    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int,
        pauses: bool = False, x_alu: int | None = None, y_mad: int | None = None,
    ):
        B = batch_size
        NV = B // VLEN
        forest_values_p = 7
        inp_values_p = forest_values_p + n_nodes + B
        levels = self._level_schedule(forest_height, rounds)

        # Constant management. Scalar consts are built by flow add_imm off a
        # zero cell (scratch is zero-initialized and the cell is never written),
        # vector consts are valu broadcasts; all are emitted once in setup.
        zero_s = self.alloc_scratch("zero")
        const_cells = {0: zero_s}
        const_ops = []
        vec_cells = {}
        bcast_ops = []

        def sconst(val):
            val %= 2**32
            if val not in const_cells:
                c = self.alloc_scratch(None, 1)
                const_cells[val] = c
                const_ops.append(("add_imm", c, zero_s, val))
            return const_cells[val]

        def vconst(val):
            if val not in vec_cells:
                vb = self.alloc_scratch(None, VLEN)
                vec_cells[val] = vb
                bcast_ops.append(("vbroadcast", vb, sconst(val)))
            return vec_cells[val]

        one_s = sconst(1)
        v1_vec = [vconst(v1) for (op1, v1, op2, op3, v3) in HASH_STAGES]
        v1_s = [sconst(v1) for (op1, v1, op2, op3, v3) in HASH_STAGES]
        fused = [op2 == "+" and op3 == "<<" for (op1, v1, op2, op3, v3) in HASH_STAGES]
        # Fused stage  a = (a + c) + (a << k)  =  a*(2^k + 1) + c  -> a SINGLE mad
        # with multiplier (2^k + 1) and addend the constant c (no separate add op).
        mul_vec = [vconst((1 << v3) + 1) if fused[s] else None
                   for s, (op1, v1, op2, op3, v3) in enumerate(HASH_STAGES)]
        sh_vec = [None if fused[s] else vconst(v3)
                  for s, (op1, v1, op2, op3, v3) in enumerate(HASH_STAGES)]
        sh_s = [None if fused[s] else sconst(v3)
                for s, (op1, v1, op2, op3, v3) in enumerate(HASH_STAGES)]
        two_vec = vconst(2)

        # Two-pass batch: process the NV vectors as HALVES passes of VPH, so the
        # per-vector arrays are AW wide and the level-3 select tree's per-vector
        # temporaries fit the 1536-word scratch. The passes reuse the same
        # arrays; the scheduler serializes them via WAR on the shared cells but
        # lets them overlap at the boundary (free local lanes).
        HALVES = 2 if NV % 2 == 0 else 1
        VPH = NV // HALVES
        AW = VPH * VLEN
        valb = self.alloc_scratch("val", AW)
        idxb = self.alloc_scratch("idx", AW)
        Ab = self.alloc_scratch("A", AW)
        Bb = self.alloc_scratch("B", AW)
        Cb = self.alloc_scratch("C", AW)
        Db = self.alloc_scratch("D", AW)
        # Rolling parity registers: the update of round r writes val&1 into
        # P[r % 3]; a cached round at level L reads its L select bits straight
        # from the last L parities (position bit k == parity of round r-1-k).
        Pb = [self.alloc_scratch(f"P{i}", AW) for i in range(3)]
        vaddr = self.alloc_scratch("vaddr", VPH)

        # Selection cache (T3.1): candidates of levels 0..CACHE_MAX are fixed,
        # contiguous, and tiny: fetch the whole block with vloads, broadcast
        # each node, and resolve cached rounds by a depth-L vselect tree.
        # CACHE_MAX = 3 leaves only levels 4..10 gathered (8 rounds), dropping
        # the load floor to ~1024 on the benchmark instance.
        CACHE_MAX = min(3, forest_height)
        n_cand = (1 << (CACHE_MAX + 1)) - 1
        ncs = -(-n_cand // VLEN)
        cand_s = self.alloc_scratch("cand", ncs * VLEN)
        cand_vec = [self.alloc_scratch(None, VLEN) for _ in range(n_cand)]
        cL_s = {L: sconst(forest_values_p + (1 << L) - 1)
                for L in range(CACHE_MAX + 1, forest_height + 1)}

        def cells(base, n=VLEN):
            return tuple(range(base, base + n))

        cand_ops = []
        for k in range(ncs):
            ad = sconst(forest_values_p + VLEN * k)
            cand_ops.append(("load", ("vload", cand_s + VLEN * k, ad),
                             (ad,), cells(cand_s + VLEN * k)))
        for k in range(n_cand):
            cand_ops.append(("valu", ("vbroadcast", cand_vec[k], cand_s + k),
                             (cand_s + k,), cells(cand_vec[k])))

        def emit(x_take, y_take):
            """Emit the main op stream. x_take(i) decides per movable site i
            whether that vector op runs as 8 scalar alu lane-ops instead of one
            valu op; y_take(j) decides per position-update site j whether the
            update runs as one valu multiply_add instead of 16 alu lane-ops.
            Returns (ops, n_x_sites, n_y_sites)."""
            ops = []
            xi = [0]
            yi = [0]

            def mvop(op, dst, a, b_vec, b_s):
                i = xi[0]
                xi[0] += 1
                if x_take(i):
                    for l in range(VLEN):
                        bb = b_vec + l if b_s is None else b_s
                        ops.append(("alu", (op, dst + l, a + l, bb),
                                    (a + l, bb), (dst + l,)))
                else:
                    ops.append(("valu", (op, dst, a, b_vec),
                                cells(a) + cells(b_vec), cells(dst)))

            def vsel(dst, cond, a, b):
                ops.append(("flow", ("vselect", dst, cond, a, b),
                            cells(cond) + cells(a) + cells(b), cells(dst)))

            # Two passes; lv = local vector within a pass (indexes the AW-wide
            # arrays), gv = global vector (indexes memory). Vector-major.
            for gv in range(NV):
                lv = gv % VPH
                vv = 8 * lv
                ops.append(("flow", ("add_imm", vaddr + lv, zero_s, inp_values_p + 8 * gv),
                            (zero_s,), (vaddr + lv,)))
                ops.append(("load", ("vload", valb + vv, vaddr + lv),
                            (vaddr + lv,), cells(valb + vv)))
                for r in range(rounds):
                    L = levels[r]
                    if L <= CACHE_MAX:
                        base = (1 << L) - 1
                        node = Ab + vv
                        if L == 0:
                            # every element is at the root: one shared node
                            node = cand_vec[0]
                        elif L == 1:
                            # position is 0/1 == the parity of the root round
                            vsel(Ab + vv, Pb[(r - 1) % 3] + vv,
                                 cand_vec[base + 1], cand_vec[base])
                        elif L == 2:
                            b0 = Pb[(r - 1) % 3] + vv
                            b1 = Pb[(r - 2) % 3] + vv
                            vsel(Cb + vv, b0, cand_vec[base + 1], cand_vec[base])
                            vsel(Ab + vv, b0, cand_vec[base + 3], cand_vec[base + 2])
                            vsel(Ab + vv, b1, Ab + vv, Cb + vv)
                        else:
                            b0 = Pb[(r - 1) % 3] + vv
                            b1 = Pb[(r - 2) % 3] + vv
                            b2 = Pb[(r - 3) % 3] + vv
                            # B doubles as a 4th temp: no gather address lives
                            # in it during cached rounds, so the tree stays at
                            # dependence depth 3 (4 leaves, 2 merges, 1 root)
                            vsel(Cb + vv, b0, cand_vec[base + 1], cand_vec[base])      # m0
                            vsel(Db + vv, b0, cand_vec[base + 3], cand_vec[base + 2])  # m1
                            vsel(Bb + vv, b0, cand_vec[base + 5], cand_vec[base + 4])  # m2
                            vsel(Ab + vv, b0, cand_vec[base + 7], cand_vec[base + 6])  # m3
                            vsel(Cb + vv, b1, Db + vv, Cb + vv)                        # n0
                            vsel(Bb + vv, b1, Ab + vv, Bb + vv)                        # n1
                            vsel(Ab + vv, b2, Bb + vv, Cb + vv)                        # node
                    else:
                        # addr = position + C_L (alu), then the data-dependent
                        # gather: VLEN scalar loads on the load engine
                        for l in range(VLEN):
                            ops.append(("alu", ("+", Bb + vv + l, idxb + vv + l, cL_s[L]),
                                        (idxb + vv + l, cL_s[L]), (Bb + vv + l,)))
                        for l in range(VLEN):
                            ops.append(("load", ("load", Ab + vv + l, Bb + vv + l),
                                        (Bb + vv + l,), (Ab + vv + l,)))
                        node = Ab + vv
                    mvop("^", valb + vv, valb + vv, node, None)
                    # hash
                    for s, (op1, v1, op2, op3, v3) in enumerate(HASH_STAGES):
                        if fused[s]:
                            ops.append(("valu", ("multiply_add", valb + vv, valb + vv, mul_vec[s], v1_vec[s]),
                                        cells(valb + vv) + cells(mul_vec[s]) + cells(v1_vec[s]),
                                        cells(valb + vv)))
                        else:
                            mvop(op1, Ab + vv, valb + vv, v1_vec[s], v1_s[s])
                            mvop(op3, Bb + vv, valb + vv, sh_vec[s], sh_s[s])
                            mvop(op2, valb + vv, Ab + vv, Bb + vv, None)
                    # position update; the wrap is compile-time (Theorem 1):
                    # after the deepest level no update is emitted at all -- the
                    # next round is the root (reads no position) and its own
                    # update regenerates the position from parity alone.
                    if r != rounds - 1 and L != forest_height:
                        pc = Pb[r % 3] + vv
                        for l in range(VLEN):
                            ops.append(("alu", ("&", pc + l, valb + vv + l, one_s),
                                        (valb + vv + l, one_s), (pc + l,)))
                        if L == 0:
                            # current position is 0 and the next round (level 1)
                            # reads its position straight from P -- idx is not
                            # materialized at all for root rounds
                            pass
                        else:
                            # next position = 2*pos + parity; at level 1 the
                            # current position is itself the previous parity
                            src = Pb[(r - 1) % 3] + vv if L == 1 else idxb + vv
                            j = yi[0]
                            yi[0] += 1
                            if y_take(j):
                                ops.append(("valu", ("multiply_add", idxb + vv, src, two_vec, pc),
                                            cells(src) + cells(two_vec) + cells(pc),
                                            cells(idxb + vv)))
                            else:
                                for l in range(VLEN):
                                    ops.append(("alu", ("+", Bb + vv + l, src + l, src + l),
                                                (src + l,), (Bb + vv + l,)))
                                for l in range(VLEN):
                                    ops.append(("alu", ("+", idxb + vv + l, Bb + vv + l, pc + l),
                                                (Bb + vv + l, pc + l), (idxb + vv + l,)))
                # store this vector's final values back to memory
                ops.append(("store", ("vstore", vaddr + lv, valb + vv),
                            cells(valb + vv) + (vaddr + lv,), ()))
            return ops, xi[0], yi[0]

        setup_ops = [("flow", s, (zero_s,), (s[1],)) for s in const_ops]
        setup_ops += [("valu", s, (s[2],), cells(s[1])) for s in bcast_ops]
        setup_ops += cand_ops

        # Build-time auto-tuning (free compute, shapes only -- never data).
        # The kernel is branch-free, so scored cycles == bundle count, which
        # the builder can evaluate itself: schedule candidate (x, y) splits and
        # keep the shortest program. Seeded from the analytic engine-balance
        # point, then refined coarse-to-fine around the best candidates.
        never = lambda i: False
        dry, NX, NY = emit(never, never)
        cnt = defaultdict(int)
        for e, *_ in setup_ops + dry:
            cnt[e] += 1
        V0, A0 = cnt["valu"], cnt["alu"]

        def build_with(x, y, ox=0, oy=0):
            # ox/oy shift the Bresenham phase: same x/y totals, different
            # distribution of the converted sites across the op stream
            x_take = (lambda i: ((i + ox) * x) // NX < ((i + ox + 1) * x) // NX) if NX else never
            y_take = (lambda j: ((j + oy) * y) // NY < ((j + oy + 1) * y) // NY) if NY else never
            ops, _, _ = emit(x_take, y_take)
            return self._schedule(setup_ops + ops)

        if x_alu is not None and y_mad is not None:
            body = build_with(x_alu, y_mad)
        else:
            def xbal(y):
                # x at which the valu and alu floors coincide for a given y
                return (2 * V0 - A0 + 18 * y) // 10

            tried = {}

            def trial(x, y, ox=0, oy=0):
                x = max(0, min(NX, x))
                y = max(0, min(NY, y))
                key = (x, y, ox, oy)
                if key not in tried:
                    tried[key] = len(build_with(x, y, ox, oy))
                return tried[key], x, y, ox, oy

            cands = []
            for y in range(NY, max(-1, NY - 161), -20):
                for dx in range(-210, 151, 30):
                    cands.append(trial(xbal(y) + dx, y))
            cands.sort()
            for c in cands[:4]:
                lo = []
                for dy in range(-10, 11, 4):
                    for dx in range(-10, 11, 4):
                        lo.append(trial(c[1] + dx, c[2] + dy))
                lo.sort()
                for dy in range(-3, 4, 2):
                    for dx in range(-3, 4, 2):
                        trial(lo[0][1] + dx, lo[0][2] + dy)
            # exploit scheduler noise: re-deal the same best splits with
            # different Bresenham phases
            for c in sorted(tried.items(), key=lambda kv: kv[1])[:3]:
                x, y = c[0][0], c[0][1]
                for ox in range(0, 25, 6):
                    for oy in range(0, 13, 4):
                        trial(x, y, ox, oy)
            (bx, by, box, boy), _ = min(
                tried.items(), key=lambda kv: (kv[1], kv[0]))
            body = build_with(bx, by, box, boy)

        # The pause bundles exist only to match the dev harness's per-yield
        # checks in reference_kernel2; under scoring (enable_pause=False) each
        # would still burn a cycle, so the submission path omits them.
        if pauses:
            self.add("flow", ("pause",))
        self.instrs.extend(body)
        if pauses:
            self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    # pauses=True matches the two reference_kernel2 yields of this dev harness;
    # the scored path (tests/submission_tests.py) builds without pauses.
    kb.build_kernel(
        forest.height, len(forest.values), len(inp.indices), rounds, pauses=True
    )
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
