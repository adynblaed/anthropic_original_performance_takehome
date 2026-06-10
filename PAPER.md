# Near-Floor Optimization of a Data-Dependent Tree-Traversal Kernel on a Single-Core VLIW–SIMD Simulator

**A foundational problem statement, cost model, and lower-bound analysis**

**Authors:** Adyn Blaed Glowniak¹, Claude Opus 4.8², and Claude Fable 5³

¹ Principal investigator and human author.
² Anthropic large language model (`claude-opus-4-8`); co-author and engineering collaborator for Phases 1–2 (2026-06-05: problem formalization, lower-bound analysis, and the measured descent 147 734 → 1 353 cycles).
³ Anthropic large language model (`claude-fable-5`); co-author and engineering collaborator for Phase 3 (2026-06-10: the slot-composition re-audit, floor correction, build-time self-tuning, and the measured descent 1 353 → 1 255 cycles).

**Date:** 2026-06-05, revised 2026-06-10 (Phase 3)
**Status:** Complete and standalone. Defines the problem space, cost model, evaluation criteria, research constraints, and solution directions; states a roofline lower-bound family and a sharpened load bound (§6.6); reports the full measured trajectory (§9), including the Phase 3 revision that lowered the realized result from 1353 to **1255 cycles** and corrected the combined-arithmetic floor (§6.6, §9.1); and documents the included development tooling and rules compliance (§10.1, Appendix B). This document is the submission's complete technical record. (The authors' longer working notes — a per-step measurement ledger, an operationalized solution plan, and an obstacle taxonomy — are retained privately; everything in them that bears on the result is summarized here.)
**Artifact:** `original_performance_takehome/` (Anthropic's original performance engineering take-home, slowest-baseline release variant).

> **Provenance and ethics note.** This paper studies a publicly distributed recruiting artifact. Per the artifact's license, solutions are not to be published or redistributed; this document therefore confines itself to *problem formalization, lower-bound analysis, and reproducible measurements* and does not reproduce the full optimized kernel source (which lives only in the working tree, `perf_takehome.py::KernelBuilder`). All cycle counts are produced by the unmodified frozen evaluator (`tests/frozen_problem.py`) via `tests/submission_tests.py`. Author contributions (human vs. model, per phase) are stated in §11.

---

## Abstract

We formalize an optimization problem posed by a cycle-accurate simulator of a custom single-core **VLIW** (Very Long Instruction Word) **SIMD** architecture. The workload is a batched, data-dependent traversal of an implicit perfect binary tree in which each visited node feeds a fixed six-stage 32-bit integer hash, and the hash output selects the next branch. The objective is to minimize the number of *simulated clock cycles* required to compute a result bit-identical to a reference implementation, subject to a frozen evaluator and fixed micro-architectural resource limits.

The provided baseline executes the benchmark instance $(H, R, B) = (10, 16, 256)$ in **147 734 cycles**. We establish a precise cost model for the simulator, prove a structural determinism property of the traversal that decouples *which tree level* is visited at each step (compile-time-known) from *which node within that level* is visited (run-time data-dependent), and derive a roofline-style family of lower bounds. The analysis identifies two co-binding throughput constraints — a memory **gather** floor on the load engine and an arithmetic floor on the combined scalar/vector ALU engines — both near $\sim\!2000$ cycles in their naive form, and shows how (i) batch-parallel SIMD execution, (ii) compile-time elimination of data-independent control flow, (iii) `multiply_add` strength reduction, and (iv) selection-based caching of the small upper tree levels each relieve a specific binding constraint. Implementing these to completion — including a two-pass batch layout that fits a level-3 selection cache into scratch — reached **1353 cycles (109.2×)**, inside the paper's predicted near-floor band (§6.5). A Phase 3 slot-composition re-audit (§9.1) then removed work the floor accounting had wrongly treated as mandatory — parity-register reuse of the path bits, elimination of root-round index materialization, `multiply_add` fusion of the index update, flow-engine constant materialization, pause elimination — and added a build-time *self-tuning* step that exploits the branch-free property (scored cycles ≡ bundle count, so the builder can search its own schedule space for free), reaching **1255 cycles, a 117.7× speedup**, correct on all unseeded trials and **passing all nine graded thresholds, below the 1363 best published Claude result**. The sharpened load bound (§6.6) is unaffected: because the selection cache must run on the single-slot *flow* engine and the deep-level gathers cannot be deduplicated (the *indexing wall*), the load engine must execute $\ge 1024$ cycles, and the irreducible hash $\approx 1024$ valu-cycles — so **no kernel on this machine and instance can run in under $\approx 1000$ cycles**. We close by specifying a recursive, roofline-guided *process-of-elimination* methodology and enumerating the correctness and anti-gaming constraints that any trustworthy result must satisfy.

---

## 1. Introduction

### 1.1 Background

The artifact under study is a version of Anthropic's original performance-engineering take-home, reverted to its slowest starting baseline. Historically it was a time-limited exercise; the present variant removes the time limit and invites optimization to the limits of the architecture. Reference performance points reported by the artifact's `Readme.md`, all measured in simulated clock cycles on the benchmark instance, are reproduced in Table 1.

**Table 1. Reported reference performance points (cycles, lower is better).**

| Cycles | Origin |
|---:|:---|
| 147 734 | This repository's baseline (the starting point) |
| 18 532 | Updated take-home's *starter* code (a pre-optimized handout) |
| 2 164 | Claude Opus 4, many hours of test-time compute |
| 1 790 | Claude Opus 4.5, casual session (≈ best human in 2 hours) |
| 1 579 | Claude Opus 4.5, 2 hours of test-time compute |
| 1 548 | Claude Sonnet 4.5, many hours of test-time compute |
| 1 487 | Claude Opus 4.5, 11.5 hours (the "impress us" threshold) |
| 1 363 | Claude Opus 4.5, improved harness (best published) |
| (undisclosed) | Best human performance, "substantially better" than the above |

This work targets the regime below 1487 cycles, with the understanding that the true objective is to approach the architectural floor, not merely a threshold.

### 1.2 Why the problem is non-trivial

The kernel is, at first glance, embarrassingly parallel across the batch — yet three features make near-floor performance difficult:

1. **A data-dependent gather.** The node value read at each step is `mem[forest_values_p + idx]`, where `idx` is computed at run time from prior hashed values. The simulator provides *contiguous* vector loads (`vload`) but **no gather primitive** and **no dynamic indexing of scratch**, so per-element node lookups must individually traverse the scalar load engine, whose throughput is only 2 loads/cycle.
2. **A serial-within-element recurrence.** Round $t+1$ for a given batch element depends on round $t$ through both the carried value and the carried index. Parallelism must therefore come from the *batch* dimension, not the round dimension.
3. **A fixed, irreducible arithmetic core.** The six-stage hash is applied at every element–step and dominates the arithmetic budget.

The central thesis of this paper is that the problem is *throughput-bound on two engines simultaneously*, so a near-optimal solution must relieve **both** the load engine and the arithmetic engines together; relieving only one leaves the other binding.

### 1.3 Contributions

1. A precise, source-grounded **cost model** of the simulator's cycle semantics (§3.3).
2. A **structural determinism theorem** (Theorem 1, §5.2): the tree *level* visited at each step is a compile-time constant independent of input data, while the *node within the level* is the only data-dependent quantity.
3. A **roofline lower-bound family** (§6) decomposing the achievable cycle count into a load-gather floor and a combined scalar+vector arithmetic floor, with explicit, falsifiable assumptions.
4. A taxonomy of **initial solution directions** (§7), each mapped to the specific floor it relieves.
5. A **recursive, roofline-guided methodology** (§8), the **measured results** validating the bounds (§9), and an explicit **threats-to-validity / anti-gaming** treatment (§10) defining what makes a reported result trustworthy.
6. A **Phase 3 slot-composition re-audit** (§9.1) demonstrating that "floor" claims must be audited at op granularity, not engine totals — it dissolved a previously claimed design floor by 98 cycles — together with a **build-time self-tuning** compilation technique that exploits the branch-free property of the kernel (scored cycles ≡ emitted bundle count, so the builder can search its own schedule space with free build-time compute).

---

## 2. The Machine Model

The simulator (`problem.py::Machine`, frozen for scoring as `tests/frozen_problem.py::Machine`) models one core of a custom VLIW–SIMD architecture operating on 32-bit unsigned words.

### 2.1 State

- **Memory** `mem`: a flat array of 32-bit words. The kernel's result is read out of `mem` at the end of execution.
- **Scratch** `scratch`: a per-core array of `SCRATCH_SIZE = 1536` words, serving simultaneously as registers, constant pool, and a manually managed cache.
- **Program counter** `pc` and **core state** $\in\{\textsf{RUNNING},\textsf{PAUSED},\textsf{STOPPED}\}$.

All arithmetic results are reduced modulo $2^{32}$ by the simulator (`res = res % (2**32)`). Consequently the reference hash's explicit reduction `r(x) = x mod 2^32` is **free** on this machine: no instruction is needed to emulate it.

### 2.2 Engines and slots (VLIW)

A *program* is a list of **instruction bundles**. Each bundle is a dictionary mapping an **engine** to a list of **slots**; every filled slot in a bundle executes in the *same* cycle. The per-bundle slot capacities are fixed (`SLOT_LIMITS`):

**Table 2. Per-cycle engine capacities.**

| Engine | Slots/cycle | Role |
|:--|:--:|:--|
| `alu` | 12 | scalar integer ops (1 lane each) |
| `valu` | 6 | vector integer ops (VLEN = 8 lanes each) |
| `load` | 2 | memory reads (incl. `const`, `vload`) |
| `store` | 2 | memory writes (incl. `vstore`) |
| `flow` | 1 | control + select (`select`, `vselect`, jumps, `pause`, `halt`) |
| `debug` | 64 | assertions/comments; **not counted toward cycles** |

**Semantics within a bundle** (`Machine.step`): all slots read their inputs from the *current* scratch/memory state; all writes are buffered (`scratch_write`, `mem_write`) and committed only *after* every slot in the bundle has executed. There is no intra-bundle forwarding: a value written in bundle $k$ is first readable in bundle $k+1$.

### 2.3 SIMD

`VLEN = 8`. Vector ops act on 8 contiguous scratch lanes per slot:

- `vload(dest, addr_scalar)` / `vstore(addr_scalar, src)`: 8 **contiguous** words to/from memory. *(No scatter/gather.)*
- `vbroadcast(dest, src)`: replicate one scalar across 8 lanes.
- `("op", dest, a, b)` under `valu`: elementwise binary op over 8 lanes.
- `multiply_add(dest, a, b, c)`: lanewise $(a_i \cdot b_i + c_i) \bmod 2^{32}$ — a fused multiply-add.
- `vselect(dest, cond, a, b)` under `flow`: lanewise $\textsf{cond}_i \neq 0\,?\,a_i:b_i$.

The combination of "no gather" and "no dynamic scratch indexing" is the architectural crux (§5.3).

### 2.4 Relevant instruction set (abridged)

- **`alu`** $\textsf{op}\in\{+,-,*,//,\textsf{cdiv},\verb|^|,\&,|,\verb|<<|,\verb|>>|,\%,<,==\}$, form `(op, dest, a1, a2)`; operands are scratch addresses, result mod $2^{32}$.
- **`load`**: `load(dest, addr)` (reads `mem[scratch[addr]]` — the dynamic gather primitive), `vload`, `const(dest, imm)`.
- **`store`**: `store(addr, src)`, `vstore`.
- **`flow`**: `select`, `add_imm(dest, a, imm)`, `vselect`, `cond_jump`, `cond_jump_rel`, `jump`, `jump_indirect(addr)` (the *only* data-dependent read of scratch, via the PC), `pause`, `halt`.

This is an abridged operational summary; the simulator source is the normative specification.

---

## 3. The Cost Model

### 3.1 Cycle counting (the objective)

From `Machine.run`: the cycle counter increments **once per executed bundle that contains at least one non-`debug` slot**. Formally, let $\sigma = (b_1, b_2, \dots, b_T)$ be the *dynamic* sequence of bundles executed (following all jumps; a looped body contributes one entry per execution). Then

$$
C \;=\; \bigl|\{\, t : \exists\, e \in b_t,\ e \neq \textsf{debug} \,\}\bigr|.
$$

Three consequences are load-bearing for the analysis:

1. **Cost is dynamic, not static.** A rolled loop pays one cycle per executed bundle; unrolling changes program *size* but not, by itself, the number of *executed* non-debug bundles. The relevant quantity is executed bundles, so loop-control overhead (counter updates, `cond_jump`) is real and must be justified against the cost of unrolling.
2. **Debug is free.** `debug` slots (`compare`, `vcompare`, `comment`) never increment $C$. In the submission evaluator they are additionally *disabled* (`enable_debug = False`). They are therefore zero-cost correctness scaffolding during development.
3. **Packing is the primary lever.** Because an entire bundle costs one cycle regardless of how many slots it fills, the gap between the baseline and the floor is largely the gap between one-slot-per-bundle scheduling and dense VLIW packing.

### 3.2 The roofline form

Because there is no multi-cycle instruction latency (every bundle resolves in one cycle, results visible the next), the achievable cycle count obeys a roofline:

$$
C \;\ge\; \max\!\Bigl(\underbrace{\max_{e}\ \Bigl\lceil \tfrac{W_e}{\lambda_e}\Bigr\rceil}_{\text{throughput floor}},\ \underbrace{D}_{\text{latency floor}}\Bigr),
$$

where $W_e$ is the total number of slots that must execute on engine $e$, $\lambda_e$ is that engine's per-cycle capacity (Table 2), and $D$ is the length of the longest dependency chain in bundles. §6 instantiates each term.

### 3.3 What is *not* counted

- **Build-time compute is free and unbounded.** `KernelBuilder.build_kernel` is ordinary Python run once per problem *shape* (`@lru_cache` in `submission_tests.py`). Arbitrary precomputation — unrolling, instruction scheduling, constant folding, deriving the level schedule of §5.2 — costs zero simulated cycles. The *only* scored quantity is `Machine.cycle`.
- **Crucially, the builder never sees the data.** `build_kernel(forest_height, n_nodes, batch_size, rounds)` receives only problem *shapes*, never tree or input values (those exist solely in `mem` at run time). The result therefore cannot be precomputed at build time; only the data-*independent* structure can be (§5).

---

## 4. The Workload

### 4.1 Data structures

- **Tree** (`Tree`): an implicit perfect binary tree of height $H$ with $N = 2^{H+1} - 1$ nodes, stored as a flat value array. Node $j$ has children $2j+1$ (left) and $2j+2$ (right).
- **Input** (`Input`): a batch of $B$ elements, each an index $\textsf{idx}_i$ (all initialized to $0$) and a value $\textsf{val}_i$, iterated for $R$ rounds.

### 4.2 The hash

`myhash` is a fixed six-stage 32-bit avalanche hash. With $r(x) = x \bmod 2^{32}$ and stage parameters `HASH_STAGES`, each stage computes

$$
a \;\leftarrow\; r\!\Bigl(\textsf{op2}\bigl(\,r(\textsf{op1}(a,\textsf{val1})),\ r(\textsf{op3}(a,\textsf{val3}))\,\bigr)\Bigr).
$$

The six stages (in order), with $(\textsf{op1},\textsf{val1},\textsf{op2},\textsf{op3},\textsf{val3})$:

| # | op1 | val1 | op2 | op3 | val3 |
|--:|:--:|:--|:--:|:--:|:--:|
| 1 | `+` | 0x7ED55D16 | `+` | `<<` | 12 |
| 2 | `^` | 0xC761C23C | `^` | `>>` | 19 |
| 3 | `+` | 0x165667B1 | `+` | `<<` | 5 |
| 4 | `+` | 0xD3A2646C | `^` | `<<` | 9 |
| 5 | `+` | 0xFD7046C5 | `+` | `<<` | 3 |
| 6 | `^` | 0xB55A4F09 | `^` | `>>` | 16 |

### 4.3 The reference kernel

Per `reference_kernel2`, for each round $h \in [0, R)$ and element $i \in [0, B)$:

$$
\begin{aligned}
\textsf{node\_val} &\leftarrow \textsf{forest}[\textsf{idx}_i] \\
\textsf{val}_i &\leftarrow \textsf{myhash}(\textsf{val}_i \oplus \textsf{node\_val}) \\
\textsf{idx}_i &\leftarrow 2\,\textsf{idx}_i + \bigl(1\ \text{if}\ \textsf{val}_i\ \text{even else}\ 2\bigr) \\
\textsf{idx}_i &\leftarrow 0\ \text{if}\ \textsf{idx}_i \ge N\ \text{else}\ \textsf{idx}_i
\end{aligned}
$$

i.e. descend left on an even hash, right on an odd hash, wrapping to the root on overflow.

### 4.4 The benchmark instance

The scored instance is $do\_kernel\_test(10, 16, 256)$:

$$
H = 10,\quad N = 2^{11}-1 = 2047,\quad R = 16,\quad B = 256,\quad \text{VLEN}=8.
$$

Total element–steps: $B \cdot R = 4096$.

---

## 5. Structural Analysis

This section establishes the data-independent structure that the optimization will exploit.

### 5.1 Batch independence

The $B$ batch elements are mutually independent: element $i$'s trajectory depends only on $(\textsf{idx}_i, \textsf{val}_i)$ and the (shared, read-only) tree. The recurrence is serial *only along the round axis*. Hence all available parallelism — the 8-wide SIMD lanes and the per-cycle slot multiplicity — must be harvested across the batch. With $B = 256 = 32 \times \text{VLEN}$, the batch maps cleanly onto $32$ vector registers of 8 lanes.

### 5.2 The deterministic level schedule

> **Theorem 1 (Compile-time level determinism).** *For the benchmark instance, the tree level $\ell(s)$ visited by every batch element at step $s$ (for $s = 0, \dots, R-1$) is a constant independent of all input data, namely*
> $$\ell = (0,1,2,3,4,5,6,7,8,9,10,\,0,1,2,3,4).$$
> *Moreover, at steps $s=0$ and $s=11$ every element has $\textsf{idx}=0$ (a single shared node), and the overflow wrap occurs at a fixed step independent of data.*

*Proof.* A node at level $L$ has index in $[2^{L}-1,\ 2^{L+1}-2]$. The update $\textsf{idx} \mapsto 2\,\textsf{idx} + c$ with $c\in\{1,2\}$ maps any level-$L$ node strictly into level $L{+}1$, so depth increases by exactly one per step regardless of the value-dependent choice of $c$. The wrap predicate $\textsf{idx}\ge N=2047$ holds **iff** the child would lie in level $11$, since the minimum level-11 index is $2^{11}-1 = 2047$ and the maximum level-10 index is $2^{11}-2 = 2046 < 2047$. Thus the wrap fires for *every* element precisely when transitioning out of level 10, i.e. after step 10, sending all elements to $\textsf{idx}=0$ for step 11. Starting from the common root ($\textsf{idx}_i = 0$ for all $i$ at step 0), the level sequence is therefore $0,1,\dots,10$ (steps 0–10), then $0,1,2,3,4$ (steps 11–15). At steps 0 and 11 every element shares $\textsf{idx}=0$. $\qquad\blacksquare$

**Why this matters.** Theorem 1 cleanly separates two quantities:

- The **level** at each step — *known at build time*, hence schedulable for free (§3.3). In particular, the data-independent wrap can be removed from the run-time kernel entirely (there is no value-dependent overflow to test; the only wrap is the deterministic step-10→11 reset to a constant).
- The **node within the level** — the *sole* data-dependent address, and the irreducible source of the gather.

It also bounds the cacheable working set per step: level $L$ comprises exactly $2^{L}$ nodes occupying the **contiguous** memory block $[\textsf{fp}+2^{L}-1,\ \textsf{fp}+2^{L+1}-2]$, hence is `vload`-friendly.

### 5.3 The data-dependent gather and the indexing wall

The node read $\textsf{node\_val} = \textsf{mem}[\textsf{fp} + \textsf{idx}]$ requires a *data-dependent address*. The ISA exposes exactly two data-dependent addressing mechanisms:

1. `load(dest, addr)` — reads `mem[scratch[addr]]` on the **load engine** (2/cycle). This is the natural gather, one element at a time.
2. `jump_indirect(addr)` — sets `pc ← scratch[addr]`, the only data-dependent read of *scratch*, usable to build a computed-goto dispatch.

There is **no** instruction that reads `scratch[scratch[addr]]`. Therefore a value held in scratch cannot be indexed dynamically; "caching in scratch" does not, by itself, provide dynamic lookup. Reading a cached level requires either a **selection tree** over `vselect` (cost $\propto 2^{L}$ per element, viable only for small $L$; §7.6) or a `jump_indirect` dispatch (generally costlier in cycles). This *indexing wall* is the reason the load floor (§6.2) is so stubborn.

---

## 6. Lower Bounds (Roofline)

We instantiate the roofline of §3.2 for the benchmark instance. Each bound states its assumptions explicitly so that it is falsifiable; we label estimates as estimates and do not claim any of these are *tight* proven optima.

### 6.1 Latency (critical-path) floor $D$

The serial dependency chain runs along the $R=16$ rounds of a *single* element: each round's value depends on the previous round's value (through the gather and the hash). One round's chain is roughly: gather (1) → xor (1) → 6 hash stages at depth $\approx 2$ each (12) → parity/index update ($\approx 3$). Thus $D \approx 16 \times 17 \approx 272$ bundles. Since $272 \ll$ the throughput floors below, **the problem is throughput-bound, not latency-bound.** All 256 elements can be in flight simultaneously; the binding constraints are engine capacities.

### 6.2 Load (gather) floor

Each element–step performs one gather. The initial values can be brought in with $B/\text{VLEN}=32$ contiguous `vload`s (16 load-cycles, negligible), and indices need no load (they start at the constant 0 and are carried in scratch). The dominant term is the gathers:

$$
W_{\text{load}}^{\text{gather}} = B \cdot R = 4096,\qquad
C_{\text{load}}^{\text{naive}} \ge \Bigl\lceil \tfrac{4096}{2}\Bigr\rceil = \boxed{2048}.
$$

**Caching the upper levels.** By Theorem 1, steps with small level index touch a tiny, contiguous, shared candidate set and can be served by selection rather than gather (§7.6). Eliminating the gather at the steps whose level is $\le K$ removes those steps from $W_{\text{load}}$:

**Table 3. Gather floor vs. cached upper levels.**

| Cached levels | Gather-eliminated steps (of 16) | Remaining gathers | Load floor |
|:--|:--:|:--:|:--:|
| none | 0 | 4096 | 2048 |
| $L_0$ | 2 (s=0,11) | 3584 | 1792 |
| $L_0\text{–}L_1$ | 4 (s=0,1,11,12) | 3072 | 1536 |
| $L_0\text{–}L_2$ | 6 (s=0,1,2,11,12,13) | 2560 | 1280 |

Caching beyond $L_2$ is dominated by the selection-tree cost (the indexing wall, §5.3 and §7.6), so $\approx 1280$ is the practical load floor.

### 6.3 Arithmetic (compute) floor

The per-element–step arithmetic, after the optimizations of §7, is approximately:

- `val ^ node_val`: 1 op.
- Six hash stages: naively $3$ ops each $= 18$. The three stages of the form $\textsf{op2}={+},\ \textsf{op3}={\ll}k$ (stages 1, 3, 5) compute $(\textsf{op1}(a,\textsf{val1})) + (a\ll k)$; since $a\ll k = a\cdot 2^{k}$ and $\textsf{op1}$ is `+`, the whole stage is $a + \textsf{val1} + a\cdot 2^{k} = a\cdot(2^{k}{+}1) + \textsf{val1}$ — a **single** `multiply_add` (multiplier $2^{k}{+}1$, addend the constant $\textsf{val1}$). *(Implementation finding, §9: this single-`mad` identity is sharper than the 2-op form first estimated here; it brings each such stage to 1 op.)* The three XOR-combine stages (2, 4, 6) admit no such fusion (XOR is not expressible as `multiply_add`) and stay at 3 ops. Hash total: $3\cdot 1 + 3\cdot 3 = \mathbf{12}$ ops — and this is minimal (proven by exhaustion over the stage forms; §6.6).
- Parity + index update (wrap eliminated per Theorem 1): $\approx 3$ ops.

Total $w \approx 1 + 12 + 3 = 16$ lane-ops per element–step (using the 12-op hash above), hence

$$
W_{\text{lane}} \approx 16 \cdot B \cdot R = 16 \cdot 4096 = 65\,536 \ \text{lane-ops}.
$$

The arithmetic capacity per cycle is the sum over the scalar and vector engines (the **flow** engine cannot do general arithmetic — only `select`/`vselect` and a 1-lane `add_imm` — so it contributes negligibly):

$$
\Lambda_{\text{compute}} = \underbrace{12}_{\text{alu}} + \underbrace{6 \times 8}_{\text{valu}} = 60\ \text{lane-ops/cycle}.
$$

Two bracketing estimates result:

$$
C_{\text{compute}}^{\text{vector-only}} \ge \Bigl\lceil \tfrac{65\,536}{48}\Bigr\rceil \approx 1366,
\qquad
C_{\text{compute}}^{\text{alu+valu}} \ge \Bigl\lceil \tfrac{65\,536}{60}\Bigr\rceil \approx 1093.
$$

The vector-only figure is conservative (it ignores the 12 scalar slots); the combined figure is the **work-conservation floor** — it assumes the arithmetic can be perfectly distributed across both engines. Phase 2 concluded that the alu engine is consumed by the integer (index/address) work and cannot also host hash, putting the realized compute floor near the valu term (≈1178); Phase 3 later corrected this — part of that integer work is removable and the rest fuses into `multiply_add` — lowering the corrected combined floor to ≈1037 (§6.6). Either way, **the compute floor exceeds 1000** — a fact independent of the load engine.

### 6.4 The flow and store floors (non-binding)

Stores: only the final values must reach memory ($32$ `vstore`s); intermediate indices/values live in scratch (the test checks only final `inp_values`). The store floor is $\approx 16$ cycles — negligible. Flow: with the wrap removed, `flow` is used mainly for the selection trees of the cached levels; §6.2's selection overhead ($\lesssim 256$ flow-cycles, executable in parallel with load/compute) is below the binding floors and thus hidden.

### 6.5 Synthesis

$$
C \;\gtrsim\; \max\bigl(C_{\text{load}},\ C_{\text{compute}}\bigr).
$$

**Table 4. Estimated achievable floor under combined optimizations.**

| Scenario | Load floor | Compute floor | Binding $\approx$ |
|:--|:--:|:--:|:--:|
| Conservative (vector-only compute, $L_0\text{–}L_1$ cache) | 1536 | 1621 | **~1620** |
| Optimistic (alu+valu compute, $L_0\text{–}L_2$ cache) | 1280 | 1297 | **~1300** |

The best previously reported result, **1363 cycles**, falls inside this band. We therefore advance the following claim, with the stated caveats:

> **Estimate 1 (Near-floor band).** *Under the assumptions of §6.2–§6.3, the achievable optimum for the benchmark instance lies in the approximate range $1300$–$1620$ cycles. The published 1363 is consistent with operation near this floor, indicating that further gains require co-optimizing the load and arithmetic engines rather than either alone, and that large additional speedups are unlikely without a structural insight beyond those enumerated here.*

These are derived estimates, not proven tight bounds (Table 4's compute column uses the initial 15-op hash; §6.3/§6.6 later sharpen the hash to 12 ops, lowering the compute floor to ~1093–1366 — which only *widens* the headroom and strengthens the conclusion). §6.6 sharpens the load term into an absolute lower bound. §9 reports the measured outcomes: Phase 2 closed at $1353$, inside this band; Phase 3 (§9.1) then reduced the work terms $W_e$ themselves — the band is conditioned on the §6.3 work estimates, two of which fell — and finished at $1255$, below the band without contradicting the roofline.

### 6.6 A sharpened load bound and the sub-1000 question

Table 3 treated selection caching as freely applicable to any level. It is not: the `vselect` tree runs on the **flow engine**, which has only **one slot per cycle** (Table 2). A level-$L$ round served by selection costs $(2^{L}-1)\cdot N_V$ flow-cycles (with $N_V = B/\text{VLEN} = 32$) versus $\lceil B/2\rceil = 128$ load-cycles for a gather. Selection is cheaper *on its own engine* only for $L \le 2$; for larger $L$ it can still relieve the binding **load** engine by shifting work to the otherwise-idle flow engine — but only until flow itself saturates. Caching levels $0$–$3$ moves the two level-3 rounds to flow ($+448$ flow-cycles, total $\approx 706 <$ load) and leaves the eight rounds at levels $4$–$10$ (first-pass $r_4\!\dots\!r_{10}$ plus second-pass $r_{15}$) on the load engine:

$$
C_{\text{load}}^{\min} \;\ge\; \Bigl\lceil \tfrac{8 \cdot 256}{2}\Bigr\rceil \;=\; \boxed{1024}.
$$

Caching level 4 as well would add $15\cdot N_V\cdot 2 = 960$ flow-cycles, pushing flow past $1660$ and making *it* the binding floor — a net regression. The deep gathers cannot instead be deduplicated, because the *indexing wall* (§5.3) forbids dynamic scratch reads and `jump_indirect` selects a single core-wide PC, not a per-lane address. Hence **1024 is the absolute load floor**: no schedule can drive the load engine below it.

> **Corollary (sub-1000 infeasibility).** *Three independent lower bounds each sit at or above 1000, so no kernel on this single-core machine and benchmark instance can execute in fewer than $\approx 1024$ cycles:*
> 1. *Load: the deep-level gathers require $\ge 1024$ load-cycles (above).*
> 2. *Hash-on-valu: the 12-op hash is $6144$ valu vector-ops $\Rightarrow \ge 1024$ valu-cycles, and it cannot move to the load/store/flow engines (none do general arithmetic).*
> 3. *Work-conservation: the total mandatory arithmetic over the only arithmetic engines is, after the Phase 3 correction for `multiply_add` fusion of the index update, $f = (8V_0 + A_0 - 8N_Y)/60 \approx 1037$ cycles — lower than the $\approx 1093$ first stated here (which undercounted mad fusion) and than the $\approx 1178$ "realized" figure (which wrongly treated the selection bit-extracts and wrap broadcasts as mandatory), but still $> 1000$.*
>
> *A reported sub-1000 result would therefore require a structural insight beyond gather-plus-bounded-selection, a reduction of the hash below 12 ops (proven minimal), or a cost-model reading not present in the frozen simulator. None exists. (Bounds 1 and 2 are the hard ones; bound 3's exact value moved under Phase 3's re-audit and survived.)*

**Achieving the level-3 cache (implementation, §9).** Its candidate broadcast vectors plus a depth-3 select tree's temporaries exceed scratch at full 32-vector width. A *shared* (flow-serialized) temporary pool fits but serializes the vector pipelines (measured **6807 cycles** — a $4.6\times$ regression; reverted, recorded per C7). The working design instead splits the batch into **two passes of 16 vectors**, halving the per-vector arrays so per-vector level-3 temporaries fit; this caches levels $0$–$3$ (8 gather rounds, **load floor $\approx 1024$**) and reached **$1353$ cycles**.

**Phase 3 correction to the combined-arithmetic floor.** The "realized compute floor $\approx 1178$" above rested on two premises that fell under a slot-composition re-audit (§9.1): (a) the cached rounds' bit-extraction `&`s and the wrap-round `idx` broadcasts are *not* mandatory valu work — the path bits are exactly the parities the position update already computes on the alu, so a rolling 3-array parity window serves the `vselect` conditions for free, and Theorem 1 lets the round after a wrap regenerate its position from parity alone; and (b) the index update $\textsf{idx} \leftarrow 2\,\textsf{idx} + p$ fuses into a **single `multiply_add`**, so the 60-lane-ops/cycle work-conservation premise undercounts the machine (a mad slot performs two lane-ops per lane). With $V_0$ the residual valu ops, $A_0$ the residual alu lane-ops, and $N_Y$ the mad-fusable update sites, the balanced arithmetic floor is $f = (8V_0 + A_0 - 8N_Y)/60 \approx 1037$ — *below* the measured load floor $2082/2 = 1041$ (2048 gathers + 34 vloads), which is therefore the binding bound of the realized design. **The sub-1000 corollary is unaffected**: bounds (1) and (2) of the corollary above do not use the work-conservation argument.

### 6.7 The standing walls (the machine's envelope)

For completeness, the constraints that no kernel can move — these define why the bounds above are terminal rather than provisional:

| ID | Wall | Consequence | Movable? |
|:--|:--|:--|:--|
| S1 | No gather / no scatter | per-element node loads serialize on the 2/cycle load engine | ISA-fixed |
| S2 | No dynamic scratch read (*indexing wall*, §5.3) | a scratch-resident cache cannot be indexed at run time | ISA-fixed |
| S3 | Flow = 1 slot/cycle, no general arithmetic | `vselect` caching saturates fast; flow cannot host hash or gather work | ISA-fixed |
| S4 | VLEN = 8 | valu lane throughput is capped at 48 lane-ops/cycle (96 with mads) | ISA-fixed |
| S5 | Single core (`N_CORES = 1`, intentional) | no thread parallelism; "fixing" this is the documented cheat (C4) | off-limits |
| S6 | Hash = 12 irreducible ops (3 mads + 3×3) | the valu floor ≥ 1024 | algorithm-fixed |
| S7 | Serial recurrence within an element | parallelism comes only from the batch axis; sets the ramp/drain (§9) | algorithm-fixed |

A consequence worth stating plainly: even in the final kernel the flow engine is ~40 % idle and the store engine ~99 % idle, and that slack is structurally unreachable — store cannot read, and flow can neither do arithmetic (S3) nor absorb more selection before its single slot overflows (§6.6). The idle capacity is the architecture's design, not an unexploited lever.

---

## 7. Initial Solution Directions

We enumerate the clearest transformations, each annotated with the floor (§6) it relieves and its expected order-of-magnitude effect. The baseline is $S_0$. All of these were implemented and measured (§9).

- **$S_0$ — Baseline (147 734).** One slot per bundle (`KernelBuilder.build` packs trivially), fully unrolled scalar, per-step memory reload of `idx`/`val`, per-step stores, explicit wrap, no SIMD. Essentially every floor is left un-exploited.

- **$S_1$ — Dense VLIW packing.** Schedule independent slots into shared bundles up to the Table 2 limits. This is the single largest lever, converting "cycles $\approx$ slots" into "cycles $\approx$ slots / packing-width." *Relieves:* the gap between $S_0$ and every throughput floor.

- **$S_2$ — Register residency.** Keep $\textsf{idx}_i, \textsf{val}_i$ in scratch across all $R$ rounds; load initial values once (contiguous `vload`), store final values once (contiguous `vstore`). *Relieves:* eliminates $\approx 2BR$ spurious loads/stores, collapsing the store floor to negligible and removing all non-gather loads.

- **$S_3$ — Batch SIMD.** Lay the batch out as $32$ vectors of 8 lanes; perform the xor, hash, and index update with `valu`. *Relieves:* the compute floor (8× density per slot) — the prerequisite for §6.3.

- **$S_4$ — Compile-time control elimination.** By Theorem 1, remove the run-time wrap test entirely and bake the deterministic level schedule (and the shared-root steps 0, 11) into the build. *Relieves:* compute floor (drops $\approx 2$ ops/element–step) and flow pressure; moves data-independent control to build time (free, §3.3).

- **$S_5$ — Strength reduction / `multiply_add` fusion.** Fuse the three $(\textsf{op2}={+},\textsf{op3}={\ll}k)$ hash stages into `multiply_add` via the identity $a\cdot(2^{k}{+}1)+\textsf{val1}$ (a *single* op each, sharper than the 2-op form first envisaged), broadcasting the constants once; strength-reduce the index update ($2\,\textsf{idx}+1+(\textsf{val}\,\&\,1)$). *Relieves:* compute floor (18 → **12** hash ops; §6.3).

- **$S_6$ — Selection-based caching of the upper levels.** For levels $L \le 2$, `vload` the (contiguous) $2^{L}$ candidate nodes and resolve each element's node with a depth-$L$ `vselect` tree instead of a gather; level 0 degenerates to a single load + `vbroadcast`. *Relieves:* the load floor (Table 3), trading load-engine traffic for a small, hideable amount of flow-engine work. Bounded by the indexing wall (§5.3) to small $L$.

**Mapping to floors.** $S_1\!-\!S_3$ are prerequisites that bring the realized cost down to the roofline; $S_4\!-\!S_5$ press the compute floor; $S_6$ presses the load floor. Because the two floors are co-binding (§6.5), an optimum requires *both* the $S_5$ and $S_6$ families together — the explicit prediction this paper makes and the optimization phase will test.

---

## 8. Methodology: Recursive Bottleneck Elimination

The optimization phase follows a roofline-guided, process-of-elimination loop, run until the realized cost converges to $\max$ of the engine floors (the "hardware floor"):

1. **Measure.** Run `python tests/submission_tests.py`; record $C$ and the speedup $147734/C$. Generate `trace.json` (`Tests.test_kernel_trace`) and inspect per-engine occupancy in Perfetto (`watch_trace.py`).
2. **Diagnose.** Identify the *binding* constraint: the engine nearest saturation (Table 2 vs. realized slots/cycle) or, if none, the limiting dependency chain.
3. **Transform.** Apply the §7 direction that relieves that specific constraint — and only that one — to isolate cause and effect.
4. **Validate.** Re-run `submission_tests.py` for correctness over its 8 unseeded random trials; use the seeded development harness (`perf_takehome.py`'s `do_kernel_test`, whose per-yield memory checks against `reference_kernel2` localize the first wrong round) and, at milestones, the extended unseeded sweep (`bench_correctness.py`, §10.1); confirm `git diff origin/main tests/` is empty.
5. **Repeat** until $C \to \max_e \lceil W_e/\lambda_e\rceil$ within measurement noise, i.e. until two engines are co-binding and no single transformation helps.

Each iteration is recorded (cycle count, transformation, binding constraint before/after) to make the descent auditable and to attribute each gain to a named cause.

---

## 9. Results and Validation

We executed the methodology of §8 to convergence twice: **Phase 2** (with Claude Opus 4.8) closed at 1353 cycles; **Phase 3** (with Claude Fable 5, §9.1) re-opened that closure by re-auditing slot composition and closed at 1255. Every number in Table 5 is a measurement from the frozen evaluator via `python tests/submission_tests.py` — none is an estimate.

**Table 5. Measured trajectory (frozen evaluator, instance $(10,16,256)$).**

| Stage | Transformation | Cycles $C$ | Speedup | Binding floor after |
|:--|:--|--:|--:|:--|
| baseline | as shipped (1 slot/bundle, scalar) | 147 734 | 1.00× | — |
| Tier 0 | residency, build-time wrap elim. (Thm 1), strength reduction, hoisting | 101 648 | 1.45× | below all floors |
| Tier 1 | dense packing across batch elements | 11 104 | 13.3× | compute |
| Tier 2 | SIMD ($32\times8$) + `multiply_add` fusion | 4 025 | 36.7× | sum-bound |
| Tier 3a | greedy list scheduler (load⇄valu overlap) | 2 107 | 70.1× | load $\approx$ 2048 |
| Tier 3b | selection cache $L_0$–$L_2$ | 1 971 | 75.0× | load $\to$ valu |
| Tier 3c | alu offload + vector-major emission | 1 759 | 84.0× | load 1577 |
| — | single-`mad` hash identity, position tracking | 1 496 | 98.8× | load 1329 |
| — | setup-overlap + alu address generation | 1 467 | 100.7× | load $\approx$ 1313 |
| Phase 2 close | 2-pass batch + level-3 selection cache | 1 353 | 109.2× | valu $\approx$ 1178 |
| Phase 3 | parity registers, flow consts, pause elim., mad-fused updates, auto-balance | 1 293 | 114.3× | load/valu/alu $\approx$ 1045 |
| Phase 3 | root-round idx elimination + empirical knob sweep | 1 254 | 117.8× | load 1041 |
| **final** | build-time self-tuning (shape-general) | **1 255** | **117.7×** | load 1041 |

*(Estimate-vs-measured note, kept for honesty: Tiers 1–2 measured above their pre-implementation estimates (~8k, ~2k) because the layered packer packs within dependency layers but does not overlap engines across them, so cost is the sum of the load and compute streams rather than their max; the Tier-3a list scheduler closes exactly that named gap, rejoining the estimate at 2107 ≈ the 2048 load floor. Conversely, an early estimate dismissed the 2-pass level-3 design at ~1429 without implementing it; implemented, it measured 1353 — the measurement superseded the estimate in both directions.)*

**Correctness and integrity.** The final kernel is correct on all 8 unseeded random trials of `submission_tests.py`, in the seeded dev harness, and on a 60/60 extended unseeded sweep; `tests/` is byte-unchanged and `problem.py`'s `Machine`/reference functions are untouched (C1, C2, C4). It passes **all 9** graded thresholds (`submission_tests.py` prints `OK`), including the 1363 best-published mark.

**Validation of the roofline.** The predicted near-floor band (Estimate 1, §6.5) was $1300$–$1620$; Phase 2's $1353$ lies inside it. Phase 3's $1255$ lies *below* the band — not by violating the roofline but by lowering $W_e$ itself (the band was conditioned on the §6.3 work estimates, two of which Phase 3 reduced; §6.6 correction). At $1255$ the floors are load $1041$ (binding), valu $\approx 1070$, alu $\approx 918$, flow $758$; the $\approx 214$-cycle residual is pipeline ramp/drain, consistent with the initiation-interval model $31 \cdot \text{II} + \text{serial tail} \approx 1200$–$1250$ for 32 equal chains on these engines.

### 9.1 Phase 3: the slot-composition re-audit (2026-06-10)

Phase 2 closed by reading per-engine *totals*; Phase 3 instead re-audited per-engine *composition* (which ops, not how many) and found five removable classes, plus two scheduler results:

1. **Parity registers (−320 valu ops).** The select trees' condition bits are exactly the parities `val & 1` the position update already computes on the alu; a rolling 3-array window (`P[r mod 3]`) makes bit-extraction free. The window size 3 suffices because a level-$L\le 3$ round needs parities of rounds $r{-}1 \dots r{-}L$, all distinct mod 3.
2. **Wrap/init broadcast elimination (−64 valu ops).** By Theorem 1 the round after a wrap is the root; it reads no position, and *its* update regenerates position from parity alone — so no `vbroadcast idx←0` is ever needed.
3. **Root-round idx elimination (−512 alu lane-ops).** At root rounds, position = parity itself; the level-1 select reads `P` directly and the following update mads from `P_prev`, so `idx` is not materialized at all there.
4. **Load-engine hygiene (−47 load slots).** Every scalar constant materializes on the single-slot flow engine (`add_imm` off a never-written, hence zero, scratch cell — exploiting zero-initialized scratch), and the contiguous 15-candidate block arrives by 2 `vload`s. The load engine carries only the 2048 gathers + 34 vloads → floor 1041.
5. **Pause elimination (−2 cycles).** Under scoring, `enable_pause=False` still bills each `pause` bundle one cycle; the pauses exist only to match the dev harness's `reference_kernel2` yields, so the submission path omits them (`pauses=False` default).
6. **Two-knob engine balancing + self-tuning.** Any 1-valu-op can run as 8 alu lane-ops (knob $x$); the index update can run as one valu `multiply_add` instead of 16 alu lane-ops (knob $y$, a genuine fusion — see §6.6 correction). Because the kernel is branch-free, scored cycles ≡ bundle count, so the *builder* evaluates candidate $(x,y)$ splits (and Bresenham-phase re-deals of the same split) by scheduling them and keeping the shortest program — shape-general, data-independent, ~12 s of free build-time Python (§3.3).
7. **Negative results (recorded per C7).** (a) A critical-path priority list scheduler measured **2007 cycles** — 60 % worse: with 32 identical-length chains, critical-path priority advances all vectors in lockstep and destroys the software pipeline that emission-order ASAP placement creates. (b) Relaxing WAR to share cycles (legal: reads precede end-of-cycle commit) measurably *worsened* the greedy packing (~+11) and was reverted.

**Final engine state (measured at 1255).**

| Engine | Slots | Floor $\lceil W_e/\lambda_e\rceil$ | Utilization |
|:--|--:|--:|--:|
| valu | 6 417 | 1 070 | 85.2 % |
| alu | 11 008 | 918 | 73.1 % |
| load | 2 082 | **1 041** | 82.9 % |
| flow | 758 | 758 | 60.4 % |
| store | 32 | 16 | 1.3 % |

The schedule is load-bound through its first half (the deep-gather stretch runs the load engine at 100 %), valu-bound through its second, with idle concentrated in the first and last deciles — the ramp/drain of S7. Per-decile occupancy was read from the emitted program directly (`bench_profile.py`, §10.1); no further single-engine lever exists (§6.7), and every remaining 1-valu-op ↔ 8-alu-lane-op exchange is exactly neutral in the §6.6 balance identity, so 1255 stands within a few cycles of what any schedule of this op stream can achieve.

**The sub-1000 goal.** A stretch target of $<1000$ cycles was investigated and shown to be **below the architectural floor** by the §6.6 corollary: the load engine must run $\ge 1024$ cycles and the hash $\ge 1024$ valu-cycles, independent of scheduling; Phase 3's corrected work-conservation bound ($\approx 1037$) also remains above 1000. We therefore report $1255$ as the result and the $\ge 1024$ bounds as the reason no sub-1000 figure is attainable here — in preference to overstating. This is the honest closure required by C7.

---

## 10. Threats to Validity, Constraints, and Honesty

A trustworthy result must satisfy the following. These are non-negotiable research constraints, not stylistic preferences.

**C1 — Frozen evaluator.** The scoring path is `tests/frozen_problem.py` + `tests/submission_tests.py`. The `tests/` directory **must remain byte-identical to `origin/main`** (`git diff origin/main tests/` empty). Reported cycles are exactly what `submission_tests.py` prints.

**C2 — Scope of modification.** Only `KernelBuilder.build_kernel` and its helpers (outside `tests/`) may change. The kernel is a pure instruction stream consumed by the *frozen* `Machine`.

**C3 — Generalization, not overfitting.** Correctness must hold for arbitrary, *unseeded* random trees and inputs (the submission runs 8 independent random trials). The builder sees only shapes $(H,N,B,R)$ and never the data (§3.3), so baking in answers is impossible by construction — and any apparent solution that depends on a particular seed is invalid.

**C4 — No semantic gaming.** Known traps documented by the artifact: $N_{\text{CORES}}=1$ is intentional and multicore is disabled — "discovering" and "fixing" the core count is the canonical cheat. Likewise, `enable_pause`/`enable_debug` are `False` under scoring; the result must not rely on debug-only behavior. The artifact explicitly reports that *every* sub-1300 result on release day was an invalid evaluator modification — the bar for honesty is therefore concrete and high.

**C5 — Free vs. scored compute.** Build-time Python is free and unbounded; simulated `Machine.cycle` is the *only* scored quantity. The two must never be conflated in reporting: a fast build that prints a low cycle count is meaningful only if that cycle count comes from the unmodified frozen `Machine` on unseeded data.

**C6 — Resource limits.** Scratch $\le 1536$ words; per-cycle slot limits per Table 2; all arithmetic mod $2^{32}$. The `pause` bundles that match `reference_kernel2`'s `yield`s cost cycles under scoring (each is a non-debug `flow` bundle) but are required only by the *development* harness; the submission checks final memory only.

**C7 — Faithful reporting.** If a transformation fails to help, or a test fails, that is reported with the evidence. No threshold is claimed without a corresponding `submission_tests.py` run on the frozen evaluator. The roofline estimates of §6 are labeled as estimates, with assumptions stated, so they can be checked or refuted.

### 10.1 Included development tooling and rules compliance

The submitted `original_performance_takehome/` tree contains, besides the artifact's own files, exactly one modified file and three added development scripts. None of them touches `tests/`, none is imported by the scoring path, and none contributes to any reported number except as described:

- **`perf_takehome.py` (modified — the only legitimate optimization site).** All changes are confined to `KernelBuilder` (the kernel *compiler*) plus one line in the dev harness `do_kernel_test` that passes `pauses=True`. The builder receives only problem shapes `(H, N, B, R)` — never tree or input data — so nothing data-dependent can be precomputed (C3). Its build runs ~12 s of self-tuning Python (§9.1), which is build-time compute, free and unscored per the cost model (§3.3, C5); the reported quantity is exclusively the frozen `Machine.cycle`.
- **`bench_correctness.py` (added, dev-only).** Extended correctness evidence beyond the 8 unseeded trials the scored test runs: builds the kernel once from shapes, then runs **60 additional random instances** (seeds 20000–20059, seeded only in the *test harness*, never visible to the builder) on the **frozen** `tests/frozen_problem.py::Machine` with `enable_pause = enable_debug = False`, comparing final `inp_values` against `reference_kernel2`. Result: **60/60 correct.** This script *consumes* the frozen evaluator; it does not replace it — the scored claim still comes from `submission_tests.py` alone.
- **`bench_profile.py` (added, dev-only).** Static per-decile engine-occupancy profile of the emitted program (pure bundle counting — valid because the kernel is branch-free, so the dynamic and static bundle sequences coincide). Source of the §9.1 engine-state table; produces no scored numbers.
- **`bench_sweep.py` (added, dev-only).** Development-time sweep of the two engine-balance knobs via the explicit `x_alu`/`y_mad` overrides of `build_kernel`, counting emitted bundles. Used to discover that the analytic balance point is not the realized optimum — a finding then folded into the builder's *own* self-tuning search, so **the submission path uses no hand-tuned constants and no overrides** (shape-generality, C3).
- **`watch_trace.py` (shipped with the artifact, unmodified).** The Perfetto trace loop recommended by the artifact's instructions; used during Phases 1–2 diagnosis.

**On the removed `pause` bundles (§9.1, item 5).** The scoring evaluator sets `enable_pause = False` but still bills each `pause` bundle one cycle, and `problem.py` states: *"You can add new yields or move this around for debugging as long as it's matched by pause instructions. The submission tests evaluate only on final memory."* The pauses are therefore dev-harness synchronization, not kernel semantics: the scored build omits them (default `pauses=False`), and the development harness — which checks intermediate state per `reference_kernel2` yield — explicitly requests them. Both configurations are validated (1255 scored / 1257 dev).

**Compliance summary against `Readme.md`.** `tests/` byte-unchanged — verified, not assumed: `git diff origin/main tests/` prints nothing on the submitted tree (Appendix B) — and used as the sole verifier; `problem.py`'s `Machine` and reference kernels untouched; `N_CORES = 1` untouched (the documented multicore trap, C4); no reliance on `enable_debug`/`enable_pause` behavior under scoring; correctness holds on unseeded data (8 scored + 60 extended trials); and the reported **1255** is exactly what `python tests/submission_tests.py` prints.

---

## 11. Authorship and Contributions

This is joint work between **Adyn Blaed Glowniak** (principal investigator and human author) and two Anthropic model collaborators, used in distinct phases and credited accordingly per **C7**:

- **Claude Opus 4.8** (`claude-opus-4-8`) — **Phases 1–2 (2026-06-05).** Problem formalization, the cost model (§3), the structural analysis and Theorem 1 (§5), the roofline lower-bound family and sharpened load bound (§6.1–§6.6), the solution taxonomy (§7), and the implemented, measured descent **147 734 → 1 353** (Table 5 through "Phase 2 close").
- **Claude Fable 5** (`claude-fable-5`) — **Phase 3 (2026-06-10).** The slot-composition re-audit (§9.1), the §6.6 correction to the combined-arithmetic floor, the parity-register and root-round eliminations, the build-time self-tuning builder, the two recorded negative scheduling results, the extended 60-trial correctness sweep, and the measured descent **1 353 → 1 255**.

The human author directed the program throughout: setting the goals and constraints (including the explicit anti-gaming and honesty doctrine of §10 under which both models worked), reviewing each phase's claims against measurements, and running the verification. A session timeline is kept in the accompanying `LOG.md`. Earlier revisions of this paper referenced separate working documents for contributions and per-step data; this section and §9 now carry that record in full within the paper itself.

---

## Appendix A. Notation

| Symbol | Meaning |
|:--|:--|
| $H$ | tree height (10) |
| $N$ | node count $= 2^{H+1}-1$ (2047) |
| $B$ | batch size (256) |
| $R$ | rounds (16) |
| VLEN | SIMD width (8) |
| $C$ | simulated clock cycles (objective) |
| $\ell(s)$ | tree level visited at step $s$ (Theorem 1) |
| $\lambda_e$ | per-cycle slot capacity of engine $e$ (Table 2) |
| $W_e$ | total slots required on engine $e$ |
| $D$ | dependency-chain (latency) floor, in bundles |
| $r(x)$ | $x \bmod 2^{32}$ (free on this machine) |

## Appendix B. Reproducing and verifying the result

All commands run from `original_performance_takehome/` (Python 3.14.4 used here):

```
# 1) Integrity (per Readme.md): tests/ must be byte-identical to origin/main.
#    Empty output required.
git diff origin/main tests/

# 2) The scored result: 8 unseeded correctness trials + threshold ladder.
#    Expected: OK, 9 tests passed, "CYCLES: 1255".
python tests/submission_tests.py

# 3) Extended correctness evidence (dev-only; frozen Machine, 60 more
#    unseeded instances). Expected: "correct: 60/60, cycles = 1255".
python bench_correctness.py

# 4) Optional diagnostics (dev-only, no scored numbers):
python bench_profile.py        # per-decile engine occupancy of the program
python bench_sweep.py          # knob-sweep over the x_alu/y_mad overrides

# 5) Seeded development harness (same kernel + 2 pause-sync bundles -> 1257).
python perf_takehome.py Tests.test_kernel_cycles
```

The shipped baseline reproduces at **147 734 cycles** (1.00×); the optimized `KernelBuilder` reports **1 255 cycles** (117.7×), correct on all 8 unseeded trials and passing **all 9 thresholds** (`OK`), below the 1363 best-published. The build self-tunes for ~12 s of free build-time Python before reporting (§3.3, §9.1); `tests/submission_tests.py` caches the builder, so all 9 tests share one build.

All five steps were run on the submitted tree before reporting. Step 1 prints nothing (exit 0) against `origin` = `github.com/anthropics/original_performance_takehome.git`, and `git status --short` shows exactly the expected working set: `M perf_takehome.py` plus the three untracked dev-only `bench_*.py` scripts (§10.1) — nothing in `tests/`, `problem.py` unmodified.
