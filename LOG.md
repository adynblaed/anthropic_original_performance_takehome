# Take Home Test Log

## Round 1
- Start Time: 4:15pm - 6/5/26
- 5:15pm 1,625 CYCLES /goal set: continue making optimizations, looking for both unexpected changes obvious and hidden in plain sight, and deeply nuanced changes that enable exponential gains until you clear <1000 cycles
- 5:45pm 1,467 CYCLES (beat 1487 by 20 cycles)
- End Time:

## Round 2 (Phase 3 re-audit) - 6/10/26, with Claude Fable 5
- Start: 1,353 CYCLES (Phase 2 closure; "design floor ~1178" claimed)
- 1,293 CYCLES — parity registers (kill 320 valu bit-extracts), wrap/init broadcast elimination, flow-engine consts (load floor → 1041), candidate vloads, pause elimination (−2 scored), mad-fused index update + valu⇄alu auto-balance
- 1,259 CYCLES — empirical (x, y) knob sweep (analytic balance ≠ realized optimum)
- negative results (measured, reverted, documented): critical-path scheduler 2,007 (lockstep pathology); same-cycle WAR relaxation ~+11
- 1,254 CYCLES — root-round idx elimination (position = parity at the root)
- 1,255 CYCLES final, auto — build-time self-tuning search (shape-general, no hand constants; ~12 s free build-time Python)
- Validation: tests/submission_tests.py → OK, 9/9, CYCLES: 1255 (117.72×); extended unseeded sweep 60/60; tests/ untouched
- <1000 remains proven infeasible (load ≥1024, hash-on-valu ≥1024; corrected combined-arith floor ≈1037)
- End Time:

## Submission notes
- Contents: `original_performance_takehome/` (kernel in `perf_takehome.py`; dev-only `bench_correctness.py` / `bench_profile.py` / `bench_sweep.py`; `tests/` byte-untouched; `watch_trace.py` unmodified) + `PAPER.md` (the standalone technical record: model, bounds, full measured trajectory, tooling/compliance in §10.1, reproduction in Appendix B) + this `LOG.md`.
- Models: Phases 1–2 with Claude Opus 4.8 (claude-opus-4-8); Phase 3 with Claude Fable 5 (claude-fable-5). Attribution detailed in PAPER.md §11.
- Verification performed per Readme.md before reporting: `git diff origin/main tests/` → empty (exit 0; origin = github.com/anthropics/original_performance_takehome.git; `git status --short` shows only `M perf_takehome.py` + 3 untracked bench scripts) and `python tests/submission_tests.py` → OK, all 9 thresholds, CYCLES: 1255.
- All reported cycle counts come from the frozen evaluator only; build-time Python (~12 s self-tuning) is unscored per the cost model and never conflated with cycles.
