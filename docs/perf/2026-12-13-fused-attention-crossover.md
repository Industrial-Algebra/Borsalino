# The Fused-Attention Crossover — measured on the 5080 (T4b)

`docs/perf/2026-12-13-fused-attention-crossover.md`

The T3c fused attention kernel and the composed six-op sequence are
bit-exact against each other (pinned). This document records where
each one is *fast* — the measured crossover, the mechanisms behind
it, and the always-on regression gates that pin the result. All
numbers below are **steady-state minima** — 5 timed repetitions after
2 warm-up dispatches, minimum taken over the timed repetitions only
(the warm-ups absorb the pipeline compile and first-dispatch
allocator effects and never enter the minimum) — on the RTX 5080, at
the current kernel, including the r2 #83 zero-init form.

## The measured table

`fused_vs_composed_crossover_sweep` (`tests/gpu_perf.rs`) re-records
this table on every GPU run (its `eprintln!` output shows with
`--nocapture`/`--show-output` — default libtest capture hides it; the
Metal handoff's gate matrix already runs `--nocapture`); `ratio` is
composed ÷ fused (above 1.0 = the fused door wins):

| B | H | S | D | composed | fused | ratio |
|---|---|---|---|----------|-------|-------|
| 1 | 4 | 16 | 64 | 2.94 ms | 0.82 ms | 3.60× |
| 1 | 4 | 32 | 64 | 2.84 ms | 1.15 ms | 2.47× |
| 1 | 4 | 64 | 64 | 2.91 ms | 2.72 ms | 1.07× |
| 1 | 4 | 128 | 64 | 2.95 ms | 5.01 ms | 0.59× |
| 1 | 4 | 256 | 64 | 3.22 ms | 9.45 ms | 0.34× |
| 1 | 4 | 512 | 64 | 4.26 ms | 18.75 ms | 0.23× |
| 2 | 4 | 128 | 64 | 3.02 ms | 5.04 ms | 0.60× |
| 4 | 4 | 128 | 64 | 3.26 ms | 5.03 ms | 0.65× |
| 1 | 12 | 128 | 64 | 3.15 ms | 5.06 ms | 0.62× |
| 1 | 12 | 512 | 64 | 6.64 ms | 18.53 ms | 0.36× |
| 1 | 4 | 128 | 32 | 2.94 ms | 2.87 ms | 1.02× |
| 1 | 4 | 128 | 16 | 2.96 ms | 1.22 ms | 2.43× |
| 1 | 4 | 512 | 32 | 3.96 ms | 9.45 ms | 0.42× |

**The win region is small-S and/or small-D.** The crossover sits
around S ≈ 48–64 at D = 64, and moves out past S = 128 at D ≤ 16.

## The two floors

**The composed path's floor is dispatch overhead, ~3 ms, flat from
S = 16 to S = 512.** The typed `attention` sequence is SIX dispatched
ops — `mul` (the scale), `transpose_last2` (the K^T view is a real
dispatched transpose, not a metadata view), `batched_matmul` (scores),
`attention_mask`, `softmax`, `batched_matmul` (output) — and each
goes through the synchronous entry: allocate a command buffer,
record, then submit and `vkQueueWaitIdle` (a full queue-drain wait),
with the submit-and-wait segment under the compute queue's mutex
(`src/vulkan.rs`; the r1 #61 fix makes concurrent submissions
serialize — correct-but-conservative). Uploads (`from_host`) stage
through `create_buffer`, not the dispatch entry, and do not count.
Six dispatches ≈ 3 ms of fixed cost. What sits ABOVE the floor is
only bounded, not separately measured (no isolated-kernel timings
exist for the composed ops): composed grows 1.45× from S = 16 to
S = 512 at B·H = 4 (2.94 → 4.26 ms) and 2.11× on the H = 12 row
(3.15 → 6.64 ms) — at the large end that leaves ~3.6 ms above the
floor reading (6.64 − ~3.0), which is compute, per-dispatch
size-scaling, or both; the decomposition is an inference from the
table's arithmetic, not a measurement. What the table DOES
establish: at the small-S end — the fused door's win region — the
floor dominates composed (its time is flat while S grows 8×), which
is the regime the gates pin.

**The fused path's slope is its D-wide per-row working set.** One
invocation owns one output row and walks S iterations, and the
accumulation runs through the output storage buffer (the
read-modify-write form — the r2 #83 fold-safety fix). The slowdown
mechanism is **an inference from behavior, not a disassembly
verdict**: register allocation is invisible in WGSL source, and two
candidates fit — the D-wide working set spilling registers to local
memory, or the storage-buffer RMW traffic itself growing with D.
Either way the D-wide row is the cost. Three behavioral measurements
pin it as the cause without distinguishing the two candidates:

1. **Wall-clock is flat in B and H** ([1,4,128] → [4,4,128] →
   [1,12,128]: 5.01 ms → 5.03 ms → 5.06 ms): the GPU is
   latency-bound on the per-invocation serial chain, not
   throughput-bound — idle capacity sits alongside every row's
   D-dependent stalls.
2. **D-scaling moves the crossover exactly as the D-wide working set
   predicts**: D = 64 → 5.01 ms at S = 128; D = 32 → 2.87 ms; D = 16
   → 1.22 ms (a 4.1× speedup from shrinking the row; the D = 16 row
   *wins* at S = 128).
3. **S-scaling is per-invocation, not aggregate**: fused's time
   tracks the serial chain length (S), not the invocation count
   (B·H·S), which is why B and H are free and S is not.

**The r2 #83 zero-init fix is perf-neutral** (A/B measured, same
harness): the peel form and the zero-init + full-RMW form agree
within run-to-run wobble at every sweep point. The fold-safe form
cost nothing.

**Where the fused door is still the right choice at large S:**
memory, not speed. The composed path materializes two `[B,H,S,S]`
intermediates (scores and probabilities); at S = 512, B = 1, H = 12
that is 2 × 12.6 MB — cheap on a 16 GB card, which is why composed
wins there. At the sequence lengths where those intermediates stop
fitting (S ≥ 2048 at realistic B·H), the fused door is the only one
that runs at all — it never materializes the score matrix. The
speed and memory stories have opposite signs, and both are pinned.

## Methodology: why the T3c-era numbers overstated the win

The T3c perf smoke timed a single dispatch after one warm-up. A
single shot catches the composed path at ~5.5 ms (pipeline and
allocator effects from the *previous* test still draining); the
steady-state minimum is ~2.9 ms. The 2.1× recorded in the T3c-era
notes was that inflation. The gates and this document use min-of-N
(N = 5, warm-ups = 2, warm-ups excluded from the minimum — an early
draft let warm-up samples into the min, r1 #84). The noise floor
only ever adds time, so the minimum is the honest "how fast does
this path run absent interference." **The Metal session should use
min-of-N when it re-records this table** (Apple GPUs will land at a
different crossover — different SM count, different register file,
different spill behavior — but the two-floor structure should be
recognizable).

## The gates

`fused_attention_regression_gates` (`tests/gpu_perf.rs`), always-on
wherever GPU tests run (no opt-in, no `#[ignore]`):

| shape | ratio gate | fused clamp | composed clamp |
|---|---|---|---|
| [1,4,16,64] | fused ≤ composed × 1.5 | 15 ms | 40 ms |
| [1,4,32,64] | fused ≤ composed × 1.5 | 15 ms | 40 ms |
| [1,4,128,16] | fused ≤ composed × 1.5 | 15 ms | 40 ms |
| [1,12,512,64] | — (documented loss) | 200 ms | 100 ms |

The **ratio gate** lives only in the win region — the shapes where
the fused door is the right choice and a regression eats real
margin. The operator-approved margin is 1.5×. Because the measured
wins at the gated shapes are 2.43–3.60×, the gate trips when the
fused door slows by **3.65–5.40× relative to its current baseline**
(win-ratio × 1.5) — a 3× slowdown passes every ratio gate, by
design: the gate is a gross-regression net, not a benchmark. The
large-S shape carries **absolute clamps only**: the fused door
losing there is the documented steady state, and a clamp that
pretended otherwise would be a flake machine. Clamps sit at
>10× the measured minima — wide for runner noise, tight enough that
a serialization bug or allocator pathology blows through.

Bit-exactness is asserted at every gate shape *before* any timing:
a kernel that breaks correctness at perf shapes fails
deterministically, ahead of any timing ambiguity.

**Mutation evidence (both observed):**
- kernel slowdown (all three passes ×16 — identical results, slower
  dispatch): the fused time rose 1.00 → 5.62 ms and the ratio gate
  fired (`fused 5.62 ms > composed 3.74 ms × 1.5`). The ×16 loop
  produced a 5.6× wall-clock rise — the driver evidently eliminates
  some of the repeated identical passes — but the gate tripped on
  the observed slowdown.
- clamp below measurement (200 ms → 1 ms at the large-S shape): the
  clamp assert fired (`18.0 ms > 1 ms`).

## Future work (out of T4b scope, recorded here)

Both floors are fixable, and both fixes are measurable:

1. **The fused kernel's D-wide row**: a dd-tiled variant — 2-D
   dispatch grid (row × dd-tile), each invocation owning D/4 outputs
   with a two-pass m/s precompute (pass A: row max and sum per row;
   pass B: the tiled output contraction). Four times the invocations,
   a quarter the per-invocation working set. Whether this removes a
   register spill or shrinks the storage-RMW window (the two
   candidate mechanisms above), it attacks the measured cost either
   way — and the D-scaling fingerprint predicts the win.
2. **The composed path's dispatch floor**: fence-per-dispatch waits
   instead of `vkQueueWaitIdle`, and a persistent command buffer
   (or batched submission) instead of allocate-record-free per op.
   The floor should drop from ~3 ms toward the compute time itself.

Neither is T4b's contract: T4b pins the current reality. Both are
natural T5 candidates with the gates already in place to prove the
win when they land.
