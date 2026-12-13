# The Fused-Attention Crossover — measured on the 5080 (T4b)

`docs/perf/2026-12-13-fused-attention-crossover.md`

The T3c fused attention kernel and the composed five-op sequence are
bit-exact against each other (pinned). This document records where
each one is *fast* — the measured crossover, the mechanisms behind
it, and the always-on regression gates that pin the result. All
numbers below are **steady-state minima** (2 warm-up dispatches, 5
timed, minimum) on the RTX 5080, at the current kernel — including
the r2 #83 zero-init form.

## The measured table

`fused_vs_composed_crossover_sweep` (`tests/gpu_perf.rs`) re-records
this table on every GPU run; `ratio` is composed ÷ fused (above 1.0 =
the fused door wins):

| B | H | S | D | composed | fused | ratio |
|---|---|---|---|----------|-------|-------|
| 1 | 4 | 16 | 64 | 3.46 ms | 1.09 ms | 3.17× |
| 1 | 4 | 32 | 64 | 3.52 ms | 1.35 ms | 2.60× |
| 1 | 4 | 64 | 64 | 3.00 ms | 2.91 ms | 1.03× |
| 1 | 4 | 128 | 64 | 3.37 ms | 5.10 ms | 0.66× |
| 1 | 4 | 256 | 64 | 3.85 ms | 9.31 ms | 0.41× |
| 1 | 4 | 512 | 64 | 4.16 ms | 17.91 ms | 0.23× |
| 2 | 4 | 128 | 64 | 3.04 ms | 4.99 ms | 0.61× |
| 4 | 4 | 128 | 64 | 3.28 ms | 5.00 ms | 0.66× |
| 1 | 12 | 128 | 64 | 3.16 ms | 4.92 ms | 0.64× |
| 1 | 12 | 512 | 64 | 6.55 ms | 17.95 ms | 0.36× |
| 1 | 4 | 128 | 32 | 2.93 ms | 2.66 ms | 1.10× |
| 1 | 4 | 128 | 16 | 2.91 ms | 1.22 ms | 2.39× |
| 1 | 4 | 512 | 32 | 4.01 ms | 9.26 ms | 0.43× |

**The win region is small-S and/or small-D.** The crossover sits
around S ≈ 48–64 at D = 64, and moves out past S = 128 at D ≤ 16.

## The two floors

**The composed path's floor is dispatch overhead, ~3 ms, flat from
S = 16 to S = 512.** Every typed op dispatches through the
synchronous entry: allocate a command buffer, record, submit, and
`vkQueueWaitIdle` — a full queue-drain wait — all under the compute
queue's mutex (`src/vulkan.rs`, the r1 #61 serialization fix makes
this correct-but-conservative). Five ops ≈ 3 ms of fixed cost. The
GPU work under it is nearly free at these sizes: composed's time
only doubles from S = 16 to S = 512 at B·H = 4 because the GEMMs
and softmax are a few hundred µs of actual compute riding on 3 ms
of dispatch.

**The fused path's slope is a register-spill latency chain.** The
kernel keeps a D-wide output accumulator per invocation. At D = 64
that is 64 registers of accumulator alone — beyond what the
compiler can keep in registers alongside the score chain, so the
row spills to local memory and every j-iteration pays the spill
traffic. Three lines of evidence pin the mechanism:

1. **Wall-clock is flat in B and H** ([1,4,128] → [4,4,128] →
   [1,12,128]: 4.99 ms → 5.00 ms → 4.92 ms): the GPU is
   latency-bound on the per-invocation serial chain, not
   throughput-bound — idle capacity sits alongside every row's
   spill-stalled loop.
2. **D-scaling moves the crossover exactly as the spill predicts**:
   D = 64 → 5.10 ms at S = 128; D = 32 → 2.66 ms; D = 16 → 1.22 ms
   (a 4.2× speedup from shrinking the accumulator; the D = 16 row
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
steady-state minimum is ~3.0 ms. The 2.1× recorded in the T3c-era
notes was that inflation. The gates and this document use
min-of-N (N = 5, warm-ups = 2) — the noise floor only ever adds
time, so the minimum is the honest "how fast does this path run
absent interference." **The Metal session should use min-of-N when
it re-records this table** (Apple GPUs will land at a different
crossover — different SM count, different register file, different
spill behavior — but the two-floor structure should be recognizable).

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
margin. The operator-approved margin is 1.5× (a fused regression
of 2–3× at those shapes trips it; the measured headroom is
1.7–2.9×). The large-S shape carries **absolute clamps only**: the
fused door losing there is the documented steady state, and a clamp
that pretended otherwise would be a flake machine. Clamps sit at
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

1. **The fused kernel's spill**: a dd-tiled variant — 2-D dispatch
   grid (row × dd-tile), each invocation owning D/4 outputs with a
   two-pass m/s precompute (pass A: row max and sum per row; pass B:
   the tiled output contraction). Four times the invocations, a
   quarter the accumulator registers, no spill. This should extend
   the win region deep into large-S.
2. **The composed path's dispatch floor**: fence-per-dispatch waits
   instead of `vkQueueWaitIdle`, and a persistent command buffer
   (or batched submission) instead of allocate-record-free per op.
   The floor should drop from ~3 ms toward the compute time itself.

Neither is T4b's contract: T4b pins the current reality. Both are
natural T5 candidates with the gates already in place to prove the
win when they land.
