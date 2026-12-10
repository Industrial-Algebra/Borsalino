# Borsalino-Tensor T3 — L3 composition ops and the fused attention kernel

**Status:** decisions settled by the operator 2026-12-04 — §5.1 →
**A** (measured-ulp tolerance), §5.2 → **gelu_tanh only** (`gelu_erf`
deferred until a consumer names it), §5.3 → **three PRs** (T3a/T3b/T3c);
follows T2a–T2d (#73, #74, #75, #77/#78) and #79.
**Scope ground truth:** the handover §3 L3 inventory, Katakuri's
`Activation` enum (`Relu`, `Tanh`, `GeluErf`, `GeluTanh`), the Ijima
embedding path (the measured consumer surface), and Quantizon's
identified win (the fused 4-D bidirectional attention mask).

## 1. What T3 delivers

The L3 layer of the handover inventory:

| Op | Form | Class |
|---|---|---|
| `tanh` | elementwise | transcendental |
| `gelu_tanh` | elementwise, the tanh approximation | transcendental |
| `gelu_erf` | elementwise, exact erf semantics | transcendental (erf seam) |
| `layer_norm` | trailing-axis normalization + affine | mixed (bit-exact sums, transcendental tail) |
| `softmax` | trailing-axis, max-subtracted | mixed (bit-exact max/sums, exp tail) |
| `attention` | scaled dot-product with additive mask | composition of the above + GEMMs |
| `fused_attention` | the Quantizon kernel | the flagship (§6) |

Every op ships the T2 triple: op contract (`ops/l3.rs`) + CPU reference
(`cpu/l3.rs`) + WGSL kernel (`gpu/kernels.rs`) + harness entry +
typed-door method. The `WeightStore` and manifest machinery are untouched
(no new bindable dtypes).

## 2. The equivalence-class machinery (the new thing T3 introduces)

Every op through T2c was **linear** — DeepReinforce exact-match worked
because both doors evaluate the same fma chain. L3 breaks that: WGSL
`exp`/`tanh` intrinsics and CPU `libm` are different implementations of
the same function. The handover anticipated this: "tolerance-class
equivalence (transcendental class: GELU/softmax) vs CPU oracle".

Two designs, both viable (decision §5.1):

- **A — measured-ulp tolerance class.** GPU calls WGSL intrinsics; CPU
  calls `f32` `libm`; equivalence = an empirically measured ulp bound per
  transcendental seam (the T2b `div` ≤ 1 ulp / `sqrt` ≤ 2 ulp doctrine,
  extended). The rowwise-l2-norm precedent is the pattern: accumulator
  bit-equality checked separately, transcendental tail ulp-bounded.
  Determinism (repeat-dispatch bit-for-bit) is unaffected — one
  invocation, fixed order.
- **B — pinned fma polynomials.** Define each transcendental as a
  specific polynomial/rational approximation evaluated in a defined
  order with explicit single-rounded `fma` on BOTH doors
  (`f32::mul_add` / WGSL `fma`). Bit-exact cross-door equivalence; the
  approximation error (vs true `exp`/`tanh`) becomes the documented
  contract. Cost: twin implementations to author and maintain, and the
  "which approximation" choice is itself a contract. Note the T2a seam
  finding: unfused `a*b+c` is legal on GPU, so bit-exactness REQUIRES
  explicit `fma` in the polynomial — which WGSL provides.

A hybrid is possible (pin `exp`, keep `tanh`/`erf` tolerant), but a
mixed contract is harder to state than either pure form.

**Recommendation: A.** It extends an established, probe-measured
doctrine (div/sqrt) rather than introducing a new one; the bounds are
measured on real hardware (5080 + Apple Silicon) exactly as T2b
measured its seams; and nothing in the consumer surface (Ijima
CPU-path runtime; Quantizon fused-kernel inference) requires
bit-exact activations. Design B remains additive-later: a pinned
polynomial can replace an intrinsic seam without changing any op's
shape or API.

## 3. The op contracts (pinned before any kernel)

### `tanh`, `gelu_tanh`, `gelu_erf` — elementwise activations

- `ShapeRule::Identity`, `DeterminismClass::BitExact` (single element,
  no order), equivalence = transcendental class (A) or exact (B).
- **`gelu_tanh`** is the Ijima pin (candle `GeluApproximate`):
  `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, all `f32`, the
  polynomial evaluated in the written order.
- **`gelu_erf`** is Katakuri's exact semantics
  (`0.5·x·(1 + erf(x/√2))`). WGSL has no `erf` intrinsic and Rust has
  no `f32::erf` — both doors need an approximation. Under design A the
  CPU reference and the WGSL kernel implement the SAME rational
  approximation (single source of truth for the formula, translated by
  hand with matched operation order), and the equivalence gate covers
  translation drift — the approximation itself is the contract, its
  max error documented. Under design B the same twin discipline with
  explicit `fma`. **Scope decision §5.2:** ship now or defer (Ijima's
  pin is `gelu_tanh`; nothing measured needs erf).

### `layer_norm` — trailing-axis normalization with affine

- Inputs: values `[..., D]` (any rank ≥ 1), weight `[D]`, bias `[D]`;
  output shape = values shape. New `ShapeRule::LayerNorm` (arity 3).
- Contract: `mean = Σx/D` (fixed order, trailing axis), `var =
  Σ(x−mean)²/D` (biased — population — variance, same order), `y =
  (x−mean)·rsqrt_w(var+ε)·w + b` with `ε` a kernel param (u32-scaled
  float bits, not free-form — same param-buffer discipline as GEMM).
  `rsqrt_w` = the door's reciprocal-sqrt seam (CPU: `1.0/.sqrt`;
  GPU: WGSL — ulp-bounded, decision A).
- Determinism: `FixedOrderReduction` over the trailing axis,
  **parallelism across leading rows only** (the T2b discipline).
- Empty trailing axis (`D = 0`): reject (a mean of nothing is not a
  contract value — unlike reductions, every output element needs the
  statistics; `EmptyTrailingAxis` error).

### `softmax` — trailing-axis, max-subtracted

- Input `[..., D]` → same shape (an activation, not a reduction:
  `ShapeRule::Identity`), one invocation per leading row.
- Contract: `m = max(row)` (fixed order), `e_i = exp(x_i − m)`,
  `s = Σe_i` (fixed order), `y_i = e_i / s`. Numerically stable by
  construction; `exp` and the final division are the seams (design A:
  ulp-bounded).
- `D = 0` row: `EmptyTrailingAxis` (a distribution over nothing).
- `DeterminismClass::BitExact` per dispatch (single invocation per row,
  serial within the row — same reasoning as T2b rowwise ops).

### `transpose_last2` — the K^T enabler (L0 buffer op)

- `[..., S, D] → [..., D, S]` (any rank ≥ 2), elementwise permutation
  copy, `BitExact`, `ShapeRule::TransposeLast2` (arity 1). Needed by
  composed attention (`K` arrives `[B,H,S,D]`; scores need `K^T` as
  `[B,H,D,S]` for the existing `batched_matmul`). Not in the handover's
  L0 list, but it is the same class of op as `transpose_2d` (issue #71,
  the Katakuri-layout swap) — a buffer permutation, no arithmetic.

## 4. Attention — composed first (T3b), then fused (T3c)

### The composed path (the typed door's `attention`)

```
scores = batched_matmul(Q [B,H,S,D], transpose_last2(K))   // [B,H,S,S]
scores = scores * scale                                     // broadcast? NO — see below
scores = scores + mask_additive                             // broadcast add [B,1,1,S] or [B,H,S,S]
probs  = softmax(scores)                                    // trailing axis
out    = batched_matmul(probs, V [B,H,S,D])                 // [B,H,S,D]
```

`scale = 1/√D`: applied to Q upstream (typed-door method pre-scales Q
with an elementwise mul — an exact-power-of-two reciprocal is NOT
guaranteed for arbitrary D, so the scale multiply is a real rounding
step; it happens ONCE on Q, not per-score — matching the standard
implementation order and keeping the GEMM pure).

### The mask contract (both paths, identical semantics)

- The fleet-native mask is the tokenizer's **`[B,S]` 0/1** tensor (the
  Ijima surface). The typed-door `attention` accepts it directly and
  builds the additive form; the composed path materializes
  `[B,1,1,S]`, the fused kernel never materializes anything (§6).
- **Additive value: `(1 − m) · MASK_NEG` where `MASK_NEG = f32::MIN`**
  (the candle/HF convention). Padded key columns push their scores to
  `f32::MIN`; `exp(f32::MIN − m)` underflows to exactly `0.0` whenever
  any unmasked entry exists, so padded columns get weight exactly zero.
- **Fully-masked rows** (a padded query, or a row whose every key is
  padded): every score is `f32::MIN`, so `m = f32::MIN`, every
  difference is `0.0`, every `exp` is `1.0`, `s = S`, and the row
  softmaxes to **uniform** — finite, NaN-free, deterministic, and
  discarded downstream by `masked_mean` pooling (the Ijima path's own
  discipline). This is the HF behavior, pinned as OUR contract; the
  alternative (special-casing masked rows to zeros) adds a branch and
  a second contract value for no measured consumer.

## 5. Decisions (settled)

1. **Transcendental equivalence: A — measured-ulp tolerance.** GPU WGSL
   intrinsics vs CPU libm; per-seam measured bounds (probe discipline);
   a pinned polynomial can replace a seam later without changing any
   op's API.
2. **`gelu_erf`: deferred.** Ijima's pin is `gelu_tanh`; no measured
   consumer names erf (the Katakuri enum names semantics, the consumer
   computes). The op lands additively when one does.
3. **Slicing: three PRs.** T3a — the equivalence machinery, tanh,
   gelu_tanh, layer_norm, softmax, transpose_last2. T3b — composed
   attention on the typed door. T3c — the fused 4-D kernel.

## 6. The fused 4-D bidirectional attention kernel (T3c)

**The Quantizon win:** mask creation fused into attention, no
`[B,H,S,S]` intermediate materialized at any point — not scores, not
probs. On the composed path a `B=1,H=12,S=512` forward materializes
two ~12.6 MB intermediates (scores + probs); the fused kernel holds
one row in flight.

- **Inputs:** `Q [B,H,S,D]`, `K [B,H,S,D]`, `V [B,H,S,D]`, mask
  `[B,S]` 0/1 (f32, the fleet-native form — the same mask
  `masked_mean` takes), params: `ε`-class scale bits (Q pre-scale
  happens host-side in the typed wrapper — the kernel sees the
  already-scaled Q, keeping it pure GEMM), `S`, `D`.
- **Granularity: one invocation per `(b,h,i)` row** — the T2c
  discipline taken to the row: the invocation computes the whole
  attention row serially (scores over `j` with `D`-ascending fma per
  term → mask → max → exp/sum → `@V` accumulation), so every
  accumulation in the kernel is a single fixed serial order.
  Bit-exact-equivalence class per decision §5.1 (the GEMM parts are
  T2c-exact; `exp` and the division are the seams).
- Scores/probs live in a private array (size `S`); the output row in a
  private array (size `D`). Register spill is a perf question (T4's
  gates), not a correctness one — the arithmetic chain is fixed.
- `K` is read with swapped indexing (`K[b,h,j,d]` with the `d`-loop
  inner) — **no transpose op or strided GEMM needed; `transpose_last2`
  exists only for the composed door.**
- Bidirectional (BERT) masking, both directions in one kernel:
  key-padding masks the column (§4's additive semantics), query-padding
  rows produce the uniform row (discarded by pooling).
- Determinism: `FixedOrderGemm` + `FixedOrderReduction` discipline —
  serial within the row, parallel across `(b,h,i)` only.

**Equivalence:** vs the CPU reference (the oracle, §4 semantics
exactly) and cross-checked against the composed GPU path (both doors
on the same backend instance — the T2d flagship pattern). Adversarial
shapes: non-power-of-2 `S`/`D`, `S = 1`, subnormal-magnitude scores,
empty batch/head dims, fully-masked rows, alignment-boundary view
offsets for weight-backed `K`/`V`.

## 7. Verification plan (per op, the T2 triple)

- **CPU reference tests** (`cpu_l3.rs` expansion): contract values,
  adversarial shapes, `require_finite` gates, error classes.
- **GPU equivalence** (`gpu_l3.rs`, new): ulp-bounded comparisons with
  per-seam measured bounds (a `gpu_l3` probe pins the 5080's actual
  `exp`/`tanh`/division-vs-`libm` distances first — the T2b probe
  discipline; the bounds become the asserted contract). NaN compared
  by class; subnormals per the pinned FTZ/DAZ seam.
- **Determinism** (`determinism.rs`): repeat-dispatch bit-for-bit for
  every new kernel.
- **Typed door** (`gpu_typed.rs` expansion): every new op + the
  composed `attention` method + empty/error contracts pinned against
  the harness door.
- **The composed embedding path** (handover §5): gather → GEMMs →
  layer_norm → gelu → attention → masked_mean → l2 — the end-to-end
  golden-vector test lands with T4 (shared fixtures with Katakuri);
  T3 ships the path's unit gates.
- Mutation checks: mask-value drop, scale drop, softmax
  max-subtraction removal (the numerics killer), fused-kernel
  column-mask inversion.

## 8. Not in scope (unchanged)

Autodiff/training/optimizers; model specs/loading/tokenization
(Katakuri); f64 (Amari); graphics. Perf gates are T4. No new manifest
dtypes; `WeightStore` unchanged.
