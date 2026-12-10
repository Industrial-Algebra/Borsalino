// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! L3 — activation and composition ops (issue #71).
//!
//! The handover's L3 inventory: activations (`relu`, `tanh`, `gelu`),
//! composition (`layer_norm`, `softmax`) and, in T3b/T3c, attention and
//! the fused 4-D mask. T3a ships the tolerance machinery with them:
//! every op through T2c was linear (exact-match equivalence by
//! construction), and the transcendental ops declare
//! [`EquivalenceClass::Transcendental`](crate::op::EquivalenceClass) —
//! cross-door equivalence at measured ulp bounds (operator decision
//! 2026-12-04, design A). `gelu_erf` is deferred until a consumer names
//! it (no erf intrinsic in WGSL, none in Rust `f32` — a twin
//! approximation on both doors; Ijima's pin is `gelu_tanh`).

use crate::error::TensorError;
use crate::layout::TensorLayout;
use crate::op::{DeterminismClass, OpLevel, PortSpec, ShapeRule, TensorOp};

/// Rectified linear unit, `relu(x) = max(x, 0)` with a fully
/// deterministic definition:
///
/// - positive inputs (including subnormals) pass through bit-identically,
/// - everything else — zero, `-0.0`, negatives, NaN — maps to `+0.0`.
///
/// The comparison form (`if x > 0.0 { x } else { 0.0 }`) is deliberate:
/// `f32::max` may return either operand for `-0.0` vs `+0.0`, which would
/// not be bit-exact. Elementwise and order-free, so a kernel is
/// [`DeterminismClass::BitExact`] by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relu;

impl TensorOp for Relu {
    const NAME: &'static str = "relu";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::BitExact;
    const SHAPE_RULE: ShapeRule = ShapeRule::Identity;
}

/// Hyperbolic tangent, `tanh(x)`, elementwise.
///
/// The WGSL `tanh` intrinsic and CPU `f32::tanh` (`libm`) are different
/// implementations of the same function: the op is
/// [`DeterminismClass::BitExact`] per dispatch (elementwise, no order),
/// but cross-door equivalence is the transcendental class — the
/// measured ulp bounds the `gpu_l3` probe pins on real hardware.
/// Subnormal-magnitude inputs follow the pinned FTZ/DAZ seam (a flushed
/// subnormal output is the documented GPU behavior, not a defect).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tanh;

impl TensorOp for Tanh {
    const NAME: &'static str = "tanh";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::BitExact;
    const SHAPE_RULE: ShapeRule = ShapeRule::Identity;
    const EQUIVALENCE: crate::op::EquivalenceClass = crate::op::EquivalenceClass::Transcendental;
}

/// GELU, the tanh approximation (Katakuri `Activation::GeluTanh` — the
/// candle `GeluApproximate` semantics Ijima pinned):
///
/// `0.5 · x · (1 + tanh(C · (x + k · x³)))` with `C = √(2/π)` (the
/// f32 value `0.7978846` — the shortest round-trip form of the
/// full-precision literal the WGSL kernel writes; both parse to the
/// same f32) and `k = 0.044715`, all `f32`,
/// evaluated in the written order:
/// `c = x·x·x`, `inner = x + k·c`, `arg = C·inner`,
/// `t = tanh(arg)`, `out = 0.5·x·(1 + t)`.
///
/// Both doors write the SAME chain with the SAME literal — the only
/// cross-door differences are the `tanh` seam (measured ulps) and
/// whatever `mul`/`add` fusion the GPU compiler is free to apply (the
/// T2a seam finding: unfused `a·b + c` is legal) — both inside the
/// transcendental tolerance class. The exact-erf form
/// (Katakuri `Activation::GeluErf`) is deferred until a consumer names
/// it: no erf intrinsic exists in WGSL and none in Rust `f32`, so it
/// would mean authoring a twin approximation on both doors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeluTanh;

impl TensorOp for GeluTanh {
    const NAME: &'static str = "gelu_tanh";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::BitExact;
    const SHAPE_RULE: ShapeRule = ShapeRule::Identity;
    const EQUIVALENCE: crate::op::EquivalenceClass = crate::op::EquivalenceClass::Transcendental;
}

/// Layer normalization over the trailing axis with affine
/// (T3a, handover §3 L3).
///
/// For each row `x` of shape `[..., D]` (any rank >= 1):
///
/// - `mean = (Σ x_i) / D` — the sum strictly ascending, one plain add
///   per term (no fusion is possible on an add-only chain);
/// - `var = (Σ (x_i − mean)²) / D` — the biased (population) variance,
///   the term squared then accumulated with ONE explicit `fma` request
///   per term (single-rounded on both doors — the T2c discipline);
/// - `y_i = ((x_i − mean) · s) · w_i + b_i` where
///   `s = 1 / sqrt(var + eps)`, evaluated in that written order.
///
/// `eps` is a runtime parameter (a model property — BERT-family values
/// are 1e-12 / 1e-6 / 1e-5), carried to the kernel as `f32::to_bits`
/// in the trailing u32 params buffer. The reciprocal-square-root is the
/// seam: `1/sqrt` on both doors (`sqrt` <= 2 ulp, `div` <= 1 ulp,
/// architecture-precision — the T2b measured bounds).
///
/// A zero trailing dimension rejects (`EmptyTrailingAxis`): the
/// statistics of an empty axis are undefined. Weight and bias are `[D]`
/// (`InnerDimensionMismatch` otherwise). Parallelism is across leading
/// rows only — one invocation per row, the accumulation serial within
/// it (the T2b reduction discipline).
///
/// **Cross-door equivalence, stated for consumers:** varied rows are
/// within the measured relative bound (the GPU module docs carry the
/// numbers). An exactly-constant row whose `sum / D` division is exact
/// is bit-identical across doors. A constant row whose division ROUNDS
/// — and near-constant rows generally — sit OUTSIDE that relative
/// guarantee: the mean's one-ulp division seam becomes a phantom
/// deviation in `x - mean`, amplified by `s`, and the cross-door drift
/// is unbounded in relative terms. Real near-constant rows (padding-
/// adjacent statistics) should expect ~per-mille-level cross-door
/// differences there; the values are finite and deterministic on each
/// door, and the output stays dominated by the affine bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerNorm;

impl TensorOp for LayerNorm {
    const NAME: &'static str = "layer_norm";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32(), PortSpec::f32(), PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::FixedOrderReduction;
    const SHAPE_RULE: ShapeRule = ShapeRule::LayerNorm;
    const EQUIVALENCE: crate::op::EquivalenceClass = crate::op::EquivalenceClass::Transcendental;
}

/// Softmax over the trailing axis, max-subtracted (T3a).
///
/// For each row `x` of shape `[..., D]` (any rank >= 1):
///
/// - `m = max(row)`, scanned strictly ascending with the comparison
///   form (`if v > m`): for the finite inputs the finiteness gate
///   admits, the only ties are `±0.0`, and `exp(±0 − ±0) = 1.0`
///   either way — the tie choice cannot reach the output;
/// - `s = Σ exp(x_i − m)`, strictly ascending;
/// - `y_i = exp(x_i − m) / s`.
///
/// The max subtraction is the numerics contract: it is what keeps
/// `exp` from overflowing on large-magnitude rows (a mutation that
/// drops it fails the adversarial tests, not just a style review).
/// `exp` is evaluated twice per element (once for the sum, once for
/// the output) — there is no runtime-sized private scratch in WGSL,
/// and re-evaluating a deterministic intrinsic is exactly
/// reproducible. The seams are `exp` (measured ulps) and the final
/// division (<= 1 ulp); `s` for a fully-masked attention row equals
/// `S` by construction (see the T3 plan §4).
///
/// A zero trailing dimension rejects (`EmptyTrailingAxis`) — a
/// distribution over nothing. One invocation per leading row, serial
/// within the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Softmax;

impl TensorOp for Softmax {
    const NAME: &'static str = "softmax";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::BitExact;
    const SHAPE_RULE: ShapeRule = ShapeRule::Identity;
    const EQUIVALENCE: crate::op::EquivalenceClass = crate::op::EquivalenceClass::Transcendental;

    /// `Identity` cannot express this op's rank and empty-axis
    /// contracts (it is shared with the plain elementwise ops), so the
    /// override adds them: rank >= 1 and a nonzero trailing axis.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for rank 0,
    /// [`TensorError::EmptyTrailingAxis`], or whatever the ports check
    /// rejects.
    fn check_inputs(inputs: &[TensorLayout]) -> Result<(), TensorError> {
        crate::op::check_ports::<Self>(inputs)?;
        if let Some(first) = inputs.first() {
            let dims = first.shape().dims();
            match dims.last() {
                None => {
                    return Err(TensorError::RankMismatch {
                        op: Self::NAME,
                        port: 0,
                        expected: "rank 1 or more",
                        got: 0,
                    });
                }
                Some(&0) => return Err(TensorError::EmptyTrailingAxis { op: Self::NAME }),
                Some(_) => {}
            }
        }
        Ok(())
    }
}

/// Transpose of the trailing two axes: `[..., S, D] -> [..., D, S]`
/// (any rank >= 2; T3a).
///
/// A pure index permutation — no arithmetic, so cross-door equivalence
/// is exact (bit-identical). Exists for composed attention: `K`
/// arrives `[B,H,S,D]` and the scores GEMM needs `K^T` as
/// `[B,H,D,S]`; the FUSED attention kernel (T3c) reads `K` with
/// swapped indexing instead and never needs this op — the composed
/// door does. `transpose_2d` (issue #71) is the rank-2 special case
/// for Katakuri's `[out, in]` weight layout; this is the general form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransposeLast2;

impl TensorOp for TransposeLast2 {
    const NAME: &'static str = "transpose_last2";
    const LEVEL: OpLevel = OpLevel::L0;
    const INPUTS: &'static [PortSpec] = &[PortSpec::f32()];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::BitExact;
    const SHAPE_RULE: ShapeRule = ShapeRule::TransposeLast2;
}

/// Scaled dot-product attention with additive mask, composed from the
/// L0–L2 ops (T3b, handover §3 L3 — the composed form first; the fused
/// 4-D kernel is T3c).
///
/// Operands: `Q`, `K`, `V` all `[B,H,S,D]` (the self-attention BERT
/// shape — cross-attention with distinct `S_q`/`S_kv` is not in the
/// measured surface), and the fleet-native mask `[B,S]` 0/1 (the
/// tokenizer's form — the same mask `masked_mean` takes). Output:
/// `[B,H,S,D]`.
///
/// The composition, in order:
///
/// 1. `scale = 1/sqrt(D)`, computed ONCE on the host (the same Rust
///    expression on both doors — bit-identical), applied to `Q` as a
///    `[1]`-broadcast multiply. A real rounding step that happens once
///    on `Q`, not per score — the standard implementation order, and
///    it keeps the score GEMM pure.
/// 2. `scores = Q_scaled · K^T` — `batched_matmul` with
///    `transpose_last2(K)` (the T2c FixedOrderGemm: one invocation per
///    output element, `D` ascending, one `fma` request per term —
///    bit-exact cross-door).
/// 3. `scores += additive_mask` — the mask becomes `[B,1,1,S]` with
///    `select(+0.0, MASK_NEG, m != 0.0)` entries (`MASK_NEG =
///    f32::MIN`, the candle/HF convention; the formula
///    `(1 - m) · MASK_NEG` is the semantic statement — the
///    implementation uses `select` so an unmasked position adds
///    exactly `+0.0`, never `-0.0`), broadcast-added over `H` and
///    `S_q`. Exact arithmetic — the seam-free step.
/// 4. `probs = softmax(scores)` over the trailing axis (the T3a
///    contract: max-subtracted, fixed order, the transcendental seam
///    the only cross-door difference).
/// 5. `out = probs · V` — `batched_matmul` (FixedOrderGemm, exact).
///
/// **The mask contract** (both the composed and the fused doors share
/// it): a padded key column pushes its score to `f32::MIN`, so
/// `exp(f32::MIN - m)` underflows to exactly `0.0` whenever any
/// unmasked entry exists — the padded column's weight is EXACTLY zero,
/// not approximately. A fully masked row (a padded query, or a row
/// whose every key is padded): every score is `f32::MIN`, the max is
/// `f32::MIN`, every difference is `0.0`, every `exp` is `1.0`, and
/// the row softmaxes to **uniform `1/S`** — finite, NaN-free,
/// deterministic, and discarded downstream by `masked_mean` pooling
/// (the Ijima path's own discipline; the HF behavior, pinned here).
///
/// Empty contracts: a zero `S` (or `B`/`H`) makes the output empty —
/// the composition short-circuits before the softmax's
/// `EmptyTrailingAxis` rejection (an empty attention has no rows to
/// normalize). A zero `D` scales nothing (the multiply sees no
/// elements), the score GEMM's empty contraction produces zeros, and
/// the output is the empty `[B,H,S,0]`.
///
/// Determinism: every kernel in the composition is a fixed-order
/// form (FixedOrderGemm + the softmax's serial row). Equivalence:
/// Transcendental — the softmax seam is the only cross-door
/// difference; everything else is exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention;

impl TensorOp for Attention {
    const NAME: &'static str = "attention";
    const LEVEL: OpLevel = OpLevel::L3;
    const INPUTS: &'static [PortSpec] = &[
        PortSpec::f32(),
        PortSpec::f32(),
        PortSpec::f32(),
        PortSpec::f32(),
    ];
    const OUTPUT: PortSpec = PortSpec::f32();
    const DETERMINISM: DeterminismClass = DeterminismClass::FixedOrderGemm;
    const SHAPE_RULE: ShapeRule = ShapeRule::Attention;
    const EQUIVALENCE: crate::op::EquivalenceClass = crate::op::EquivalenceClass::Transcendental;
}

/// `f32::MIN` — the additive value a padded position contributes to a
/// score (the candle/HF convention; see [`Attention`]).
pub const MASK_NEG: f32 = f32::MIN;
