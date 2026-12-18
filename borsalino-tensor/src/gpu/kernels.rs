// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! WGSL kernels for the tensor op set (T2a + T2b).
//!
//! One kernel per contracted op, embedded as source — compiled through
//! Borsalino's naga pipeline per backend. The T2a set is
//! [`DeterminismClass::BitExact`](crate::op::DeterminismClass::BitExact):
//! elementwise index math or pure permutation. The T2b broadcast kernels
//! are the same class (stride-mapped data movement plus one IEEE op);
//! the T2b reductions carry
//! [`DeterminismClass::FixedOrderReduction`](crate::op::DeterminismClass::FixedOrderReduction):
//! each accumulating loop runs strictly left-to-right over its axis,
//! one invocation per output element, with one `fma` request per
//! mul-into-add term — WGSL promises nothing about contraction OR
//! about `fma` being single-rounded (accuracy "inherited from
//! e1*e2+e3"). Per-stack evidence, and its limits, are documented in
//! [`super`]: the probe checks a standalone kernel; the oracle tests
//! compare final outputs.
//! That forecloses intra-axis parallelism (a tree or chunked split is
//! a different parenthesization, hence different bits); parallelism is
//! across output rows/columns, where it is free.
//!
//! Binding layout (all kernels): operands in port order, output LAST.
//! Each kernel bounds-guards itself (the pipelines compile with
//! `Unchecked` buffer bounds — the guard is load-bearing, the same
//! contract the substrate's own examples carry).
//!
//! Workgroup size is 256 (1-D dispatch, `(ceil(n/256), 1, 1)`); the
//! executor computes it from the output element count.

/// `relu(x) = if x > 0.0 { x } else { 0.0 }` — the comparison form, the
/// same contract the CPU reference pins (NOT `f32::max`, whose signed-zero
/// result is unspecified). Bindings: input, output.
pub const RELU: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = select(0.0, input[i], input[i] > 0.0);
}
"#;

/// `add(a, b)` for same-shape operands (T2a; broadcast variants are T2b).
/// Bindings: lhs, rhs, output.
pub const ADD: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = lhs[i] + rhs[i];
}
"#;

/// Attention-mask select for same-shape operands (T3b): the
/// elementwise arm of `attention_mask` — `select(MASK_NEG, lhs,
/// rhs != 0.0)`. Bindings: lhs, rhs, output.
pub const ATTENTION_MASK: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn attention_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = select(-3.4028234663852886e38, lhs[i], rhs[i] != 0.0);
}
"#;

/// `mul(a, b)` for same-shape operands (T2a; broadcast variants are T2b).
/// Bindings: lhs, rhs, output.
pub const MUL: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = lhs[i] * rhs[i];
}
"#;

/// Embedding-table row gather: `[V, D]` table + `[N]` u32 indices →
/// `[N, D]` rows. One thread per OUTPUT ELEMENT (not per row — the D
/// axis rides the same dispatch). Bindings: table, indices, output.
/// `broadcast_div(a, b)` for same-shape operands (the elementwise arm of
/// T2b's BroadcastDiv). Division by zero passes IEEE `inf`/`NaN` through.
/// Bindings: lhs, rhs, output.
pub const DIV: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn div(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = lhs[i] / rhs[i];
}
"#;

/// `gather(a, idx)`: embedding-table row lookup with a defensive clamp
/// (the executor validates indices host-side first — the clamp is the
/// last line, not the contract). Bindings: table, indices, output.
pub const GATHER: &str = r#"
@group(0) @binding(0) var<storage, read> table: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat = gid.x;
    let n = arrayLength(&indices);
    let d = arrayLength(&output) / max(n, 1u);
    if (flat >= arrayLength(&output)) { return; }
    let row = flat / d;
    let col = flat % d;
    let index = indices[row];
    // Out-of-range indices are a caller error (the CPU reference
    // rejects them at the gate); the kernel clamps defensively so a
    // contract violation reads garbage, never out-of-bounds memory.
    let clamped = min(index, (arrayLength(&table) / max(d, 1u)) - 1u);
    output[flat] = table[clamped * d + col];
}
"#;

/// `[R, C] -> [C, R]` transpose — pure permutation with the same widened
/// index math the CPU reference uses (`u32` products computed in `u64`;
/// WGSL has no u32 overflow traps, so the casts are correctness, not
/// defense). One thread per output element.
///
/// Bindings: input, output, then an op-params buffer (a single `u32`
/// carrying the input's row count R — the shape is NOT recoverable from
/// binding lengths alone, since input and output have the same element
/// count). Params buffers come AFTER the output, a convention every
/// shape-carrying kernel follows.
pub const TRANSPOSE_2D: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn transpose_2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = params[0];
    let cols = arrayLength(&input) / max(rows, 1u);
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    // Output is [C, R]: index i = c * rows + r.
    let c = i / rows;
    let r = i % rows;
    let in_index = u64(r) * u64(cols) + u64(c);
    output[i] = input[u32(in_index)];
}
"#;

/// The shared broadcast body: `OP(lhs_at, rhs_at)`. A `const fn` can't
/// build the source, so this macro stamps the one body per op.
macro_rules! BROADCAST_KERNEL {
    ($entry:ident, $op:expr) => {
        concat!(
            r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn "#,
            stringify!($entry),
            r#"(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let rank = params[0u];
    var rem = i;
    var lo: u32 = 0u;
    var ro: u32 = 0u;
    // Decompose from the LAST axis down: row-major's fastest-varying
    // axis is the least significant digit of the flat index.
    for (var d = rank; d > 0u; d = d - 1u) {
        let dim = params[d];
        let c = rem % dim;
        rem = rem / dim;
        lo = lo + c * params[rank + d];
        ro = ro + c * params[2u * rank + d];
    }
    let a = lhs[lo];
    let b = rhs[ro];
    output[i] = "#,
            $op,
            r#";
}
"#
        )
    };
}
/// Broadcast binary ops (T2b): NumPy-style broadcasting, index-mapped —
/// the executor passes `rank`, the output dims, and both operands'
/// broadcast strides (stride 0 on broadcast axes) in the params buffer.
/// Per element: de-linearize the flat output index, map to both operand
/// offsets, apply one IEEE op. Bindings: lhs, rhs, output, params.
///
/// Params layout (`u32`s): `[rank, out_dims..., lhs_strides...,
/// rhs_strides...]`. All offsets stay below the output element count,
/// which the gate caps at `u32::MAX`.
/// Broadcast `add` (same body, `a + b`). See [`BROADCAST_ADD`]'s layout note.
pub const BROADCAST_ADD: &str = BROADCAST_KERNEL!(broadcast_add, "a + b");
/// Broadcast `mul` (same body, `a * b`).
pub const BROADCAST_MUL: &str = BROADCAST_KERNEL!(broadcast_mul, "a * b");
/// Broadcast `div` (same body, `a / b`; division by zero passes IEEE
/// `inf`/`NaN` through — T0's deliberate contract).
pub const BROADCAST_DIV: &str = BROADCAST_KERNEL!(broadcast_div, "a / b");
/// Broadcast attention-mask select (T3b): `select(MASK_NEG, a, b !=
/// 0.0)` — the score survives a nonzero mask entry, else becomes
/// exactly `f32::MIN` (the literal is `f32::MIN` in decimal; any
/// within-half-ulp decimal rounds to it). Replacement, not addition —
/// see the op docs.
pub const BROADCAST_ATTENTION_MASK: &str = BROADCAST_KERNEL!(
    broadcast_attention_mask,
    "select(-3.4028234663852886e38, a, b != 0.0)"
);

/// `sum` (T2b): full reduction to a scalar, strictly sequential
/// left-to-right — one invocation, `workgroup_size(1)`. Bindings:
/// input, output.
pub const SUM: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn sum() {
    var total = 0.0;
    for (var i = 0u; i < arrayLength(&input); i = i + 1u) {
        total = total + input[i];
    }
    output[0] = total;
}
"#;

/// `max` (T2b): full reduction to a scalar, strictly-`>` with
/// earliest-wins ties — the CPU reference's replayable order
/// (that is the -0.0 vs 0.0 case). One invocation. Bindings: input,
/// output.
pub const MAX: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn max() {
    var best = input[0];
    for (var i = 1u; i < arrayLength(&input); i = i + 1u) {
        let v = input[i];
        if (v > best) { best = v; }
    }
    output[0] = best;
}
"#;

/// `rowwise_l2_norm` (T2b): `[R, C] -> [R]`, one invocation per row
/// (parallel across rows), sequential accumulation across the row,
/// `sqrt` at the end (architecture-precision — see the module docs).
/// Per term: one `fma` request — the same request the CPU reference
/// makes via `mul_add`; see the module docs for what that does and
/// does not guarantee. Params: `[C]`.
/// Bindings: input, output, params.
pub const ROWWISE_L2_NORM: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn rowwise_l2_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= arrayLength(&output)) { return; }
    let width = params[0u];
    var sos = 0.0;
    let base = row * width;
    for (var c = 0u; c < width; c = c + 1u) {
        let v = input[base + c];
        sos = fma(v, v, sos);
    }
    output[row] = sqrt(sos);
}
"#;

/// `masked_mean` (T2b): `[B,S,D] + [B,S] -> [B,D]`, one invocation per
/// `(batch, column)` pair. Both the mask weight and the weighted sum
/// accumulate strictly left-to-right over the token axis — the same
/// single order the CPU reference pins for both — one explicit `fma`
/// per term (the same `fma` request as rowwise_l2_norm — see the
/// module docs for what that does and does not guarantee). An all-zero mask row
/// defines the mean as zero, never NaN. Params: `[S, D]`. Bindings:
/// values, mask, output, params.
pub const MASKED_MEAN: &str = r#"
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read> mask: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn masked_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let tokens = params[0u];
    let width = params[1u];
    let index = i / width;
    let column = i % width;
    var weight = 0.0;
    for (var s = 0u; s < tokens; s = s + 1u) {
        weight = weight + mask[index * tokens + s];
    }
    var weighted = 0.0;
    for (var s = 0u; s < tokens; s = s + 1u) {
        let at = index * tokens + s;
        weighted = fma(mask[at], values[at * width + column], weighted);
    }
    output[i] = select(0.0, weighted / weight, weight != 0.0);
}
"#;

/// `matmul` (T2c): `[M,K] x [K,N] -> [M,N]`, one invocation per output
/// element, the K contraction accumulated strictly ascending with one
/// `fma` request per term — the same request the CPU reference makes
/// via `mul_add` (module docs: what that does and does not guarantee).
/// FixedOrderGemm: the parenthesization is the contract. Params:
/// `[K, N]` — the row and column recover from the flat output index
/// given N, but K cannot be recovered from binding lengths.
/// Bindings: lhs, rhs, output, params.
pub const MATMUL: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn matmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let k = params[0u];
    let n = params[1u];
    let row = i / n;
    let col = i % n;
    let base = row * k;
    var acc = 0.0;
    for (var c = 0u; c < k; c = c + 1u) {
        acc = fma(lhs[base + c], rhs[c * n + col], acc);
    }
    output[i] = acc;
}
"#;

/// `batched_matmul` (T2c): `[B,H,S,D] x [B,H,D,T] -> [B,H,S,T]`, one
/// invocation per output element; the slice (batch,head) index, row and
/// column are recovered from the flat output index, and the K
/// contraction accumulates ascending with one `fma` request per term
/// (same contract as `matmul`). Params: `[S, T, K, lhs_slice_stride,
/// rhs_slice_stride]` where the slice strides are `S*D` and `D*T`.
/// Bindings: lhs, rhs, output, params.
pub const BATCHED_MATMUL: &str = r#"
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn batched_matmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let s_dim = params[0u];
    let t_dim = params[1u];
    let k = params[2u];
    let lstride = params[3u];
    let rstride = params[4u];
    let t = i % t_dim;
    let st = i / t_dim;
    let s = st % s_dim;
    let slice = st / s_dim;
    let lhs_base = slice * lstride + s * k;
    let rhs_base = slice * rstride + t;
    var acc = 0.0;
    for (var c = 0u; c < k; c = c + 1u) {
        acc = fma(lhs[lhs_base + c], rhs[rhs_base + c * t_dim], acc);
    }
    output[i] = acc;
}
"#;

/// `tanh(x)` (T3a) — elementwise, the WGSL intrinsic vs the CPU's
/// `f32::tanh` (libm): cross-door equivalence is the transcendental
/// class, the measured ulp bound the `gpu_l3` probe pins. The entry
/// point is `tanh_kernel` (a WGSL function named `tanh` would shadow
/// the builtin — naga rejects it as recursive). Bindings: input,
/// output.
pub const TANH: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn tanh_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = tanh(input[i]);
}
"#;

/// `gelu_tanh(x) = 0.5·x·(1 + tanh(0.7978845608028654·(x + 0.044715·x³)))`
/// (T3a) — elementwise, the candle `GeluApproximate` chain in the
/// contract's written order with the same literals the CPU reference
/// writes. The tanh call is the measured seam; mul/add fusion freedom
/// (the T2a finding) is inside the same tolerance class. Bindings:
/// input, output.
pub const GELU_TANH: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn gelu_tanh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let x = input[i];
    let c = x * x * x;
    let inner = x + 0.044715 * c;
    let arg = 0.7978845608028654 * inner;
    let t = tanh(arg);
    output[i] = 0.5 * x * (1.0 + t);
}
"#;

/// `layer_norm` (T3a): `[..., D]` + weight `[D]` + bias `[D]` -> the
/// values' shape. One invocation per leading row (parallelism across
/// rows only, the T2b discipline): the mean is a plain ascending add
/// chain (add-only cannot fuse, bit-exact cross-door), the variance
/// one explicit `fma` request per term (single-rounded both doors),
/// the scale `1/sqrt(var+eps)` the architecture-precision seam.
/// Params: `[D, eps_bits]` (eps arrives as `f32::to_bits`, bitcast in
/// the kernel). Bindings: values, weight, bias, output, params.
pub const LAYER_NORM: &str = r#"
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn layer_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = params[0u];
    let eps = bitcast<f32>(params[1u]);
    let rows = arrayLength(&output) / d;
    let row = gid.x;
    if (row >= rows) { return; }
    let base = row * d;

    var sum = 0.0;
    for (var i = 0u; i < d; i = i + 1u) {
        sum = sum + values[base + i];
    }
    let mean = sum / f32(d);

    var acc = 0.0;
    for (var i = 0u; i < d; i = i + 1u) {
        let dev = values[base + i] - mean;
        acc = fma(dev, dev, acc);
    }
    // (`var` is a reserved WGSL keyword — the variance is `v`.)
    let v = acc / f32(d);

    let s = 1.0 / sqrt(v + eps);

    for (var i = 0u; i < d; i = i + 1u) {
        output[base + i] = (values[base + i] - mean) * s * weight[i] + bias[i];
    }
}
"#;

/// `softmax` (T3a): `[..., D] -> [..., D]`, max-subtracted over each
/// trailing-axis row. One invocation per leading row, serial within
/// the row: the max scan uses the comparison form (finite inputs make
/// the only ±0.0 ties output-invariant), the sum of exps ascends, and
/// `exp` is evaluated twice per element — there is no runtime-sized
/// private scratch in WGSL, and a deterministic intrinsic re-evaluates
/// exactly. The max subtraction is the numerics contract (dropping it
/// overflows on large-magnitude rows). Params: `[D]`. Bindings: input,
/// output, params.
pub const SOFTMAX: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = params[0u];
    let rows = arrayLength(&output) / d;
    let row = gid.x;
    if (row >= rows) { return; }
    let base = row * d;

    var m = input[base];
    for (var i = 1u; i < d; i = i + 1u) {
        let v = input[base + i];
        if (v > m) { m = v; }
    }

    var s = 0.0;
    for (var i = 0u; i < d; i = i + 1u) {
        s = s + exp(input[base + i] - m);
    }

    for (var i = 0u; i < d; i = i + 1u) {
        output[base + i] = exp(input[base + i] - m) / s;
    }
}
"#;

/// `transpose_last2` (T3a): `[..., S, D] -> [..., D, S]`, one
/// invocation per OUTPUT element (a pure permutation — no arithmetic,
/// bit-exact cross-door). Flat index math: with leading count `L`,
/// `out[(l·D + di)·S + si] = in[(l·S + si)·D + di]`. Params: `[S, D]`.
/// Bindings: input, output, params.
pub const TRANSPOSE_LAST2: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(256)
fn transpose_last2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let s = params[0u];
    let d = params[1u];
    let sd = s * d;
    let l = i / sd;
    let r = i % sd;
    let di = r / s;
    let si = r % s;
    output[i] = input[l * sd + si * d + di];
}
"#;

/// The fused 4-D bidirectional attention kernel (T3c) — one invocation
/// per `(b, h, i)` row, serial within the row: no `[B,H,S,S]` score or
/// probability intermediate is EVER materialized (the memory-traffic
/// win; the K^T read is replaced by swapped indexing
/// `k[kv_base + j*D + dd]`).
///
/// Three passes walk the row (WGSL has no runtime-sized private
/// arrays — the score is recomputed per pass, and every pass runs the
/// SAME fma chain, so every recomputation is bit-identical):
///
/// 1. `m` — the row max, the composed softmax's exact form (first
///    element, then strict `>` comparisons) over MASKED scores
///    (masked entries are REPLACED with `f32::MIN` — the
///    `attention_mask` select semantics, applied in-kernel).
/// 2. `s` — the row sum, `j` ascending.
/// 3. the output row — `out[i,d] = Σ_j p_ij · v[j,d]` with
///    `p_ij = exp(score_ij - m) / s`, the composed matmul's
///    fma-per-term form, `j` ASCENDING per output element — written
///    j-outer with read-modify-write on the row's private output
///    slice (see the pass-3 comment in the source).
///
/// The scale rides the params buffer as bits (`1/sqrt(D)`, computed
/// with the same host expression both doors use — bit-identical), and
/// the score's first fma argument is the per-element pre-scaled
/// `q · scale` (one rounding, exactly the composed `[1]`-broadcast
/// multiply's stored value).
///
/// Params layout (`u32`s): `[B, H, S, D, scale_bits]`.
/// Bindings: q, k, v, mask, output, params (port order, output last,
/// params trailing — the house convention).
pub const FUSED_ATTENTION: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read> params: array<u32>;

fn fused_score(qi: u32, jj: u32, d_dim: u32, scale: f32, kbase: u32) -> f32 {
    var acc = 0.0;
    for (var dd = 0u; dd < d_dim; dd = dd + 1u) {
        acc = fma(q[qi + dd] * scale, k[kbase + jj * d_dim + dd], acc);
    }
    return acc;
}

@compute @workgroup_size(256)
fn attention(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let b_dim = params[0u];
    let h_dim = params[1u];
    let s_dim = params[2u];
    let d_dim = params[3u];
    let scale = bitcast<f32>(params[4u]);
    let rows = b_dim * h_dim * s_dim;
    if (r >= rows) { return; }
    let bh = r / s_dim;
    let b = bh / h_dim;
    let q_base = r * d_dim;
    let kv_base = bh * s_dim * d_dim;
    let mask_base = b * s_dim;

    // Pass 1 — the row max (the composed softmax's form: first
    // element, then strict `>`; masked entries replaced first).
    var m = fused_score(q_base, 0u, d_dim, scale, kv_base);
    if (mask[mask_base] == 0.0) { m = -3.4028234663852886e38; }
    for (var j = 1u; j < s_dim; j = j + 1u) {
        var sc = fused_score(q_base, j, d_dim, scale, kv_base);
        if (mask[mask_base + j] == 0.0) { sc = -3.4028234663852886e38; }
        if (sc > m) { m = sc; }
    }

    // Pass 2 — the row sum, j ascending.
    var s = 0.0;
    for (var j = 0u; j < s_dim; j = j + 1u) {
        var sc = fused_score(q_base, j, d_dim, scale, kv_base);
        if (mask[mask_base + j] == 0.0) { sc = -3.4028234663852886e38; }
        s = s + exp(sc - m);
    }

    // Pass 3 — the output row: out[i,d] = Σ_j p_ij · v[j,d], the
    // composed matmul's fma-per-term form, j ASCENDING per output
    // element. J-OUTER with read-modify-write on this row's private
    // output slice (only this invocation touches it): one exp per
    // (i, j) — the composed path's own exp count (its softmax kernel
    // also evaluates exp twice, sum pass and write pass). WGSL has no
    // runtime-sized private arrays to cache the row's probs, so a
    // d-outer form would pay D× the exps (the first draft's 4×-slower
    // mistake); the j-outer RMW keeps the row's D-float line hot in
    // L1 instead.
    //
    // The row is ZERO-INITIALIZED first and the accumulation runs
    // from j = 0 through the read-modify-write form: the FIRST
    // term's fma addend is the STORED 0.0 — a runtime LOAD, not a
    // literal. A literal `fma(p, v, 0.0)` addend is foldable by the
    // driver into a bare multiply (r2 #83: observed intermittently,
    // per-process-stable, ~30-40% of full-suite runs on this stack —
    // an illegal fold per SPIR-V signed-zero semantics whose only
    // visible damage is exactly this kernel's -0.0 corner: a
    // multiply yields -0.0 where the fused sum must round to +0.0,
    // breaking bit-exactness with the composed path). The
    // memory-backed addend cannot be folded, and the first term
    // matches the composed path's `acc = 0.0; acc = fma(p, v, acc)`
    // bit-for-bit. The zero-init costs one write per element — the
    // price of a corner no compiler is allowed to break.
    for (var dd = 0u; dd < d_dim; dd = dd + 1u) {
        output[q_base + dd] = 0.0;
    }
    for (var j = 0u; j < s_dim; j = j + 1u) {
        var sc = fused_score(q_base, j, d_dim, scale, kv_base);
        if (mask[mask_base + j] == 0.0) { sc = -3.4028234663852886e38; }
        let p = exp(sc - m) / s;
        for (var dd = 0u; dd < d_dim; dd = dd + 1u) {
            output[q_base + dd] =
                fma(p, v[kv_base + j * d_dim + dd], output[q_base + dd]);
        }
    }
}
"#;
