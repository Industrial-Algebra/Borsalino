// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! T1 CPU reference — L3 activations (issue #71).
//!
//! `relu`'s contract is the comparison form `if x > 0.0 { x } else { 0.0 }`
//! (NOT `f32::max`, whose `-0.0` vs `+0.0` result is unspecified): every
//! fixture here is written in that form, independently of the
//! implementation under test.

mod common;

use borsalino_tensor::error::TensorError;
use borsalino_tensor::exec::Executable;
use borsalino_tensor::ops::l2::Transpose2D;
use borsalino_tensor::ops::l3::{GeluTanh, LayerNorm, Relu, Softmax, Tanh, TransposeLast2};
use common::{SENTINEL, bits, f32_layout, view};

/// The contract's exact arithmetic, written independently.
fn reference_relu(input: &[f32]) -> Vec<f32> {
    input
        .iter()
        .map(|value| if *value > 0.0 { *value } else { 0.0 })
        .collect()
}

#[test]
fn relu_matches_the_comparison_form_on_adversarial_values() {
    // Subnormals, -0.0/+0.0, the finite extremes, and negatives — the
    // classes where `f32::max` and the comparison form would disagree
    // on bits (`max` may pick either zero).
    let input = [
        1.0,
        -1.0,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1), // smallest subnormal
        -f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        1e-40,
    ];
    let layout = f32_layout(&[input.len() as u32]);
    let mut output = vec![SENTINEL; input.len()];
    Relu::execute(view(&layout, &input), &mut output).unwrap();
    let expected = reference_relu(&input);
    assert_eq!(bits(&output), bits(&expected));
    // -0.0 must come out +0.0 (bit pattern 0), not -0.0.
    assert_eq!(output[3].to_bits(), 0);
    // Subnormal positives pass through bit-identically.
    assert_eq!(output[5].to_bits(), f32::from_bits(1).to_bits());
}

#[test]
fn relu_rejects_nonfinite_inputs() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let layout = f32_layout(&[2]);
        let mut output = vec![SENTINEL; 2];
        let input = [1.0, bad];
        match Relu::execute(view(&layout, &input), &mut output) {
            Err(TensorError::NonFiniteInput { .. }) => {}
            other => panic!("non-finite {bad} must be rejected, got {other:?}"),
        }
    }
}

#[test]
fn relu_passes_shapes_through_unchanged() {
    let layout = f32_layout(&[2, 3]);
    let input = [-1.0, 2.0, -3.0, 4.0, -5.0, 6.0];
    let mut output = vec![SENTINEL; 6];
    Relu::execute(view(&layout, &input), &mut output).unwrap();
    assert_eq!(bits(&output), bits(&reference_relu(&input)));
}

#[test]
fn relu_writes_nothing_on_empty_shapes() {
    let layout = f32_layout(&[0, 4]);
    let input: [f32; 0] = [];
    let mut output: Vec<f32> = vec![];
    Relu::execute(view(&layout, &input), &mut output).unwrap();
    assert!(output.is_empty());
}

// ── T3a: tanh, gelu_tanh, layer_norm, softmax, transpose_last2 ──────

/// `tanh` fixtures are values with hand-checkable properties (0, ±1,
/// large-magnitude saturation) plus adversarial classes; the reference
/// IS `f32::tanh`, so the tests pin contract BEHAVIOR (bounds, parity,
/// saturation, monotonicity) rather than re-deriving libm.
#[test]
fn tanh_contract_values() {
    let input = [0.0f32, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0, 100.0];
    let layout = f32_layout(&[input.len() as u32]);
    let mut output = vec![SENTINEL; input.len()];
    Tanh::execute(view(&layout, &input), &mut output).unwrap();
    assert_eq!(output[0].to_bits(), 0.0f32.to_bits());
    for (i, (&x, &y)) in input.iter().zip(output.iter()).enumerate() {
        assert!((-1.0..=1.0).contains(&y), "tanh out of range at {i}: {y}");
        assert!(y.signum() == x.signum() || x == 0.0, "parity at {i}");
    }
    // Saturation.
    assert!((output[5] - 1.0).abs() < 1e-6);
    assert!((output[6] + 1.0).abs() < 1e-6);
    assert_eq!(output[7], 1.0); // tanh(100) rounds to exactly 1
    // Monotonic across the ordered fixture pair (0.5 < 1.0).
    assert!(output[3] < output[1]);
}

#[test]
fn tanh_rejects_nonfinite() {
    for bad in [f32::NAN, f32::INFINITY] {
        let layout = f32_layout(&[2]);
        let mut output = vec![SENTINEL; 2];
        let input = [0.5f32, bad];
        match Tanh::execute(view(&layout, &input), &mut output) {
            Err(TensorError::NonFiniteInput { op, .. }) => assert_eq!(op, "tanh"),
            other => panic!("expected NonFiniteInput, got {other:?}"),
        }
    }
}

/// `gelu_tanh` pinned at hand-checkable points and as an INDEPENDENT
/// chain (the same formula written out again, in the same order —
/// transcription drift between the op and the oracle fails here).
#[test]
fn gelu_tanh_matches_the_written_chain() {
    let input = [
        0.0f32,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        10.0,
        -10.0,
        f32::MIN_POSITIVE,
        1e-40,
    ];
    let reference: Vec<f32> = input
        .iter()
        .map(|&x| {
            let c = x * x * x;
            let inner = x + 0.044_715_f32 * c;
            let arg = 0.797_884_6_f32 * inner;
            0.5 * x * (1.0 + arg.tanh())
        })
        .collect();
    let layout = f32_layout(&[input.len() as u32]);
    let mut output = vec![SENTINEL; input.len()];
    GeluTanh::execute(view(&layout, &input), &mut output).unwrap();
    assert_eq!(bits(&output), bits(&reference));
    // gelu(0) = 0 exactly.
    assert_eq!(output[0].to_bits(), 0);
    // Identity-ish at small positive: gelu(x) ≈ x for tiny x.
    assert!((output[9] - f32::MIN_POSITIVE).abs() < 1e-30);
}

#[test]
fn gelu_tanh_rejects_nonfinite() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let layout = f32_layout(&[2]);
        let mut output = vec![SENTINEL; 2];
        let input = [1.0f32, bad];
        match GeluTanh::execute(view(&layout, &input), &mut output) {
            Err(TensorError::NonFiniteInput { op, .. }) => assert_eq!(op, "gelu_tanh"),
            other => panic!("expected NonFiniteInput, got {other:?}"),
        }
    }
}

#[test]
fn layer_norm_normalizes_rows_and_applies_affine() {
    // Two rows, D = 4; weight doubles, bias adds 1.
    let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, -4.0, 0.0, 4.0, -8.0];
    let weight = vec![2.0f32, 2.0, 2.0, 2.0];
    let bias = vec![1.0f32, 1.0, 1.0, 1.0];
    let v_layout = f32_layout(&[2, 4]);
    let w_layout = f32_layout(&[4]);
    let b_layout = f32_layout(&[4]);
    let mut output = vec![SENTINEL; 8];
    LayerNorm::execute(
        (
            view(&v_layout, &values),
            view(&w_layout, &weight),
            view(&b_layout, &bias),
            1e-5,
        ),
        &mut output,
    )
    .unwrap();

    // Independent oracle: f64 statistics, f32 evaluation at the end —
    // the reference's f32 accumulations land within a tight ulp of it.
    for row in 0..2 {
        let x: Vec<f64> = values[row * 4..row * 4 + 4]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let mean = x.iter().sum::<f64>() / 4.0;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        let s = 1.0 / (var + 1e-5_f64).sqrt();
        for (i, &v) in x.iter().enumerate() {
            let want = (((v - mean) * s) * 2.0 + 1.0) as f32;
            let got = output[row * 4 + i];
            assert!(
                (got - want).abs() <= 2.0 * f32::EPSILON * want.abs().max(1.0),
                "row {row} col {i}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn layer_norm_constant_row_survives_eps() {
    // A constant row has var = 0; without eps the scale is 1/0 = inf.
    // With eps the output is exactly the bias (x - mean = 0).
    let values = vec![3.0f32, 3.0, 3.0, 3.0];
    let weight = vec![1.5f32, 1.5, 1.5, 1.5];
    let bias = vec![0.25f32, 0.25, 0.25, 0.25];
    let v_layout = f32_layout(&[1, 4]);
    let w_layout = f32_layout(&[4]);
    let b_layout = f32_layout(&[4]);
    let mut output = vec![SENTINEL; 4];
    LayerNorm::execute(
        (
            view(&v_layout, &values),
            view(&w_layout, &weight),
            view(&b_layout, &bias),
            1e-5,
        ),
        &mut output,
    )
    .unwrap();
    for &y in &output {
        assert_eq!(y, 0.25);
    }
}

#[test]
fn layer_norm_contract_errors() {
    let v_layout = f32_layout(&[2, 4]);
    let w_layout = f32_layout(&[3]); // wrong D
    let b_layout = f32_layout(&[4]);
    let values = vec![0.0f32; 8];
    let weight = vec![0.0f32; 3];
    let bias = vec![0.0f32; 4];
    match LayerNorm::execute(
        (
            view(&v_layout, &values),
            view(&w_layout, &weight),
            view(&b_layout, &bias),
            1e-5,
        ),
        &mut [SENTINEL; 8],
    ) {
        Err(TensorError::InnerDimensionMismatch { op, .. }) => assert_eq!(op, "layer_norm"),
        other => panic!("expected InnerDimensionMismatch, got {other:?}"),
    }

    // Zero trailing axis rejects.
    let z_layout = f32_layout(&[2, 0]);
    let e_layout = f32_layout(&[0]);
    match LayerNorm::execute(
        (
            view(&z_layout, &[]),
            view(&e_layout, &[]),
            view(&e_layout, &[]),
            1e-5,
        ),
        &mut [],
    ) {
        Err(TensorError::EmptyTrailingAxis { op }) => assert_eq!(op, "layer_norm"),
        other => panic!("expected EmptyTrailingAxis, got {other:?}"),
    }
}

#[test]
fn softmax_rows_sum_to_one_and_stay_stable() {
    // Adversarial rows: large magnitude (the max subtraction keeps exp
    // finite), constant (uniform), single-element (exactly 1).
    let values: Vec<f32> = vec![
        1000.0, 1000.5, 999.5, // large-magnitude row
        2.0, 2.0, 2.0, // constant row -> uniform 1/3
        7.0, // single-element row -> exactly 1
    ];
    let layout = f32_layout(&[2, 3]);
    let mut output = vec![SENTINEL; 6];
    Softmax::execute(view(&layout, &values[..6]), &mut output).unwrap();
    for row in 0..2 {
        let sum: f32 = output[row * 3..row * 3 + 3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} sums to {sum}");
        for &y in &output[row * 3..row * 3 + 3] {
            assert!(y.is_finite() && y >= 0.0);
        }
    }
    // Constant row -> uniform.
    for &y in &output[3..6] {
        assert!((y - 1.0 / 3.0).abs() < 1e-6, "uniform row, got {y}");
    }

    let one_layout = f32_layout(&[1, 1]);
    let mut one_out = vec![SENTINEL; 1];
    Softmax::execute(view(&one_layout, &[7.0]), &mut one_out).unwrap();
    assert_eq!(one_out[0], 1.0);
}

#[test]
fn softmax_contract_errors() {
    // Rank 0.
    let scalar = f32_layout(&[]);
    match Softmax::execute(view(&scalar, &[1.0]), &mut [SENTINEL; 1]) {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "softmax"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
    // Zero trailing axis.
    let zero = f32_layout(&[2, 0]);
    match Softmax::execute(view(&zero, &[]), &mut []) {
        Err(TensorError::EmptyTrailingAxis { op }) => assert_eq!(op, "softmax"),
        other => panic!("expected EmptyTrailingAxis, got {other:?}"),
    }
}

#[test]
fn transpose_last2_round_trips_and_matches_direct_indexing() {
    // [2, 3, 4] -> [2, 4, 3]: direct nested-loop oracle.
    let s = 3usize;
    let d = 4usize;
    let lead = 2usize;
    let values: Vec<f32> = (0..lead * s * d).map(|i| i as f32 * 0.25 - 4.0).collect();
    let in_layout = f32_layout(&[2, 3, 4]);
    let mut output = vec![SENTINEL; lead * s * d];
    TransposeLast2::execute(view(&in_layout, &values), &mut output).unwrap();
    let mut oracle = vec![SENTINEL; lead * s * d];
    for l in 0..lead {
        for di in 0..d {
            for si in 0..s {
                oracle[l * d * s + di * s + si] = values[l * s * d + si * d + di];
            }
        }
    }
    assert_eq!(bits(&output), bits(&oracle));

    // Round trip: transpose twice == identity.
    let out_layout = f32_layout(&[2, 4, 3]);
    let mut back = vec![SENTINEL; lead * s * d];
    TransposeLast2::execute(view(&out_layout, &output), &mut back).unwrap();
    assert_eq!(bits(&back), bits(&values));
}

#[test]
fn transpose_last2_rank_2_is_transpose_2d() {
    let values: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let layout = f32_layout(&[3, 4]);
    let mut output = vec![SENTINEL; 12];
    TransposeLast2::execute(view(&layout, &values), &mut output).unwrap();
    let _out_layout = f32_layout(&[4, 3]);
    let mut output2 = vec![SENTINEL; 12];
    Transpose2D::execute(view(&layout, &values), &mut output2).unwrap();
    assert_eq!(bits(&output), bits(&output2));
    assert_eq!(
        bits(&output2),
        bits(
            &(0..12)
                .map(|i| values[(i % 3) * 4 + i / 3])
                .collect::<Vec<_>>()
        )
    );
}

// ── T3b: composed attention (the CPU reference + oracle) ─────────────

use borsalino_tensor::ops::l3::{Attention, MASK_NEG};

/// An INDEPENDENT oracle — f64 end to end, no `fma`, the scale folded
/// into the score dot product instead of a pre-scaled Q copy, the max
/// via a chain. No code shared with the reference under test beyond
/// the operand layout. The f32 reference must agree with it to ~2e-3
/// relative on these small fixtures (softmax smooths single-precision
/// error).
fn reference_attention_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: &[f32],
    (b, h, s, d): (usize, usize, usize, usize),
) -> Vec<f32> {
    let mut out = vec![0.0f32; b * h * s * d];
    let scale = 1.0 / (d as f64).sqrt();
    for bb in 0..b {
        for hh in 0..h {
            // probs row by row: for query i, over keys j.
            let mut probs = vec![0.0f64; s * s];
            for i in 0..s {
                let mut scores = Vec::with_capacity(s);
                for j in 0..s {
                    let mut sc = 0.0f64;
                    for dd in 0..d {
                        sc += q[((bb * h + hh) * s + i) * d + dd] as f64
                            * scale
                            * k[((bb * h + hh) * s + j) * d + dd] as f64;
                    }
                    sc += if mask[bb * s + j] != 0.0 {
                        0.0
                    } else {
                        f32::MIN as f64
                    };
                    scores.push(sc);
                }
                let mut mx = f64::NEG_INFINITY;
                for sc in &scores {
                    mx = mx.max(*sc);
                }
                let mut sum = 0.0f64;
                for sc in &scores {
                    sum += (sc - mx).exp();
                }
                for (j, sc) in scores.iter().enumerate() {
                    probs[i * s + j] = (sc - mx).exp() / sum;
                }
            }
            // out[i, dd] = Σ_j probs[i, j] · v[j, dd], plain f64 sums.
            for i in 0..s {
                for dd in 0..d {
                    let mut acc = 0.0f64;
                    for j in 0..s {
                        acc += probs[i * s + j] * v[((bb * h + hh) * s + j) * d + dd] as f64;
                    }
                    out[((bb * h + hh) * s + i) * d + dd] = acc as f32;
                }
            }
        }
    }
    out
}

#[test]
fn attention_reference_matches_the_f64_oracle() {
    // Small self-attention fixture: B=2, H=3, S=5, D=4, mixed mask.
    let (b, h, s, d) = (2usize, 3, 5, 4);
    let mut q = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    let mut lcg = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0
    };
    for _ in 0..b * h * s * d {
        q.push(next() * 2.0 - 1.0);
        k.push(next() * 2.0 - 1.0);
        v.push(next() * 2.0 - 1.0);
    }
    // Batch 0: all keys unmasked. Batch 1: last two keys padded.
    let mask: Vec<f32> = (0..b * s)
        .map(|i| if i < s || (i - s) < 3 { 1.0 } else { 0.0 })
        .collect();
    let dims = (b, h, s, d);
    let shapes: Vec<borsalino_tensor::layout::TensorLayout> = vec![
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, s as u32]),
    ];
    let q_v = view(&shapes[0], &q);
    let k_v = view(&shapes[1], &k);
    let v_v = view(&shapes[2], &v);
    let m_v = view(&shapes[3], &mask);
    let mut out = vec![SENTINEL; b * h * s * d];
    Attention::execute((q_v, k_v, v_v, m_v), &mut out).unwrap();
    let oracle = reference_attention_f64(&q, &k, &v, &mask, dims);
    for (i, (got, want)) in out.iter().zip(oracle.iter()).enumerate() {
        let rel = ((got - want) / want.abs().max(1e-3)).abs();
        assert!(rel < 2e-3, "index {i}: got {got}, want {want}, rel {rel}");
    }
}

#[test]
fn attention_fully_masked_row_is_uniform_and_finite() {
    // Every key masked in batch 0: each row softmaxes f32::MIN scores
    // to uniform 1/S; the output row is V's column mean (uniform
    // contraction), finite and NaN-free.
    let (b, h, s, d) = (1usize, 1, 4, 3);
    // Varied Q/K: with all-equal values every row is uniform
    // REGARDLESS of the mask, and the test cannot tell a masked row
    // from an unmasked one (the r1 #80 weak-fixture lesson).
    let q: Vec<f32> = (0..s * d).map(|i| (i % 7) as f32 * 0.11 - 0.3).collect();
    let k: Vec<f32> = (0..s * d).map(|i| (i % 5) as f32 * 0.13 - 0.2).collect();
    let v: Vec<f32> = (0..s * d).map(|i| i as f32).collect();
    let mask = vec![0.0f32; s];
    let shapes = [
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, s as u32]),
    ];
    let mut out = vec![SENTINEL; s * d];
    Attention::execute(
        (
            view(&shapes[0], &q),
            view(&shapes[1], &k),
            view(&shapes[2], &v),
            view(&shapes[3], &mask),
        ),
        &mut out,
    )
    .unwrap();
    // probs = 1/S exactly; out[i,d] = Σ_j (1/S)·v[j,d] — the same
    // fma chain the reference runs, expected written directly.
    let inv_s = 1.0f32 / s as f32;
    for i in 0..s {
        for dd in 0..d {
            let mut acc = 0.0f32;
            for j in 0..s {
                acc = inv_s.mul_add(v[j * d + dd], acc);
            }
            assert_eq!(out[i * d + dd].to_bits(), acc.to_bits());
        }
    }
}

#[test]
fn attention_padded_key_column_contributes_exactly_zero() {
    // The padded column's weight is EXACTLY 0.0 (exp underflow), so
    // its V row cannot influence the output: poison it and compare
    // against the same attention with clean V, bit-for-bit.
    let (b, h, s, d) = (1usize, 2, 5, 3);
    let mk = |seed: &mut u64| {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f32 / 16_777_216.0
    };
    let mut seed = 7u64;
    let n = b * h * s * d;
    let q: Vec<f32> = (0..n).map(|_| mk(&mut seed) * 2.0 - 1.0).collect();
    let k: Vec<f32> = (0..n).map(|_| mk(&mut seed) * 2.0 - 1.0).collect();
    let v: Vec<f32> = (0..n).map(|_| mk(&mut seed) * 2.0 - 1.0).collect();
    let mut poisoned = v.clone();
    for hh in 0..h {
        for dd in 0..d {
            // s-1 is padded in the mask below — poison its V row.
            poisoned[((hh * s) + (s - 1)) * d + dd] = 1e30;
        }
    }
    let mask = vec![1.0f32, 1.0, 1.0, 1.0, 0.0];
    let shapes = [
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, s as u32]),
    ];
    let mut out_clean = vec![SENTINEL; n];
    let mut out_poison = vec![SENTINEL; n];
    Attention::execute(
        (
            view(&shapes[0], &q),
            view(&shapes[1], &k),
            view(&shapes[2], &v),
            view(&shapes[3], &mask),
        ),
        &mut out_clean,
    )
    .unwrap();
    Attention::execute(
        (
            view(&shapes[0], &q),
            view(&shapes[1], &k),
            view(&shapes[2], &poisoned),
            view(&shapes[3], &mask),
        ),
        &mut out_poison,
    )
    .unwrap();
    assert_eq!(bits(&out_clean), bits(&out_poison));
}

#[test]
fn attention_mask_neg_is_f32_min() {
    // The pinned additive value (the candle/HF convention).
    assert_eq!(MASK_NEG.to_bits(), f32::MIN.to_bits());
}

#[test]
fn attention_contract_errors() {
    let (b, h, s, d) = (2usize, 2, 3, 2);
    let n = b * h * s * d;
    let q = vec![0.0f32; n];
    let k = vec![0.0f32; n];
    let v = vec![0.0f32; n];
    let mask = vec![1.0f32; b * s];
    let good = [
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
        f32_layout(&[b as u32, s as u32]),
    ];
    // Sanity: the good fixture passes.
    let mut out = vec![SENTINEL; n];
    Attention::execute(
        (
            view(&good[0], &q),
            view(&good[1], &k),
            view(&good[2], &v),
            view(&good[3], &mask),
        ),
        &mut out,
    )
    .unwrap();
    assert_eq!(out, vec![0.0f32; n]);

    // Rank: a 3-D Q.
    let rank3 = f32_layout(&[h as u32, s as u32, d as u32]);
    let err = Attention::execute(
        (
            view(&rank3, &q),
            view(&good[1], &k),
            view(&good[2], &v),
            view(&good[3], &mask),
        ),
        &mut vec![SENTINEL; n],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TensorError::RankMismatch {
            op: "attention",
            port: 0,
            ..
        }
    ));

    // K disagrees with Q (BatchDimensionMismatch).
    let k_bad = f32_layout(&[b as u32, h as u32, (s + 1) as u32, d as u32]);
    let err = Attention::execute(
        (
            view(&good[0], &q),
            view(&k_bad, &k),
            view(&good[2], &v),
            view(&good[3], &mask),
        ),
        &mut vec![SENTINEL; n],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TensorError::BatchDimensionMismatch {
            op: "attention",
            ..
        }
    ));

    // The mask's sequence axis disagrees (BroadcastIncompatible).
    let m_bad = f32_layout(&[b as u32, (s + 1) as u32]);
    let err = Attention::execute(
        (
            view(&good[0], &q),
            view(&good[1], &k),
            view(&good[2], &v),
            view(&m_bad, &mask),
        ),
        &mut vec![SENTINEL; n],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TensorError::BroadcastIncompatible {
            op: "attention",
            ..
        }
    ));

    // Nonfinite operands reject.
    let mut q_nan = q.clone();
    q_nan[3] = f32::NAN;
    let err = Attention::execute(
        (
            view(&good[0], &q_nan),
            view(&good[1], &k),
            view(&good[2], &v),
            view(&good[3], &mask),
        ),
        &mut vec![SENTINEL; n],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TensorError::NonFiniteInput {
            op: "attention",
            port: 0,
            ..
        }
    ));
}

#[test]
fn attention_writes_nothing_on_empty_shapes() {
    // S=0, D=0, B=0, H=0 — the empty contracts (output empty, no
    // dispatch of the softmax on a zero trailing axis).
    for (b, h, s, d) in [(2, 1, 0, 3), (2, 1, 3, 0), (0, 2, 3, 2), (2, 0, 3, 2)] {
        let n = b * h * s * d;
        let q = vec![0.0f32; n];
        let k = vec![0.0f32; n];
        let v = vec![0.0f32; n];
        let m_len = b * s;
        let mask = vec![1.0f32; m_len];
        let shapes = [
            f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
            f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
            f32_layout(&[b as u32, h as u32, s as u32, d as u32]),
            f32_layout(&[b as u32, s as u32]),
        ];
        let mut out = vec![SENTINEL; n];
        Attention::execute(
            (
                view(&shapes[0], &q),
                view(&shapes[1], &k),
                view(&shapes[2], &v),
                view(&shapes[3], &mask),
            ),
            &mut out,
        )
        .unwrap();
        assert_eq!(out.len(), n);
        if n == 0 {
            assert!(out.is_empty());
        }
    }
}

// ── T3b r1: the mask step + the reviewer's P1 cases ─────────────────

use borsalino_tensor::ops::l3::AttentionMask;

#[test]
fn attention_mask_selects_exactly() {
    // scores [1,2,3,3] against mask [1,1,1,3] (the [B,1,1,S]
    // broadcast form): unmasked scores pass through bit-identically,
    // masked ones become exactly f32::MIN.
    let scores: Vec<f32> = (0..18).map(|i| i as f32 * 0.7 - 6.0).collect();
    // Poison the values that WILL be masked: an additive design would
    // add; a replace design ignores the original entirely.
    let mut scores = scores;
    for hh in 0..2 {
        for i in 0..3 {
            let j = if i == 1 { 2 } else { 0 }; // masked columns
            scores[(hh * 3 + i) * 3 + j] = 1e38;
        }
    }
    let mask = vec![0.0f32, 1.0, 0.0]; // [1,1,1,3]
    let s_shape = f32_layout(&[1, 2, 3, 3]);
    let m_shape = f32_layout(&[1, 1, 1, 3]);
    let mut out = vec![SENTINEL; 18];
    AttentionMask::execute((view(&s_shape, &scores), view(&m_shape, &mask)), &mut out).unwrap();
    for hh in 0..2 {
        for i in 0..3 {
            for j in 0..3 {
                let got = out[(hh * 3 + i) * 3 + j];
                let want = if j == 1 {
                    scores[(hh * 3 + i) * 3 + j]
                } else {
                    MASK_NEG
                };
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }
}

#[test]
fn attention_mask_rejects_nonfinite_scores() {
    let mut scores = vec![0.0f32; 4];
    scores[2] = f32::INFINITY;
    let s_shape = f32_layout(&[2, 2]);
    let m_shape = f32_layout(&[2, 2]);
    let err = AttentionMask::execute(
        (view(&s_shape, &scores), view(&m_shape, &[1.0; 4])),
        &mut [SENTINEL; 4],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TensorError::NonFiniteInput {
            op: "attention_mask",
            port: 0,
            ..
        }
    ));
}

#[test]
fn attention_extreme_scores_keep_the_mask_guarantees() {
    // r1 #81 P1: the three reviewer cases. B=H=1, S=2, D=1, Q=[1,1],
    // V=[2,6] — scale 1, scores are the raw products.
    let q = vec![1.0f32, 1.0];
    let v = vec![2.0f32, 6.0];
    let run = |k: &[f32], mask: &[f32]| -> Vec<f32> {
        let shapes = [f32_layout(&[1, 1, 2, 1]), f32_layout(&[1, 1, 2, 1])];
        let m = f32_layout(&[1, 2]);
        let mut out = vec![SENTINEL; 2];
        Attention::execute(
            (
                view(&shapes[0], &q),
                view(&shapes[1], k),
                view(&shapes[1], &v),
                view(&m, mask),
            ),
            &mut out,
        )
        .expect("attention");
        out
    };
    // Case A — K=[0, 1e38], mask=[0,0] (fully masked): every score is
    // REPLACED by MIN, so the row is uniform regardless of the huge
    // raw score (the additive form left 1e38 + MIN well above MIN and
    // produced a non-uniform row).
    let out = run(&[0.0, 1e38], &[0.0, 0.0]);
    assert_eq!(out, vec![4.0, 4.0], "fully masked with huge K: uniform");
    // Case C — K=[-1e38, -1e38], mask=[0,0]: the additive form
    // overflowed MIN + -1e38 to -inf and produced NaN; replace is
    // uniform.
    let out = run(&[-1e38, -1e38], &[0.0, 0.0]);
    assert!(out.iter().all(|x| x.is_finite()), "no NaN");
    assert_eq!(
        out,
        vec![4.0, 4.0],
        "fully masked with huge negative K: uniform"
    );
    // Case B — K=[MIN, 0], mask=[1,0]: the UNMASKED score is itself
    // exactly MIN, indistinguishable from the floor. The row
    // softmax([MIN, MIN]) IS uniform — the documented corner (see the
    // Attention contract: no finite floor can close it).
    let out = run(&[f32::MIN, 0.0], &[1.0, 0.0]);
    assert_eq!(
        out,
        vec![4.0, 4.0],
        "unmasked score == floor: the documented corner"
    );
}

#[test]
fn attention_rejects_nonbinary_masks_before_any_work() {
    // r1 #81 P1: Q=K=[0,0], V=[2,6], mask=[1, 0.5] — InvalidMask at
    // index 1, BEFORE the output is touched.
    let shapes = [f32_layout(&[1, 1, 2, 1]), f32_layout(&[1, 1, 2, 1])];
    let m = f32_layout(&[1, 2]);
    let mut out = vec![SENTINEL; 2];
    let err = Attention::execute(
        (
            view(&shapes[0], &[0.0, 0.0]),
            view(&shapes[1], &[0.0, 0.0]),
            view(&shapes[1], &[2.0, 6.0]),
            view(&m, &[1.0, 0.5]),
        ),
        &mut out,
    )
    .unwrap_err();
    match err {
        TensorError::InvalidMask {
            op,
            port,
            index,
            value_bits,
        } => {
            assert_eq!((op, port, index), ("attention", 3, 1));
            assert_eq!(f32::from_bits(value_bits), 0.5);
        }
        other => panic!("expected InvalidMask, got {other:?}"),
    }
    // The output is untouched (validation precedes all work).
    assert_eq!(out, vec![SENTINEL; 2]);
}

#[test]
fn attention_huge_but_empty_shape_is_ok_without_panic() {
    // r1 #81 P1: [0, 1, u32::MAX, 0] — the output is empty, but the
    // S-by-S softmax scratch alone would overflow capacity if
    // allocated. Validation runs, then the empty short-circuit.
    let n = 0usize;
    let q = vec![0.0f32; n];
    let k = vec![0.0f32; n];
    let v = vec![0.0f32; n];
    let mask = vec![1.0f32; 0];
    let shapes = [
        f32_layout(&[0, 1, u32::MAX, 0]),
        f32_layout(&[0, 1, u32::MAX, 0]),
        f32_layout(&[0, 1, u32::MAX, 0]),
        f32_layout(&[0, u32::MAX]),
    ];
    let mut out: Vec<f32> = Vec::new();
    Attention::execute(
        (
            view(&shapes[0], &q),
            view(&shapes[1], &k),
            view(&shapes[2], &v),
            view(&shapes[3], &mask),
        ),
        &mut out,
    )
    .expect("empty attention is Ok");
    assert!(out.is_empty());
}
