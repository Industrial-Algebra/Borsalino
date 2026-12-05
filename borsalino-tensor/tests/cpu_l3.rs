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
