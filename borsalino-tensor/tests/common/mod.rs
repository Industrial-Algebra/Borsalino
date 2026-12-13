// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the T1 CPU-reference tests.
//!
//! Each integration-test binary compiles this module separately, so a helper
//! used by only one of them reads as dead code in the others.
#![allow(dead_code)]

use std::path::Path;

use borsalino_tensor::dtype::Dtype;
use borsalino_tensor::exec::View;
use borsalino_tensor::layout::{Shape, TensorLayout};
use borsalino_tensor::path::SentenceEncoder;

/// A shape, panicking when the fixture itself is invalid.
pub fn shape(dims: &[u32]) -> Shape {
    Shape::new(dims).expect("fixture shapes are valid")
}

/// A row-major layout of the given dtype.
pub fn layout(dtype: Dtype, dims: &[u32]) -> TensorLayout {
    TensorLayout::row_major(dtype, shape(dims)).expect("fixture layouts are valid")
}

/// A row-major f32 layout.
pub fn f32_layout(dims: &[u32]) -> TensorLayout {
    layout(Dtype::F32, dims)
}

/// A row-major u32 layout (an index operand).
pub fn u32_layout(dims: &[u32]) -> TensorLayout {
    layout(Dtype::U32, dims)
}

/// An f32 operand view.
pub fn view<'a>(layout: &'a TensorLayout, data: &'a [f32]) -> View<'a, f32> {
    View::new(layout, data)
}

/// A u32 operand view (an index or dims operand).
pub fn u32_view<'a>(layout: &'a TensorLayout, data: &'a [u32]) -> View<'a, u32> {
    View::new(layout, data)
}

/// The raw bit patterns of an f32 slice — the determinism comparison unit.
pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The sentinel a "the output must not be touched" assertion fills a buffer
/// with. Distinct from every fixture value used in these tests.
pub const SENTINEL: f32 = -1234.5678;

/// Run `work` on a worker thread and fail the test if it has not finished
/// within `limit`.
///
/// Nothing in the reference may take proportional-to-a-declared-dimension
/// time when the work itself is empty, so a timeout is the assertion: a hung
/// loop fails the test instead of wedging the suite. The worker is detached
/// rather than joined — the process exit kills a straggler.
pub fn within(limit: std::time::Duration, work: impl FnOnce() + Send + 'static) {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        work();
        let _ = sender.send(());
    });
    assert!(
        matches!(receiver.recv_timeout(limit), Ok(())),
        "the op did not finish within {limit:?}: an empty dimension is being iterated"
    );
}

// ── The golden embedding-path fixture loaders (T4a) ─────────────────────
// Shared by tests/golden_embedding.rs (the CPU twin) and
// tests/gpu_golden.rs (the GPU twin).

/// The committed fixture's index + the f32-LE word blob.
pub fn load_fixture() -> (Vec<u32>, serde_json::Value) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_minilm_path");
    let bytes = std::fs::read(dir.join("weights.bin")).expect("weights.bin");
    // f32 LE words — the index's offsets/counts are in elements.
    let blob: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("index.json")).expect("index"))
            .expect("index.json parses");
    (blob, index)
}

/// One named weight as f32s from the blob.
pub fn golden_tensor(blob: &[u32], index: &serde_json::Value, name: &str) -> Vec<f32> {
    let e = &index["tensors"][name];
    let offset = e["offset"].as_u64().expect("offset") as usize;
    let count = e["count"].as_u64().expect("count") as usize;
    blob[offset..offset + count]
        .iter()
        .map(|&bits| f32::from_bits(bits))
        .collect()
}

/// A (weight, bias) pair by its two index keys.
pub fn golden_pair(
    blob: &[u32],
    index: &serde_json::Value,
    w_key: &str,
    b_key: &str,
) -> (Vec<f32>, Vec<f32>) {
    (
        golden_tensor(blob, index, w_key),
        golden_tensor(blob, index, b_key),
    )
}

/// The fixture-derived encoder.
pub fn golden_encoder(blob: &[u32], index: &serde_json::Value) -> SentenceEncoder {
    let word_rows = index["tensors"]["word"]["shape"][0].as_u64().expect("rows") as u32;
    SentenceEncoder {
        word: golden_tensor(blob, index, "word"),
        word_rows,
        pos: golden_tensor(blob, index, "pos"),
        token_type: golden_tensor(blob, index, "type"),
        embed_ln: golden_pair(blob, index, "e_ln_w", "e_ln_b"),
        query: golden_pair(blob, index, "wq", "bq"),
        key: golden_pair(blob, index, "wk", "bk"),
        value: golden_pair(blob, index, "wv", "bv"),
        attn_out: golden_pair(blob, index, "wo", "bo"),
        attn_ln: golden_pair(blob, index, "a_ln_w", "a_ln_b"),
        ffn_up: golden_pair(blob, index, "w1", "b1"),
        ffn_down: golden_pair(blob, index, "w2", "b2"),
        out_ln: golden_pair(blob, index, "o_ln_w", "o_ln_b"),
        heads: 12,
        eps: 1e-12,
    }
}

/// Expected bits -> f32s.
pub fn expected_bits(entry: &serde_json::Value, key: &str) -> Vec<f32> {
    entry[key]
        .as_array()
        .expect("expected array")
        .iter()
        .map(|v| f32::from_bits(u32::from_str_radix(v.as_str().expect("hex"), 16).expect("bits")))
        .collect()
}

/// Vector-relative error: ||got - want||_2 / ||want||_2 — the honest
/// embedding metric (per-element relative is unstable near zero
/// components).
///
/// Panics (deliberately — a test helper failing loudly) on the
/// corrupt-output shapes that would otherwise vanish: unequal or
/// empty lengths (a truncated tail is silently dropped by zip, an
/// empty pair is NaN), non-finite components on either side (NaN
/// metrics disappear through `f64::max`), or an all-zero `want`
/// (NaN denominator). T4a r1 P2.
pub fn vector_rel(got: &[f32], want: &[f32]) -> f64 {
    assert!(!got.is_empty(), "empty comparison vector");
    assert_eq!(got.len(), want.len(), "comparison lengths differ");
    for (name, v) in [("got", got), ("want", want)] {
        for (i, x) in v.iter().enumerate() {
            assert!(x.is_finite(), "{name}[{i}] is non-finite ({x})");
        }
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &w) in got.iter().zip(want) {
        num += ((g - w) as f64) * ((g - w) as f64);
        den += (w as f64) * (w as f64);
    }
    assert!(den > 0.0, "the reference vector is all zeros");
    let rel = num.sqrt() / den.sqrt();
    assert!(rel.is_finite(), "the metric is non-finite");
    rel
}

/// The maximum absolute elementwise difference — the same hard
/// assertions as [`vector_rel`] (non-finite differences must fail,
/// not fold away).
pub fn max_abs(got: &[f32], want: &[f32]) -> f64 {
    // The component-finiteness asserts run BEFORE the fold: a NaN
    // difference folds away through f64::max (max returns the
    // non-NaN operand — r2 #83 P2 measured max_abs(&[NAN], &[1.0])
    // == 0.0), so the assert-after would never fire.
    assert!(!got.is_empty(), "empty comparison vector");
    assert_eq!(got.len(), want.len(), "comparison lengths differ");
    for (name, v) in [("got", got), ("want", want)] {
        for (i, x) in v.iter().enumerate() {
            assert!(x.is_finite(), "{name}[{i}] is non-finite ({x})");
        }
    }
    got.iter()
        .zip(want)
        .map(|(&g, &w)| ((g - w) as f64).abs())
        .fold(0.0, f64::max)
}
