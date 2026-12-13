// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! T4a — the golden embedding-path test (the CPU twin vs the fixture).
//!
//! The fixture (`tests/fixtures/golden_minilm_path/`) carries the
//! verbatim published MiniLM layer-0 weights and the expected path
//! outputs computed by the numpy f32 reference stack implementing OUR
//! contract semantics (select-MIN masking, q-pre-scale, tanh gelu).
//! The CPU twin is the oracle door: every step is the Executable
//! reference arithmetic, so the comparison here measures
//! order-of-operations differences between two trusted f32 stacks
//! (numpy/BLAS blocking vs the contract's fixed accumulation orders).

mod common;

use borsalino_tensor::error::TensorError;
use common::{expected_bits, golden_encoder, load_fixture, max_abs, vector_rel};

#[test]
#[should_panic(expected = "non-finite")]
fn golden_metrics_reject_a_nan_in_max_abs() {
    // r2 #83 P2: f64::max(0.0, NaN) == 0.0 — a NaN difference folded
    // away and max_abs returned 0.0 (a pass). The asserts now fire
    // before the fold.
    let _ = max_abs(&[f32::NAN, 1.0], &[1.0, 1.0]);
}

#[test]
fn reshape_rule_check_validates_arity_and_rank() {
    // r2 #83 P1: the count-based gate bypassed `infer` (which refuses
    // for this rule), so it also bypassed the arity check — empty
    // inputs PANICKED at inputs[0], and a rank-2 dims port silently
    // passed the count comparison.
    use borsalino_tensor::layout::Shape;
    use borsalino_tensor::op::TensorOp;
    use borsalino_tensor::ops::l0::Reshape;

    let out = Shape::new(&[1]).expect("fixture");
    match Reshape::SHAPE_RULE.check("reshape", &[], &out) {
        Err(TensorError::ArityMismatch { op, expected, got }) => {
            assert_eq!((op, expected, got), ("reshape", 2, 0));
        }
        other => panic!("expected ArityMismatch, got {other:?}"),
    }

    let a = Shape::new(&[1, 1]).expect("fixture");
    let dims2 = Shape::new(&[1, 1]).expect("fixture");
    match Reshape::SHAPE_RULE.check("reshape", &[&a, &dims2], &out) {
        Err(TensorError::RankMismatch { op, port, .. }) => {
            assert_eq!((op, port), ("reshape", 1));
        }
        other => panic!("expected RankMismatch, got {other:?}"),
    }

    // And the healthy path still validates by count.
    let dims1 = Shape::new(&[1]).expect("fixture");
    assert!(
        Reshape::SHAPE_RULE
            .check("reshape", &[&a, &dims1], &out)
            .is_ok()
    );
}

#[test]
#[should_panic(expected = "non-finite")]
fn golden_metrics_reject_a_nan_output() {
    // T4a r1 P2: a NaN metric disappears through f64::max — the
    // helper must fail loudly instead.
    let _ = vector_rel(&[f32::NAN, 1.0], &[1.0, 1.0]);
}

#[test]
#[should_panic(expected = "lengths differ")]
fn golden_metrics_reject_a_truncated_output() {
    // A missing tail is otherwise silently zipped away.
    let _ = vector_rel(&[1.0], &[1.0, 1.0]);
}

#[test]
#[should_panic(expected = "empty comparison vector")]
fn golden_metrics_reject_an_empty_pair() {
    // An empty comparison is NaN through 0/0 — rejected up front.
    let _ = vector_rel(&[], &[]);
}

#[test]
fn golden_metrics_accept_the_healthy_case() {
    let rel = vector_rel(&[1.0, 2.0], &[1.0, 2.0]);
    assert_eq!(rel, 0.0);
}

#[test]
fn malformed_encoder_configurations_fail_typed_never_panic() -> Result<(), TensorError> {
    // T4a r1 P1: the public fields are legal to mutate — a zero row
    // count, an empty table, an indivisible width must fail through
    // the typed door BEFORE any division. The reviewer's three
    // reproducers (word_rows=0, heads=0, word.clear()) plus the
    // exactness class.
    let (blob, index) = load_fixture();
    let base = golden_encoder(&blob, &index);
    let s = base.validate();
    assert!(s.is_ok(), "the fixture's own configuration is valid");

    let mut enc = base.clone();
    enc.word_rows = 0;
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { op, message }) => {
            assert_eq!(op, "sentence_encoder");
            assert!(message.contains("word_rows"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }

    let mut enc = base.clone();
    enc.heads = 0;
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { message, .. }) => {
            assert!(message.contains("heads"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }

    let mut enc = base.clone();
    enc.word.clear();
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { message, .. }) => {
            assert!(message.contains("word table"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }

    let mut enc = base.clone();
    enc.heads = 7; // 384 % 7 != 0
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { message, .. }) => {
            assert!(message.contains("divisible"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }

    let mut enc = base.clone();
    enc.token_type.truncate(383); // not [2, H]
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { message, .. }) => {
            assert!(message.contains("token_type"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }

    let mut enc = base.clone();
    enc.eps = f32::NAN;
    match enc.forward(&[0], &[1.0]) {
        Err(TensorError::InvalidPathConfig { message, .. }) => {
            assert!(message.contains("eps"), "{message}");
        }
        other => panic!("expected InvalidPathConfig, got {other:?}"),
    }
    Ok(())
}

#[test]
fn reshape_inference_refuses_rather_than_fabricates() {
    // T4a r1 P2: infer_shape on the one data-shaped rule must refuse
    // with the dedicated error — the previous placeholder return made
    // the generic check reject a VALID [2,3] -> [3,2] reshape and
    // could have validated a wrong one.
    use borsalino_tensor::layout::Shape;
    use borsalino_tensor::op::TensorOp;
    use borsalino_tensor::ops::l0::Reshape;

    let a = Shape::new(&[2, 3]).expect("fixture");
    let dims = Shape::new(&[2]).expect("fixture");
    match Reshape::infer_shape(&[&a, &dims]) {
        Err(TensorError::ReshapeOutputIsData { op }) => assert_eq!(op, "reshape"),
        other => panic!("expected ReshapeOutputIsData, got {other:?}"),
    }

    // The sound generic declared-output gate: COUNT-based.
    let out = Shape::new(&[3, 2]).expect("fixture");
    assert!(
        Reshape::SHAPE_RULE
            .check("reshape", &[&a, &dims], &out)
            .is_ok()
    );
    let wrong = Shape::new(&[2, 2]).expect("fixture");
    match Reshape::SHAPE_RULE.check("reshape", &[&a, &dims], &wrong) {
        Err(TensorError::ReshapeCountMismatch { expected, got, .. }) => {
            assert_eq!((expected, got.as_slice()), (6, &[2, 2][..]));
        }
        other => panic!("expected ReshapeCountMismatch, got {other:?}"),
    }
}

#[test]
fn golden_embedding_path_cpu_twin_matches_the_reference() -> Result<(), TensorError> {
    let (blob, index) = load_fixture();
    let enc = golden_encoder(&blob, &index);

    let mut worst_rel = 0.0_f64;
    let mut worst_abs = 0.0_f64;
    let mut cases = 0;

    for entry in index["singles"].as_array().expect("singles") {
        let ids: Vec<u32> = entry["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_u64().expect("u32") as u32)
            .collect();
        let mask: Vec<f32> = entry["mask"]
            .as_array()
            .expect("mask")
            .iter()
            .map(|v| v.as_f64().expect("f32") as f32)
            .collect();
        let want = expected_bits(entry, "expected");
        let got = enc.forward(&ids, &mask)?;
        assert_eq!(got.len(), want.len());
        let rel = vector_rel(&got, &want);
        let abs = max_abs(&got, &want);
        worst_rel = worst_rel.max(rel);
        worst_abs = worst_abs.max(abs);
        cases += 1;
        eprintln!(
            "golden cpu '{}' S={}: rel {rel:.3e} abs {abs:.3e}",
            entry["text"].as_str().unwrap_or("?"),
            ids.len()
        );
    }

    // The batch rows: the padded forms (the mask path — the singles
    // are all-unmasked), pinned row-for-row.
    for row in index["batch"]["rows"].as_array().expect("rows") {
        let ids: Vec<u32> = row["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_u64().expect("u32") as u32)
            .collect();
        let mask: Vec<f32> = row["mask"]
            .as_array()
            .expect("mask")
            .iter()
            .map(|v| v.as_f64().expect("f32") as f32)
            .collect();
        let want = expected_bits(row, "expected");
        let got = enc.forward(&ids, &mask)?;
        assert_eq!(got.len(), want.len());
        worst_rel = worst_rel.max(vector_rel(&got, &want));
        worst_abs = worst_abs.max(max_abs(&got, &want));
        cases += 1;
    }
    eprintln!("golden cpu batch rows: included, worst now {worst_rel:.3e}");

    assert_eq!(cases, 29, "26 singles + 3 padded batch rows");
    // MEASURED (5080 box, numpy 2.5.5 f32 vs the contract's CPU ops):
    // worst vector-rel 5.3e-7 over the 29 cases (the printed values).
    // The pinned bound, 1e-5 (~20x margin), tolerates the CPU-tanh
    // libm seam across CI platforms while still catching a semantic
    // break — the pre-head-split bug measured 4.4e-1.
    assert!(
        worst_rel < 1e-5,
        "CPU twin vs fixture: worst vector-rel {worst_rel:.3e} (abs {worst_abs:.3e})"
    );
    Ok(())
}
