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
