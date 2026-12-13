// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "gpu")]
// SPDX-License-Identifier: Apache-2.0

//! T4a — the golden embedding-path test (the GPU twin).
//!
//! Three claims, one per test:
//!
//! 1. **GPU vs the fixture** — the typed door's composed path against
//!    the numpy reference's expected outputs. The end-to-end seam
//!    measurement: every transcendental seam (tanh, exp, 1/sqrt) plus
//!    the legal fusion freedom, through a whole layer.
//! 2. **GPU vs the CPU twin** — the cross-door claim: the same op
//!    sequence through two doors of one crate.
//! 3. **Determinism** — two runs of the GPU path are bit-identical.

use borsalino_tensor::error::TensorError;
use borsalino_tensor::gpu::TensorGpu;
use common::{expected_bits, golden_encoder, load_fixture, vector_rel};

mod common;

/// Platform-resolved backend via Borsalino's own `init` (metal on
/// macOS, vulkan elsewhere — the concrete type is opaque here, which
/// is the point: the executor is backend-generic).
fn gpu() -> Option<impl borsalino::GpuBackend> {
    match borsalino::init() {
        Ok(b) => Some(b),
        Err(e) => {
            assert!(
                std::env::var("BORSALINO_TENSOR_REQUIRE_GPU").is_err(),
                "BORSALINO_TENSOR_REQUIRE_GPU is set but backend init failed: {e}"
            );
            eprintln!("skipping: no GPU backend ({e})");
            None
        }
    }
}

/// Run the per-case metric over every corpus entry (26 singles + 3
/// padded batch rows). The closure computes one vector-relative value.
fn run_all_cases(
    mut f: impl FnMut(&[u32], &[f32], &[f32]) -> Result<f64, TensorError>,
) -> Result<(f64, usize), TensorError> {
    let (_, index) = load_fixture();
    let mut worst = 0.0_f64;
    let mut cases = 0;
    for entry in index["singles"].as_array().expect("singles") {
        let (ids, mask) = entry_io(entry);
        worst = worst.max(f(&ids, &mask, &expected_bits(entry, "expected"))?);
        cases += 1;
    }
    for row in index["batch"]["rows"].as_array().expect("rows") {
        let (ids, mask) = entry_io(row);
        worst = worst.max(f(&ids, &mask, &expected_bits(row, "expected"))?);
        cases += 1;
    }
    Ok((worst, cases))
}

/// One entry's (ids, mask).
fn entry_io(entry: &serde_json::Value) -> (Vec<u32>, Vec<f32>) {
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
    (ids, mask)
}

#[test]
#[serial_test::serial]
fn golden_embedding_path_gpu_twin_matches_the_reference() -> Result<(), TensorError> {
    let Some(backend) = gpu() else {
        return Ok(());
    };
    let ctx = TensorGpu::new(backend).into_shared();
    let (blob, index) = load_fixture();
    let enc = golden_encoder(&blob, &index);
    let ctx_ref = &ctx;

    let (worst_rel, cases) = run_all_cases(|ids, mask, want| {
        let got = enc.forward_gpu(ctx_ref, ids, mask)?;
        Ok(vector_rel(&got, want))
    })?;
    eprintln!("golden gpu vs fixture: {cases} cases, worst rel {worst_rel:.3e}");
    assert_eq!(cases, 29);
    // MEASURED (5080, Vulkan, HEAD at test time): worst vector-rel
    // 5.155e-7 over the 29 cases. The bound, 1e-5 (~20x margin), is
    // the seam-class budget for the whole layer: the composed
    // attention seam alone is measured at 1.28e-6 (bound 1e-5), and
    // the layer composes several transcendental seams through
    // LayerNorm amplification — a semantic break (the pre-head-split
    // bug) measures 4.4e-1-class, three orders above this bound.
    assert!(
        worst_rel < 1e-5,
        "GPU twin vs fixture: worst vector-rel {worst_rel:.3e}"
    );
    Ok(())
}

#[test]
#[serial_test::serial]
fn golden_embedding_path_gpu_twin_matches_the_cpu_twin() -> Result<(), TensorError> {
    let Some(backend) = gpu() else {
        return Ok(());
    };
    let ctx = TensorGpu::new(backend).into_shared();
    let (blob, index) = load_fixture();
    let enc = golden_encoder(&blob, &index);
    let ctx_ref = &ctx;

    let (worst_rel, cases) = run_all_cases(|ids, mask, _want| {
        let want = enc.forward(ids, mask)?;
        let got = enc.forward_gpu(ctx_ref, ids, mask)?;
        Ok(vector_rel(&got, &want))
    })?;
    eprintln!("golden gpu vs cpu twin: {cases} cases, worst rel {worst_rel:.3e}");
    // The cross-door claim: the same op sequence, two doors. MEASURED
    // (5080, Vulkan): worst vector-rel 3.106e-7 — the GPU twin sits
    // as close to the CPU twin (3.106e-7) as to the numpy reference
    // (5.155e-7). Bound 1e-5, the same seam-class budget.
    assert!(
        worst_rel < 1e-5,
        "GPU twin vs CPU twin: worst vector-rel {worst_rel:.3e}"
    );
    Ok(())
}

#[test]
#[serial_test::serial]
fn golden_embedding_path_gpu_is_deterministic() -> Result<(), TensorError> {
    let Some(backend) = gpu() else {
        return Ok(());
    };
    let ctx = TensorGpu::new(backend).into_shared();
    let (blob, index) = load_fixture();
    let enc = golden_encoder(&blob, &index);
    let ctx_ref = &ctx;

    for entry in index["singles"]
        .as_array()
        .expect("singles")
        .iter()
        .take(3)
        .chain(
            index["batch"]["rows"]
                .as_array()
                .expect("rows")
                .iter()
                .take(1),
        )
    {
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
        let first = enc.forward_gpu(ctx_ref, &ids, &mask)?;
        let second = enc.forward_gpu(ctx_ref, &ids, &mask)?;
        assert_eq!(
            first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            second.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "two runs of the GPU path must be bit-identical"
        );
    }
    Ok(())
}
