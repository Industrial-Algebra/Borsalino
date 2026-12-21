// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "gpu")]

//! Typed-execution API tests (T2d-2) — the `GpuTensor` door.
//!
//! Two families:
//!
//! 1. **Oracles** — every typed op against an independently written
//!    host reference (the same discipline as gpu_l0/l1/l2, through the
//!    typed door: upload once, op, read back once).
//! 2. **The door itself** — the chained no-round-trip equivalence
//!    (typed chain == harness chain, bit-for-bit), the
//!    empty-operand contract values pinned against the harness
//!    entries' dispatched results, the weight store over section
//!    views, and determinism.
//!
//! GPU tests skip without a device (the `gpu()` helper);
//! `BORSALINO_TENSOR_REQUIRE_GPU=1` makes the skip a failure.

mod common;

use borsalino::GpuBackend as _;
use borsalino_tensor::error::TensorError;
use borsalino_tensor::gpu::TensorGpu;
use borsalino_tensor::gpu::typed::GpuTensor;
use borsalino_tensor::gpu::weights::WeightStore;
use borsalino_tensor::layout::Shape;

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

/// A backend whose every call fails — the guards under test run BEFORE
/// any backend call (the #74 r1 technique, carried into T2d-2).
struct ErrBackend;

impl borsalino::GpuBackend for ErrBackend {
    fn init() -> borsalino::Result<Self> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn compile(&self, _entry: &str, _wgsl: &str) -> borsalino::Result<borsalino::ComputePipeline> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn create_buffer<T: borsalino::bytemuck::Pod>(
        &self,
        _data: &[T],
    ) -> borsalino::Result<borsalino::GpuBuffer> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn create_buffer_uninit<T: borsalino::bytemuck::Pod>(
        &self,
        _len: usize,
    ) -> borsalino::Result<borsalino::GpuBuffer> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn dispatch(
        &self,
        _pipeline: &borsalino::ComputePipeline,
        _buffers: &[&borsalino::GpuBuffer],
        _workgroups: (u32, u32, u32),
    ) -> borsalino::Result<()> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn dispatch_ex(
        &self,
        _pipeline: &borsalino::ComputePipeline,
        _buffers: &[&borsalino::GpuBuffer],
        _workgroups: (u32, u32, u32),
        _threads_per_group: (u32, u32, u32),
    ) -> borsalino::Result<()> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn dispatch_v_ex(
        &self,
        _pipeline: &borsalino::ComputePipeline,
        _views: &[borsalino::GpuBufferView<'_>],
        _workgroups: (u32, u32, u32),
        _threads_per_group: (u32, u32, u32),
    ) -> borsalino::Result<()> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn read_buffer<T: borsalino::bytemuck::Pod>(
        &self,
        _buffer: &borsalino::GpuBuffer,
    ) -> borsalino::Result<Vec<T>> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn timestamp(&self) -> borsalino::Result<u64> {
        Err(borsalino::GpuError::NoBackend)
    }
    fn storage_offset_alignment(&self) -> u64 {
        // The 5080's Vulkan limit — lets the CPU-only regression below
        // exercise the alignment pre-check without a GPU.
        16
    }
}

// ── CPU-only guard-order regressions (r1 #78 P2) ─────────────────────
//
// ErrBackend fails every backend call; a guard that runs BEFORE the
// backend produces its own error type, which is exactly what these
// assert — the gate ordering, not the failure.

#[test]
fn typed_from_host_span_check_precedes_upload() {
    let ctx = TensorGpu::new(ErrBackend).into_shared();
    // A span mismatch must reject at the gate — NOT at the (failing)
    // upload. If the ordering broke, this would be GpuDispatch.
    let err = GpuTensor::from_host(&ctx, &[1.0; 5], &Shape::new(&[2, 3]).expect("fixture"))
        .expect_err("span mismatch");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::ByteLenMismatch { .. }
        ),
        "span check must fire before the upload, got {err:?}"
    );
}

#[test]
fn weight_store_validation_precedes_upload() {
    let ctx = TensorGpu::new(ErrBackend).into_shared();
    use borsalino_tensor::manifest::{
        DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
    };
    // Overlapping spans: validate_manifest rejects BEFORE the (failing)
    // section upload.
    let manifest = TensorManifest {
        entries: vec![
            ManifestEntry {
                name: "a".to_string(),
                shape: vec![2],
                byte_offset: 0,
                byte_len: 8,
            },
            ManifestEntry {
                name: "b".to_string(),
                shape: vec![2],
                byte_offset: 4,
                byte_len: 8,
            },
        ],
        dtype: ManifestDtype::F32,
        layout: ManifestLayout::RowMajorContiguous,
        determinism: DeterminismPolicy::pinned(),
    };
    let err = WeightStore::device(&ctx, &manifest, &[0u8; 16]).expect_err("overlap");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::OverlappingEntries { .. }
        ),
        "manifest validation must fire before the upload, got {err:?}"
    );
}

#[test]
fn weight_store_alignment_precedes_upload() {
    let ctx = TensorGpu::new(ErrBackend).into_shared();
    use borsalino_tensor::manifest::{
        DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
    };
    // A VALID manifest whose second entry sits at byte 8: 4-aligned
    // (the f32 contract) but not 16-aligned (ErrBackend's declared
    // limit, above). The alignment pre-check fires BEFORE the upload.
    let manifest = TensorManifest {
        entries: vec![
            ManifestEntry {
                name: "a".to_string(),
                shape: vec![2],
                byte_offset: 0,
                byte_len: 8,
            },
            ManifestEntry {
                name: "b".to_string(),
                shape: vec![1],
                byte_offset: 8,
                byte_len: 4,
            },
        ],
        dtype: ManifestDtype::F32,
        layout: ManifestLayout::RowMajorContiguous,
        determinism: DeterminismPolicy::pinned(),
    };
    let err = WeightStore::device(&ctx, &manifest, &[0u8; 12]).expect_err("misaligned");
    match &err {
        borsalino_tensor::error::TensorError::UnalignedOffset {
            name,
            offset,
            alignment,
        } => {
            assert_eq!(name, "b");
            assert_eq!(*offset, 8);
            assert_eq!(*alignment, 16);
        }
        _ => panic!("alignment pre-check must fire before the upload, got {err:?}"),
    }
}

// ── helpers ───────────────────────────────────────────────────────────

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

// ── Construction ──────────────────────────────────────────────────────

#[test]
#[serial_test::serial]
fn typed_roundtrip_is_bit_identical() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = (0..24).map(|i| (i % 7) as f32 * 0.25 - 1.0).collect();
    let t =
        GpuTensor::from_host(&ctx, &data, &Shape::new(&[4, 6]).expect("fixture")).expect("upload");
    assert_eq!(bits(&t.to_host().expect("readback")), bits(&data));
}

#[test]
#[serial_test::serial]
fn typed_from_host_span_mismatch_rejects() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let err = GpuTensor::from_host(&ctx, &[1.0; 5], &Shape::new(&[2, 3]).expect("fixture"))
        .expect_err("span mismatch");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::ByteLenMismatch { .. }
        ),
        "{err:?}"
    );
}

#[test]
fn typed_upload_failure_maps_to_gpu_dispatch() {
    // CPU-only: the ErrBackend rejects the upload itself.
    let ctx = TensorGpu::new(ErrBackend).into_shared();
    let err = GpuTensor::from_host(&ctx, &[1.0, 2.0], &Shape::new(&[2]).expect("fixture"))
        .expect_err("upload fails");
    assert!(
        matches!(err, borsalino_tensor::error::TensorError::GpuDispatch { op, .. } if op == "GpuTensor::from_host"),
        "{err:?}"
    );
}

// ── Op oracles through the typed door ─────────────────────────────────

#[test]
#[serial_test::serial]
fn typed_relu_matches_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = vec![-2.0, -0.0, 0.0, 0.5, -1.5, 3.0];
    let t = GpuTensor::from_host(&ctx, &data, &Shape::new(&[6]).expect("fixture")).expect("upload");
    let got = t.relu().expect("relu").to_host().expect("readback");
    let want: Vec<f32> = data.iter().map(|x| x.max(0.0)).collect();
    // The comparison-form contract: -0.0 vs +0.0 pinned by bits.
    assert_eq!(bits(&got), bits(&want));
}

#[test]
#[serial_test::serial]
fn typed_add_and_mul_match_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let lhs: Vec<f32> = (0..6).map(|i| i as f32 * 0.5 - 1.0).collect();
    let rhs: Vec<f32> = (0..6).map(|i| -(i as f32) * 0.25 + 0.5).collect();
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[2, 3]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &rhs, &Shape::new(&[2, 3]).expect("fixture")).expect("upload");

    let got = l.add(&r.as_ref()).expect("add").to_host().expect("rb");
    let want: Vec<f32> = lhs.iter().zip(&rhs).map(|(a, b)| a + b).collect();
    assert_eq!(bits(&got), bits(&want));

    let got = l.mul(&r.as_ref()).expect("mul").to_host().expect("rb");
    let want: Vec<f32> = lhs.iter().zip(&rhs).map(|(a, b)| a * b).collect();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
#[serial_test::serial]
fn typed_broadcast_add_matches_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // [2,3] + [1,3]: the row broadcasts, stride-mapped.
    let lhs: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let row: Vec<f32> = vec![10.0, 20.0, 30.0];
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[2, 3]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &row, &Shape::new(&[1, 3]).expect("fixture")).expect("upload");
    let got = l.add(&r.as_ref()).expect("broadcast add");
    let got = got.to_host().expect("rb");
    let want: Vec<f32> = lhs
        .chunks(3)
        .flat_map(|c| c.iter().zip(&row).map(|(a, b)| a + b))
        .collect();
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(got.len(), 6);
}

#[test]
#[serial_test::serial]
fn typed_gather_matches_reference_and_rejects_oob() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // A 5-row vocab table, 2 columns.
    let table: Vec<f32> = (0..10).map(|i| i as f32 * 0.5).collect();
    let t =
        GpuTensor::from_host(&ctx, &table, &Shape::new(&[5, 2]).expect("fixture")).expect("upload");
    let indices = vec![0u32, 4, 2, 4, 1, 3];
    let got = t.gather(&indices).expect("gather").to_host().expect("rb");
    let want: Vec<f32> = indices
        .iter()
        .flat_map(|&row| table[(row * 2) as usize..(row * 2 + 2) as usize].iter())
        .copied()
        .collect();
    assert_eq!(bits(&got), bits(&want));

    // Index validation BEFORE dispatch (the CPU gate, host-side).
    let bad = [0u32, 5];
    let err = t.gather(&bad).expect_err("row 5 of 5");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::IndexOutOfRange {
                index: 5,
                rows: 5,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
#[serial_test::serial]
fn typed_sum_and_max_match_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = vec![1.5, -2.5, 3.0, -0.5, 0.0];
    let t = GpuTensor::from_host(&ctx, &data, &Shape::new(&[5]).expect("fixture")).expect("upload");

    let got = t.sum().expect("sum").to_host().expect("rb");
    // Independent reference: strict left-to-right with mul_add terms —
    // same order the kernel accumulates.
    let mut acc = 0.0f32;
    for x in data.iter().copied() {
        acc = acc.mul_add(1.0, x);
    }
    assert_eq!(got.len(), 1);
    assert_eq!(bits(&got), bits(&[acc]));

    let got = t.max().expect("max").to_host().expect("rb");
    let want = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert_eq!(got.len(), 1);
    assert_eq!(bits(&got), bits(&[want]));
}

#[test]
#[serial_test::serial]
fn typed_rowwise_l2_norm_matches_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = vec![3.0, 4.0, 5.0, 12.0, 0.0, 0.0];
    let t =
        GpuTensor::from_host(&ctx, &data, &Shape::new(&[3, 2]).expect("fixture")).expect("upload");
    let got = t.rowwise_l2_norm().expect("norm").to_host().expect("rb");
    // sqrt is architecture-precision (≤2 ulp) — compare by class and
    // closeness, not bits (the T2b seam, unchanged by the door).
    assert_eq!(got.len(), 3);
    assert!((got[0] - 5.0).abs() <= 2.0 * f32::EPSILON * 5.0);
    assert!((got[1] - 13.0).abs() <= 2.0 * f32::EPSILON * 13.0);
    assert_eq!(got[2], 0.0);
}

#[test]
#[serial_test::serial]
fn typed_masked_mean_matches_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // [1,3,2] values, [1,3] mask with the middle token masked out.
    let values: Vec<f32> = vec![1.0, 2.0, 10.0, 20.0, 3.0, 6.0];
    let mask: Vec<f32> = vec![1.0, 0.0, 1.0];
    let v = GpuTensor::from_host(&ctx, &values, &Shape::new(&[1, 3, 2]).expect("fixture"))
        .expect("upload");
    let m =
        GpuTensor::from_host(&ctx, &mask, &Shape::new(&[1, 3]).expect("fixture")).expect("upload");
    let got = v
        .masked_mean(&m.as_ref())
        .expect("mean")
        .to_host()
        .expect("rb");
    // Columns: (1+3)/2 = 2.0, (2+6)/2 = 4.0 — division is
    // architecture-precision (1 ulp), compare with tolerance.
    assert_eq!(got.len(), 2);
    assert!((got[0] - 2.0).abs() <= 2.0 * f32::EPSILON * 2.0);
    assert!((got[1] - 4.0).abs() <= 2.0 * f32::EPSILON * 4.0);
}

#[test]
#[serial_test::serial]
fn typed_matmul_and_batched_match_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // 3x2 x 2x4 with small exact products.
    let lhs: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs: Vec<f32> = vec![1.0, 0.0, 0.5, 2.0, 0.0, 1.0, 3.0, 0.0];
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[3, 2]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &rhs, &Shape::new(&[2, 4]).expect("fixture")).expect("upload");
    let got = l
        .matmul(&r.as_ref())
        .expect("matmul")
        .to_host()
        .expect("rb");
    let mut want = vec![0.0f32; 12];
    for (i, w) in want.iter_mut().enumerate() {
        let row = i / 4;
        let col = i % 4;
        let mut acc = 0.0f32;
        for k in 0..2 {
            // mul_add(a, b, c) = a*b + c: the term is lhs*rhs, acc is c.
            acc = lhs[row * 2 + k].mul_add(rhs[k * 4 + col], acc);
        }
        *w = acc;
    }
    assert_eq!(bits(&got), bits(&want));

    // Batched: [1,1,2,2] x [1,1,2,2] — same numbers per slice.
    let bl: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let br: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
    let l = GpuTensor::from_host(&ctx, &bl, &Shape::new(&[1, 1, 2, 2]).expect("fixture"))
        .expect("upload");
    let r = GpuTensor::from_host(&ctx, &br, &Shape::new(&[1, 1, 2, 2]).expect("fixture"))
        .expect("upload");
    let got = l
        .batched_matmul(&r.as_ref())
        .expect("batched")
        .to_host()
        .expect("rb");
    let want: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    assert_eq!(bits(&got), bits(&want));
}

// ── The flagship: chained no-round-trip equivalence ────────────────────

#[test]
#[serial_test::serial]
fn typed_chain_equals_harness_chain_bit_for_bit() {
    let Some(backend) = gpu() else { return };
    // SAME backend instance drives both doors — the harness door and
    // the typed door share the executor.
    let ctx = TensorGpu::new(backend).into_shared();

    let lhs: Vec<f32> = (0..12).map(|i| (i % 5) as f32 * 0.5).collect();
    let rhs: Vec<f32> = (0..8).map(|i| (i % 3) as f32 * 0.25).collect();

    // Typed door: upload once, chain device-side, read back once.
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[3, 4]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &rhs, &Shape::new(&[4, 2]).expect("fixture")).expect("upload");
    let prod = l.matmul(&r.as_ref()).expect("matmul");
    let activated = prod.relu().expect("relu");
    let summed = activated.sum().expect("sum");
    let typed_out = summed.to_host().expect("readback");

    // Harness door: the same chain with host slices per step.
    let ls = Shape::new(&[3, 4]).expect("fixture");
    let rs = Shape::new(&[4, 2]).expect("fixture");
    let prod = ctx.execute_matmul(&lhs, &rhs, &[&ls, &rs]).expect("matmul");
    let prod_shape = Shape::new(&[3, 2]).expect("fixture");
    let activated = ctx
        .execute_unary::<borsalino_tensor::ops::l3::Relu>(&prod, prod.len(), &[&prod_shape])
        .expect("relu");
    let summed = ctx.execute_sum(&activated, &prod_shape).expect("sum");

    assert_eq!(
        bits(&typed_out),
        bits(&summed),
        "the typed chain must equal the harness chain bit-for-bit"
    );
}

// ── Empty-operand contracts, pinned against the harness door ──────────

#[test]
#[serial_test::serial]
fn typed_empty_contracts_match_harness_dispatched_results() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();

    // sum of empty == harness's dispatched scalar (the kernel computes
    // 0.0 for zero terms).
    let empty =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[0]).expect("fixture")).expect("upload");
    let got_t = empty.sum().expect("empty sum");
    assert_eq!(got_t.shape().dims(), &[] as &[u32]); // rank-0 scalar
    let got = got_t.to_host().expect("rb");
    let shape = Shape::new(&[0]).expect("fixture");
    let want = ctx.execute_sum(&[], &shape).expect("harness empty sum");
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(want, vec![0.0]);

    // max of empty rejects on both doors.
    let err = empty.max().expect_err("empty max rejects");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::EmptyReduction { .. }
        ),
        "{err:?}"
    );

    // matmul with K=0: all-zero output == harness's dispatched result
    // (the empty contraction accumulates to 0.0 per output element).
    let l =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[3, 0]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[0, 2]).expect("fixture")).expect("upload");
    let got_t = l.matmul(&r.as_ref()).expect("K=0 matmul");
    assert_eq!(got_t.shape().dims(), &[3, 2]);
    let got = got_t.to_host().expect("rb");
    let ls = Shape::new(&[3, 0]).expect("fixture");
    let rs = Shape::new(&[0, 2]).expect("fixture");
    let want = ctx
        .execute_matmul(&[], &[], &[&ls, &rs])
        .expect("harness K=0");
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(want, vec![0.0; 6]);

    // rowwise_l2_norm on [2, 0]: two zero rows == harness result.
    let t =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[2, 0]).expect("fixture")).expect("upload");
    let got_t = t.rowwise_l2_norm().expect("[2,0] norm");
    assert_eq!(got_t.shape().dims(), &[2]);
    let got = got_t.to_host().expect("rb");
    let s = Shape::new(&[2, 0]).expect("fixture");
    let want = ctx.execute_rowwise_l2_norm(&[], &s).expect("harness [2,0]");
    assert_eq!(bits(&got), bits(&want));

    // masked_mean with zero tokens: [1,0,3] + [1,0] -> [1,3] zeros ==
    // harness's dispatched result (every row is all-masked: 0.0).
    let v =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[1, 0, 3]).expect("fixture")).expect("upload");
    let m =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[1, 0]).expect("fixture")).expect("upload");
    let got_t = v.masked_mean(&m.as_ref()).expect("zero-S mean");
    // Shape too, not just values: [1,3] zeros and [3] zeros compare
    // equal by value (r2 P3).
    assert_eq!(got_t.shape().dims(), &[1, 3]);
    let got = got_t.to_host().expect("rb");
    let vs = Shape::new(&[1, 0, 3]).expect("fixture");
    let ms = Shape::new(&[1, 0]).expect("fixture");
    let want = ctx
        .execute_masked_mean(&[], &[], &[&vs, &ms])
        .expect("harness zero-S");
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(want, vec![0.0; 3]);

    // batched_matmul with D=0: [1,1,2,0] x [1,1,0,2] -> [1,1,2,2]
    // zeros == harness's dispatched result.
    let l = GpuTensor::from_host(&ctx, &[], &Shape::new(&[1, 1, 2, 0]).expect("fixture"))
        .expect("upload");
    let r = GpuTensor::from_host(&ctx, &[], &Shape::new(&[1, 1, 0, 2]).expect("fixture"))
        .expect("upload");
    let got_t = l.batched_matmul(&r.as_ref()).expect("D=0 batched");
    assert_eq!(got_t.shape().dims(), &[1, 1, 2, 2]);
    let got = got_t.to_host().expect("rb");
    let ls = Shape::new(&[1, 1, 2, 0]).expect("fixture");
    let rs = Shape::new(&[1, 1, 0, 2]).expect("fixture");
    let want = ctx
        .execute_batched_matmul(&[], &[], &[&ls, &rs])
        .expect("harness D=0");
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(want, vec![0.0; 4]);
}

// ── WeightStore ───────────────────────────────────────────────────────

fn manifest_fixture(alignment: u64) -> (borsalino_tensor::manifest::TensorManifest, Vec<u8>, u64) {
    use borsalino_tensor::manifest::{
        DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
    };
    // Two f32 weights. The second entry's offset is padded UP to the
    // backend's storage-offset alignment (r1 P2: hardcoded 32 would
    // ERROR on a device whose limit is, e.g., 256 — the store's
    // pre-check would reject the fixture, not the code under test).
    // On the 5080 (limit 16) the offset stays 32.
    let a: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect(); // [2,4], 32 bytes
    let b: Vec<f32> = (0..6).map(|i| -(i as f32) * 0.25).collect(); // [6], 24 bytes
    let offset_b = 32u64.div_ceil(alignment) * alignment;
    let total = offset_b + 24;
    let mut data = vec![0u8; total as usize];
    data[0..32].copy_from_slice(borsalino::bytemuck::cast_slice(&a));
    data[offset_b as usize..total as usize].copy_from_slice(borsalino::bytemuck::cast_slice(&b));
    let manifest = TensorManifest {
        entries: vec![
            ManifestEntry {
                name: "l0.weight".to_string(),
                shape: vec![2, 4],
                byte_offset: 0,
                byte_len: 32,
            },
            ManifestEntry {
                name: "l1.bias".to_string(),
                shape: vec![6],
                byte_offset: offset_b,
                byte_len: 24,
            },
        ],
        dtype: ManifestDtype::F32,
        layout: ManifestLayout::RowMajorContiguous,
        determinism: DeterminismPolicy::pinned(),
    };
    (manifest, data, offset_b)
}

#[test]
#[serial_test::serial]
fn weight_store_device_binds_and_executes() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let (manifest, data, _) = manifest_fixture(ctx.backend().storage_offset_alignment());
    let store = WeightStore::device(&ctx, &manifest, &data).expect("store");

    // The weight views execute against a host-built operand and match
    // the CPU reference fed the same span.
    // [3,2] x [2,4] -> [3,4]: the weight entry binds as the RHS.
    let lhs: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[3, 2]).expect("fixture")).expect("upload");
    let w = store.get("l0.weight").expect("entry");
    let got = l.matmul(&w).expect("weight matmul").to_host().expect("rb");

    let w_host: Vec<f32> = borsalino::bytemuck::cast_slice(&data[0..32]).to_vec();
    let mut want = vec![0.0f32; 12];
    for (i, out) in want.iter_mut().enumerate() {
        let row = i / 4;
        let col = i % 4;
        let mut acc = 0.0f32;
        for k in 0..2 {
            // mul_add(a, b, c) = a*b + c: the term is lhs*w, acc is c.
            acc = lhs[row * 2 + k].mul_add(w_host[k * 4 + col], acc);
        }
        *out = acc;
    }
    assert_eq!(bits(&got), bits(&want));
}

#[test]
#[serial_test::serial]
fn weight_store_device_and_pinned_agree_bit_for_bit() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let (manifest, data, offset_b) = manifest_fixture(ctx.backend().storage_offset_alignment());
    let device = WeightStore::device(&ctx, &manifest, &data).expect("device store");
    // `pinned` borrows the host bytes — the store ties their lifetime.
    let pinned = WeightStore::pinned(&ctx, &manifest, &data).expect("pinned store");

    // Elementwise add against a [6] ones tensor through both stores —
    // the same op, the same operands, bit-for-bit comparison.
    let w_host: Vec<f32> =
        borsalino::bytemuck::cast_slice(&data[offset_b as usize..(offset_b + 24) as usize])
            .to_vec();
    let ones: Vec<f32> = vec![1.0; 6];
    let o = GpuTensor::from_host(&ctx, &ones, &Shape::new(&[6]).expect("fixture")).expect("upload");
    let via_device = o
        .add(&device.get("l1.bias").expect("entry"))
        .expect("device add")
        .to_host()
        .expect("rb");
    let via_pinned = o
        .add(&pinned.get("l1.bias").expect("entry"))
        .expect("pinned add")
        .to_host()
        .expect("rb");
    assert_eq!(
        bits(&via_device),
        bits(&via_pinned),
        "device and pinned stores must agree bit-for-bit"
    );
    let want: Vec<f32> = w_host.iter().map(|x| x + 1.0).collect();
    assert_eq!(bits(&via_device), bits(&want));
}

#[test]
#[serial_test::serial]
fn weight_store_rejects_device_misaligned_entries() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let alignment = ctx.backend().storage_offset_alignment();
    if alignment <= 4 {
        eprintln!("device alignment is {alignment}: nothing to reject");
        return;
    }
    use borsalino_tensor::manifest::{
        DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
    };
    // Second entry at byte 36: 4-aligned (the f32 contract) but NOT
    // 16-aligned — the manifest is valid per T0, the STORE rejects.
    let manifest = TensorManifest {
        entries: vec![
            ManifestEntry {
                name: "a".to_string(),
                shape: vec![2],
                byte_offset: 0,
                byte_len: 8,
            },
            ManifestEntry {
                name: "misaligned".to_string(),
                shape: vec![1],
                byte_offset: 36,
                byte_len: 4,
            },
        ],
        dtype: ManifestDtype::F32,
        layout: ManifestLayout::RowMajorContiguous,
        determinism: DeterminismPolicy::pinned(),
    };
    let data = vec![0u8; 40];
    let err = WeightStore::device(&ctx, &manifest, &data).expect_err("misaligned entry");
    match &err {
        borsalino_tensor::error::TensorError::UnalignedOffset {
            name,
            offset,
            alignment: a,
        } => {
            assert_eq!(name, "misaligned");
            assert_eq!(*offset, 36);
            assert_eq!(*a, alignment);
        }
        _ => panic!("expected UnalignedOffset, got {err:?}"),
    }
}

#[test]
#[serial_test::serial]
fn weight_store_rejects_invalid_manifests() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    use borsalino_tensor::manifest::{
        DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
    };
    // Overlapping spans: two entries cover 0..8.
    let manifest = TensorManifest {
        entries: vec![
            ManifestEntry {
                name: "a".to_string(),
                shape: vec![2],
                byte_offset: 0,
                byte_len: 8,
            },
            ManifestEntry {
                name: "b".to_string(),
                shape: vec![2],
                byte_offset: 4,
                byte_len: 8,
            },
        ],
        dtype: ManifestDtype::F32,
        layout: ManifestLayout::RowMajorContiguous,
        determinism: DeterminismPolicy::pinned(),
    };
    let data = vec![0u8; 16];
    let err = WeightStore::device(&ctx, &manifest, &data).expect_err("overlap");
    assert!(
        matches!(
            err,
            borsalino_tensor::error::TensorError::OverlappingEntries { .. }
        ),
        "{err:?}"
    );
}

// ── Determinism ───────────────────────────────────────────────────────

#[test]
#[serial_test::serial]
fn typed_chain_is_deterministic() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let lhs: Vec<f32> = (0..12).map(|i| (i % 5) as f32 * 0.5).collect();
    let rhs: Vec<f32> = (0..8).map(|i| (i % 3) as f32 * 0.25).collect();
    let l =
        GpuTensor::from_host(&ctx, &lhs, &Shape::new(&[3, 4]).expect("fixture")).expect("upload");
    let r =
        GpuTensor::from_host(&ctx, &rhs, &Shape::new(&[4, 2]).expect("fixture")).expect("upload");
    let run = || {
        l.matmul(&r.as_ref())
            .expect("matmul")
            .relu()
            .expect("relu")
            .to_host()
            .expect("rb")
    };
    let first = run();
    let second = run();
    assert_eq!(bits(&first), bits(&second));
}

// ── T3a: the L3 typed-door methods, each == the harness door
// (bit-exact — the SAME kernel runs both ways), with the typed door's
// own error contracts ──────────────────────────────────────────────

#[test]
#[serial_test::serial]
fn typed_tanh_and_gelu_match_harness_bit_exact() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = (0..20).map(|i| i as f32 * 0.9 - 8.5).collect();
    let shape = Shape::new(&[4, 5]).expect("fixture");
    let t = GpuTensor::from_host(&ctx, &data, &shape).expect("upload");

    let tanh_t = t.tanh().expect("tanh").to_host().expect("rb");
    let tanh_h = ctx
        .execute_tanh(&data, data.len(), &[&shape])
        .expect("harness");
    assert_eq!(bits(&tanh_t), bits(&tanh_h));

    let gelu_t = t.gelu_tanh().expect("gelu").to_host().expect("rb");
    let gelu_h = ctx
        .execute_gelu_tanh(&data, data.len(), &[&shape])
        .expect("harness");
    assert_eq!(bits(&gelu_t), bits(&gelu_h));
}

#[test]
#[serial_test::serial]
fn typed_softmax_matches_harness_and_sums_to_one() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = vec![1000.0, 1000.5, 999.5, 0.25, -0.25, 0.5];
    let shape = Shape::new(&[2, 3]).expect("fixture");
    let t = GpuTensor::from_host(&ctx, &data, &shape).expect("upload");

    let got = t.softmax().expect("softmax");
    assert_eq!(got.shape().dims(), &[2, 3]);
    let host = got.to_host().expect("rb");
    let harness = ctx
        .execute_softmax(&data, data.len(), &[&shape])
        .expect("harness");
    assert_eq!(bits(&host), bits(&harness));
    for row in 0..2 {
        let sum: f32 = host[row * 3..row * 3 + 3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}

#[test]
#[serial_test::serial]
fn typed_softmax_error_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // Rank-0 rejects.
    let scalar =
        GpuTensor::from_host(&ctx, &[1.0], &Shape::new(&[]).expect("fixture")).expect("upload");
    match scalar.softmax() {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "softmax"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
    // Zero trailing axis rejects.
    let zero =
        GpuTensor::from_host(&ctx, &[], &Shape::new(&[2, 0]).expect("fixture")).expect("upload");
    match zero.softmax() {
        Err(TensorError::EmptyTrailingAxis { op }) => assert_eq!(op, "softmax"),
        other => panic!("expected EmptyTrailingAxis, got {other:?}"),
    }
}

#[test]
#[serial_test::serial]
fn typed_layer_norm_matches_harness_bit_exact() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = (0..12).map(|i| i as f32 * 1.25 - 7.0).collect();
    let v_shape = Shape::new(&[3, 4]).expect("fixture");
    let w_shape = Shape::new(&[4]).expect("fixture");
    let b_shape = Shape::new(&[4]).expect("fixture");
    let t = GpuTensor::from_host(&ctx, &data, &v_shape).expect("upload");
    let w = GpuTensor::from_host(&ctx, &[0.5, 1.0, 1.5, 2.0], &w_shape).expect("upload");
    let b = GpuTensor::from_host(&ctx, &[-0.1, 0.0, 0.1, 0.2], &b_shape).expect("upload");

    for eps in [1e-5f32, 1e-12] {
        let got = t.layer_norm(&w.as_ref(), &b.as_ref(), eps).expect("ln");
        assert_eq!(got.shape().dims(), &[3, 4]);
        let host = got.to_host().expect("rb");
        let harness = ctx
            .execute_layer_norm(
                &data,
                &[0.5, 1.0, 1.5, 2.0],
                &[-0.1, 0.0, 0.1, 0.2],
                &[&v_shape, &w_shape, &b_shape],
                eps,
            )
            .expect("harness");
        assert_eq!(bits(&host), bits(&harness));
    }

    // The typed gate: weight of the wrong width rejects.
    let w_bad =
        GpuTensor::from_host(&ctx, &[1.0; 3], &Shape::new(&[3]).expect("fixture")).expect("upload");
    match t.layer_norm(&w_bad.as_ref(), &b.as_ref(), 1e-5) {
        Err(TensorError::InnerDimensionMismatch { op, .. }) => assert_eq!(op, "layer_norm"),
        other => panic!("expected InnerDimensionMismatch, got {other:?}"),
    }
}

#[test]
#[serial_test::serial]
fn typed_transpose_last2_matches_harness_and_round_trips() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let data: Vec<f32> = (0..30).map(|i| i as f32 * 0.3 - 4.0).collect();
    let shape = Shape::new(&[2, 3, 5]).expect("fixture");
    let t = GpuTensor::from_host(&ctx, &data, &shape).expect("upload");

    let got = t.transpose_last2().expect("transpose");
    assert_eq!(got.shape().dims(), &[2, 5, 3]);
    let host = got.to_host().expect("rb");
    let harness = ctx
        .execute_transpose_last2(&data, data.len(), &[&shape])
        .expect("harness");
    assert_eq!(bits(&host), bits(&harness));

    // Round trip: transpose twice is the identity, bit-exact.
    let back = got.transpose_last2().expect("transpose back");
    assert_eq!(back.shape().dims(), &[2, 3, 5]);
    let host_back = back.to_host().expect("rb");
    assert_eq!(bits(&host_back), bits(&data));

    // Rank < 2 rejects.
    let rank1 =
        GpuTensor::from_host(&ctx, &[1.0; 6], &Shape::new(&[6]).expect("fixture")).expect("upload");
    match rank1.transpose_last2() {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "transpose_last2"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
}

// ── T3b: composed attention on the typed door ────────────────────────

use borsalino_tensor::exec::Executable;
use borsalino_tensor::ops::l3::Attention;

/// The CPU reference, called through the same Executable the cpu_l3
/// suite pins — the cross-door oracle.
fn cpu_attention(q: &[f32], k: &[f32], v: &[f32], mask: &[f32], dims: &[u32]) -> Vec<f32> {
    use common::{f32_layout, view};
    let shapes = [
        f32_layout(&dims[..4]),
        f32_layout(&dims[..4]),
        f32_layout(&dims[..4]),
        f32_layout(&[dims[0], dims[2]]),
    ];
    let mut out = vec![0.0f32; q.len()];
    Attention::execute(
        (
            view(&shapes[0], q),
            view(&shapes[1], k),
            view(&shapes[2], v),
            view(&shapes[3], mask),
        ),
        &mut out,
    )
    .expect("cpu reference");
    out
}

/// Max relative difference with a small-denominator floor.
fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(g, w)| ((g - w) / w.abs().max(1e-3)).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[serial_test::serial]
fn typed_attention_matches_the_cpu_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // Mixed-sign fixed fixtures: B=2 (batch 0 unmasked, batch 1 with
    // two padded keys), H=2, S=5, D=4.
    let dims = [2u32, 2, 5, 4];
    let mut lcg = 0x5DEECE66Du64;
    let mut next = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    let n = (2 * 2 * 5 * 4) as usize;
    let q: Vec<f32> = (0..n).map(|_| next()).collect();
    let k: Vec<f32> = (0..n).map(|_| next()).collect();
    let v: Vec<f32> = (0..n).map(|_| next()).collect();
    let mask: Vec<f32> = (0..10)
        .map(|i| if i < 5 || i < 8 { 1.0 } else { 0.0 })
        .collect();
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    let got = q_t
        .attention(&k_t, &v_t, &mask)
        .expect("attention")
        .to_host()
        .expect("rb");
    assert_eq!(got.len(), n);
    let want = cpu_attention(&q, &k, &v, &mask, &dims);
    let rel = max_rel(&got, &want);
    eprintln!("typed attention vs CPU reference: max relative {rel:.3e}");
    // The softmax seam (48 ulp measured on the probs) flows through
    // the V contraction: measured 7.1e-7 worst on this fixture class
    // (the seam lands on already-small probability tails, which the
    // V contraction averages down). Bound 1e-5 — the measured value
    // with margin for fixture variation.
    assert!(rel < 1e-5, "cross-door relative {rel}");

    // Determinism: a second dispatch is bit-for-bit.
    let again = q_t
        .attention(&k_t, &v_t, &mask)
        .expect("attention 2")
        .to_host()
        .expect("rb");
    assert_eq!(bits(&got), bits(&again));
}

#[test]
#[serial_test::serial]
fn typed_attention_padded_key_column_contributes_exactly_zero() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [1u32, 2, 5, 3];
    let mut lcg = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    let n = (2 * 5 * 3) as usize;
    let q: Vec<f32> = (0..n).map(|_| next()).collect();
    let k: Vec<f32> = (0..n).map(|_| next()).collect();
    let v: Vec<f32> = (0..n).map(|_| next()).collect();
    // Poison the padded key's V row: if its weight is EXACTLY zero the
    // output cannot see it (0.0 * 1e30 = 0.0); an approximate zero
    // would light up at ~1e22.
    let mut poisoned = v.clone();
    let (h, s, d) = (2usize, 5, 3);
    for hh in 0..h {
        for dd in 0..d {
            poisoned[(hh * s + (s - 1)) * d + dd] = 1e30;
        }
    }
    let mask = vec![1.0f32, 1.0, 1.0, 1.0, 0.0];
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let clean_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    let poison_t = GpuTensor::from_host(&ctx, &poisoned, &shape).expect("upload");
    let clean = q_t
        .attention(&k_t, &clean_t, &mask)
        .expect("attention")
        .to_host()
        .expect("rb");
    let poison = q_t
        .attention(&k_t, &poison_t, &mask)
        .expect("attention")
        .to_host()
        .expect("rb");
    assert_eq!(
        bits(&clean),
        bits(&poison),
        "padded weight must be exactly 0"
    );
    assert!(clean.iter().all(|x| x.is_finite()));
}

#[test]
#[serial_test::serial]
fn typed_attention_fully_masked_row_is_uniform() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let (s, d) = (4usize, 3);
    let dims = [1u32, 1, 4, 3];
    // Varied Q/K (r1 #80's lesson: an all-equal fixture makes every
    // row uniform REGARDLESS of the mask, and a mask-inversion
    // mutation survives). With varied keys, an unmasked path would
    // NOT be uniform — the uniform assertion then proves the mask
    // pushed every score to f32::MIN.
    let q: Vec<f32> = (0..s * d).map(|i| (i % 7) as f32 * 0.11 - 0.3).collect();
    let k: Vec<f32> = (0..s * d).map(|i| (i % 5) as f32 * 0.13 - 0.2).collect();
    let v: Vec<f32> = (0..s * d).map(|i| i as f32).collect();
    let mask = vec![0.0f32; s];
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    let got = q_t
        .attention(&k_t, &v_t, &mask)
        .expect("attention")
        .to_host()
        .expect("rb");
    // probs = 1/S exactly (every score is f32::MIN — a small |q·k|
    // addition vanishes below the half-ulp at MIN — so every
    // difference is 0 and every exp is 1); out[i,d] = Σ_j
    // (1/S)·v[j,d] with the same fma chain.
    let inv_s = 1.0f32 / s as f32;
    for i in 0..s {
        for dd in 0..d {
            let mut acc = 0.0f32;
            for j in 0..s {
                acc = inv_s.mul_add(v[j * d + dd], acc);
            }
            assert_eq!(
                got[i * d + dd].to_bits(),
                acc.to_bits(),
                "uniform row, i {i} d {dd}"
            );
        }
    }
}

#[test]
#[serial_test::serial]
fn typed_attention_error_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [2u32, 2, 3, 2];
    let n = (2 * 2 * 3 * 2) as usize;
    let q = vec![0.0f32; n];
    let k = vec![0.0f32; n];
    let v = vec![0.0f32; n];
    let shape = Shape::new(&dims).expect("fixture");
    let rank3 = Shape::new(&[2, 3, 2]).expect("fixture");

    // Q rank 3 (12 elements for the [2,3,2] shape).
    let q3 = GpuTensor::from_host(&ctx, &q[..12], &rank3).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    match q3.attention(&k_t, &v_t, &[1.0; 6]) {
        Err(TensorError::RankMismatch { op, port, .. }) => {
            assert_eq!((op, port), ("attention", 0));
        }
        other => panic!("expected RankMismatch, got {other:?}"),
    }

    // K disagrees with Q (32 elements for the [2,2,4,2] shape).
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_bad = GpuTensor::from_host(&ctx, &[0.0f32; 32], &Shape::new(&[2, 2, 4, 2]).expect("f"))
        .expect("upload");
    match q_t.attention(&k_bad, &v_t, &[1.0; 6]) {
        Err(TensorError::BatchDimensionMismatch { op, .. }) => assert_eq!(op, "attention"),
        other => panic!("expected BatchDimensionMismatch, got {other:?}"),
    }

    // Mask length wrong.
    match q_t.attention(&k_t, &v_t, &[1.0; 5]) {
        Err(TensorError::ByteLenMismatch { name, .. }) => {
            assert!(name.contains("attention"));
        }
        other => panic!("expected ByteLenMismatch, got {other:?}"),
    }

    // Mask value outside {0.0, 1.0}.
    match q_t.attention(&k_t, &v_t, &[1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!(op, "attention");
            assert_eq!(index, 5);
        }
        other => panic!("expected InvalidMask, got {other:?}"),
    }
}

#[test]
#[serial_test::serial]
fn typed_attention_empty_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // S=0: the output is empty BEFORE the softmax could reject a zero
    // trailing axis. D=0 and B=0 likewise.
    for (dims, mask_len) in [
        ([2u32, 1, 0, 3], 0usize), // S=0
        ([2u32, 1, 3, 0], 6),      // D=0
        ([0u32, 2, 3, 2], 0),      // B=0
        ([2u32, 0, 3, 2], 6),      // H=0
    ] {
        let n = dims.iter().map(|&x| x as usize).product::<usize>();
        let shape = Shape::new(&dims).expect("fixture");
        let q = vec![0.0f32; n];
        let k = vec![0.0f32; n];
        let v = vec![0.0f32; n];
        let mask = vec![1.0f32; mask_len];
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        let got = q_t.attention(&k_t, &v_t, &mask).expect("empty attention");
        assert_eq!(got.shape().dims(), &dims, "dims {dims:?}");
        assert_eq!(got.to_host().expect("rb").len(), n);
    }
}

// ── T3b r1: the mask step + the reviewer's P1 cases on the GPU door ──

#[test]
#[serial_test::serial]
fn typed_attention_mask_matches_harness_bit_exact() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // scores [1,2,3,3] against the [B,1,1,S] mask re-view.
    let scores: Vec<f32> = (0..18).map(|i| i as f32 * 0.7 - 6.0).collect();
    let mask = vec![0.0f32, 1.0, 0.0];
    let s_shape = Shape::new(&[1, 2, 3, 3]).expect("fixture");
    let m_shape = Shape::new(&[1, 1, 1, 3]).expect("fixture");
    let s_t = GpuTensor::from_host(&ctx, &scores, &s_shape).expect("upload");
    let m_t = GpuTensor::from_host(&ctx, &mask, &m_shape).expect("upload");
    let got = s_t
        .attention_mask(&m_t.as_ref())
        .expect("mask step")
        .to_host()
        .expect("rb");
    let want = ctx
        .execute_attention_mask(&scores, &mask, scores.len(), &[&s_shape, &m_shape])
        .expect("harness");
    assert_eq!(bits(&got), bits(&want));
    // The masked columns are exactly f32::MIN, unmasked bit-identical.
    for idx in 0..18 {
        let j = idx % 3;
        assert_eq!(
            got[idx].to_bits(),
            if j == 1 {
                scores[idx].to_bits()
            } else {
                f32::MIN.to_bits()
            }
        );
    }
}

#[test]
#[serial_test::serial]
fn typed_attention_extreme_scores_keep_the_mask_guarantees() {
    // r1 #81 P1, the three reviewer cases, through the composed door.
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [1u32, 1, 2, 1];
    let shape = Shape::new(&dims).expect("fixture");
    let q = vec![1.0f32, 1.0];
    let v = vec![2.0f32, 6.0];
    let run = |k: &[f32], mask: &[f32]| -> Vec<f32> {
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        q_t.attention(&k_t, &v_t, mask)
            .expect("attention")
            .to_host()
            .expect("rb")
    };
    // Case A — fully masked with a huge K: uniform (replace, not add).
    let out = run(&[0.0, 1e38], &[0.0, 0.0]);
    assert_eq!(out, vec![4.0, 4.0]);
    // Case C — fully masked with huge negative K: uniform, no NaN.
    let out = run(&[-1e38, -1e38], &[0.0, 0.0]);
    assert!(out.iter().all(|x| x.is_finite()));
    assert_eq!(out, vec![4.0, 4.0]);
    // Case B — the unmasked score IS the floor: the documented corner
    // (softmax([MIN, MIN]) is uniform; no finite floor can close it).
    let out = run(&[f32::MIN, 0.0], &[1.0, 0.0]);
    assert_eq!(out, vec![4.0, 4.0]);
}

#[test]
#[serial_test::serial]
fn typed_attention_validates_the_mask_before_the_empty_return() {
    // r1 #81 P1: D=0 makes the OUTPUT empty — the mask slice is still
    // B*S long and must be validated BEFORE the short-circuit.
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [2u32, 1, 3, 0];
    let shape = Shape::new(&dims).expect("fixture");
    let q = vec![0.0f32; 0];
    let k = vec![0.0f32; 0];
    let v = vec![0.0f32; 0];
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    match q_t.attention(&k_t, &v_t, &[1.0, 1.0, 0.5, 1.0, 1.0, 1.0]) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!((op, index), ("attention", 2));
        }
        other => panic!("expected InvalidMask, got {other:?}"),
    }
}

// ── T3c: the fused kernel vs the composed path ──────────────────────

/// A fixed pseudo-random fixture (the full-domain LCG — top-24-bits
/// normalization, the r1 #80 lesson).
fn t3c_fixture(dims: &[u32], seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut lcg = seed;
    let mut next = move || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    let n = dims.iter().map(|&x| x as usize).product::<usize>();
    let q: Vec<f32> = (0..n).map(|_| next()).collect();
    let k: Vec<f32> = (0..n).map(|_| next()).collect();
    let v: Vec<f32> = (0..n).map(|_| next()).collect();
    let (b, s) = (dims[0] as usize, dims[2] as usize);
    // Batch 0 unmasked; later batches carry padded tails.
    let mask: Vec<f32> = (0..b * s)
        .map(|i| {
            let batch = i / s;
            let col = i % s;
            if batch == 0 || col + 2 < s { 1.0 } else { 0.0 }
        })
        .collect();
    (q, k, v, mask)
}

#[test]
#[serial_test::serial]
fn typed_attention_fused_is_bit_exact_with_composed() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    for (dims, seed) in [
        ([2u32, 2, 5, 4], 0x5DEECE66Du64),
        ([2u32, 3, 16, 8], 0x1234_5678_9ABC_DEF0u64),
        ([1u32, 1, 2, 1], 7u64),
    ] {
        let (q, k, v, mask) = t3c_fixture(&dims, seed);
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        let composed = q_t
            .attention(&k_t, &v_t, &mask)
            .expect("composed")
            .to_host()
            .expect("rb");
        let fused = q_t
            .attention_fused(&k_t, &v_t, &mask)
            .expect("fused")
            .to_host()
            .expect("rb");
        assert_eq!(
            bits(&composed),
            bits(&fused),
            "fused must be bit-exact with composed, dims {dims:?}"
        );
        // Determinism: a second fused dispatch is bit-for-bit.
        let again = q_t
            .attention_fused(&k_t, &v_t, &mask)
            .expect("fused 2")
            .to_host()
            .expect("rb");
        assert_eq!(bits(&fused), bits(&again));
    }

    // r1 #82 P1 — the signed-zero fixture: the first output term is
    // `fma(p0, v, 0.0)`, which rounds the SUM; with p0 = 1.0 and
    // v = -0.0 the sum is +0.0 — a bare `p0 * v` multiply would store
    // -0.0 and break bit-exactness. Q=K=0 makes every score 0, the
    // row max 0, every exp 1, and p0 = 1/1 exactly.
    {
        let dims = [1u32, 1, 1, 1];
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &[0.0], &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &[0.0], &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &[-0.0], &shape).expect("upload");
        let composed = q_t
            .attention(&k_t, &v_t, &[1.0])
            .expect("composed")
            .to_host()
            .expect("rb");
        let fused = q_t
            .attention_fused(&k_t, &v_t, &[1.0])
            .expect("fused")
            .to_host()
            .expect("rb");
        assert_eq!(bits(&composed), bits(&fused));
        // The composed path's answer is +0.0 (bit pattern 0) — the
        // first fma rounds -0.0 + 0.0 up to +0.0.
        assert_eq!(composed[0].to_bits(), 0, "first term must be +0.0");
        // And a mixed ±0 / nonzero V row through both doors.
        let dims = [1u32, 1, 3, 1];
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &[0.0; 3], &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &[0.0; 3], &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &[-0.0, 3.0, -5.0], &shape).expect("upload");
        let composed = q_t
            .attention(&k_t, &v_t, &[1.0, 1.0, 1.0])
            .expect("composed")
            .to_host()
            .expect("rb");
        let fused = q_t
            .attention_fused(&k_t, &v_t, &[1.0, 1.0, 1.0])
            .expect("fused")
            .to_host()
            .expect("rb");
        assert_eq!(bits(&composed), bits(&fused));
        // Uniform probs (all scores 0): out = (v0+v1+v2)/3 — the
        // -0.0 + 3.0 chain must match door-for-door.
    }
}

#[test]
#[serial_test::serial]
fn typed_attention_fused_matches_the_cpu_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [2u32, 2, 5, 4];
    let (q, k, v, mask) = t3c_fixture(&dims, 0x5DEECE66Du64);
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
    let got = q_t
        .attention_fused(&k_t, &v_t, &mask)
        .expect("fused")
        .to_host()
        .expect("rb");
    let want = cpu_attention(&q, &k, &v, &mask, &dims);
    let rel = max_rel(&got, &want);
    eprintln!("fused attention vs CPU reference: max relative {rel:.3e}");
    // The same seam set as the composed path (the softmax exp only),
    // the same bound.
    assert!(rel < 1e-5, "cross-door relative {rel}");
}

#[test]
#[serial_test::serial]
fn typed_attention_fused_mask_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [1u32, 1, 2, 1];
    let shape = Shape::new(&dims).expect("fixture");
    let q = vec![1.0f32, 1.0];
    let v = vec![2.0f32, 6.0];
    let run = |k: &[f32], mask: &[f32]| -> Vec<f32> {
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        q_t.attention_fused(&k_t, &v_t, mask)
            .expect("fused")
            .to_host()
            .expect("rb")
    };
    // Reviewer case A — fully masked, huge K: uniform.
    assert_eq!(run(&[0.0, 1e38], &[0.0, 0.0]), vec![4.0, 4.0]);
    // Reviewer case C — fully masked, huge negative K: uniform, no NaN.
    let out = run(&[-1e38, -1e38], &[0.0, 0.0]);
    assert!(out.iter().all(|x| x.is_finite()));
    assert_eq!(out, vec![4.0, 4.0]);
    // Reviewer case B — the documented corner: uniform.
    assert_eq!(run(&[f32::MIN, 0.0], &[1.0, 0.0]), vec![4.0, 4.0]);
    // Poison-the-V: the padded key's weight is exactly zero through
    // the fused kernel too.
    let dims_p = [1u32, 2, 5, 3];
    let (q, k, v, _m) = t3c_fixture(&dims_p, 99u64);
    let mut poisoned = v.clone();
    let (h, s, d) = (2usize, 5, 3);
    for hh in 0..h {
        for dd in 0..d {
            poisoned[(hh * s + (s - 1)) * d + dd] = 1e30;
        }
    }
    let mask = vec![1.0f32, 1.0, 1.0, 1.0, 0.0];
    let shape_p = Shape::new(&dims_p).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape_p).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape_p).expect("upload");
    let clean_t = GpuTensor::from_host(&ctx, &v, &shape_p).expect("upload");
    let poison_t = GpuTensor::from_host(&ctx, &poisoned, &shape_p).expect("upload");
    let clean = q_t
        .attention_fused(&k_t, &clean_t, &mask)
        .expect("fused")
        .to_host()
        .expect("rb");
    let poison = q_t
        .attention_fused(&k_t, &poison_t, &mask)
        .expect("fused")
        .to_host()
        .expect("rb");
    assert_eq!(
        bits(&clean),
        bits(&poison),
        "padded weight must be exactly 0"
    );
    assert!(clean.iter().all(|x| x.is_finite()));
}

#[test]
#[serial_test::serial]
fn typed_attention_fused_error_and_empty_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [2u32, 2, 3, 2];
    let n = (2 * 2 * 3 * 2) as usize;
    let q = vec![0.0f32; n];
    let k = vec![0.0f32; n];
    let v = vec![0.0f32; n];
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");

    // Shared validation: rank, K mismatch, mask length, mask values —
    // the same errors as the composed door (one prologue).
    let rank3 = Shape::new(&[2, 3, 2]).expect("fixture");
    let q3 = GpuTensor::from_host(&ctx, &q[..12], &rank3).expect("upload");
    match q3.attention_fused(&k_t, &v_t, &[1.0; 6]) {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "attention"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
    let k_bad = GpuTensor::from_host(&ctx, &[0.0f32; 32], &Shape::new(&[2, 2, 4, 2]).expect("f"))
        .expect("upload");
    match q_t.attention_fused(&k_bad, &v_t, &[1.0; 6]) {
        Err(TensorError::BatchDimensionMismatch { op, .. }) => assert_eq!(op, "attention"),
        other => panic!("expected BatchDimensionMismatch, got {other:?}"),
    }
    match q_t.attention_fused(&k_t, &v_t, &[1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!((op, index), ("attention", 5));
        }
        other => panic!("expected InvalidMask, got {other:?}"),
    }

    // Empties — same shapes as the composed door.
    for (dims, mask_len) in [
        ([2u32, 1, 0, 3], 0usize),
        ([2u32, 1, 3, 0], 6),
        ([0u32, 2, 3, 2], 0),
        ([2u32, 0, 3, 2], 6),
    ] {
        let n = dims.iter().map(|&x| x as usize).product::<usize>();
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &vec![0.0f32; n], &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &vec![0.0f32; n], &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &vec![0.0f32; n], &shape).expect("upload");
        let got = q_t
            .attention_fused(&k_t, &v_t, &vec![1.0f32; mask_len])
            .expect("empty fused attention");
        assert_eq!(got.shape().dims(), &dims, "dims {dims:?}");
        assert_eq!(got.to_host().expect("rb").len(), n);
    }

    // Validate-before-empty: D=0 (empty output) with a 0.5 mask.
    let shape_d0 = Shape::new(&[2u32, 1, 3, 0]).expect("fixture");
    let q0 = GpuTensor::from_host(&ctx, &[], &shape_d0).expect("upload");
    let k0 = GpuTensor::from_host(&ctx, &[], &shape_d0).expect("upload");
    let v0 = GpuTensor::from_host(&ctx, &[], &shape_d0).expect("upload");
    match q0.attention_fused(&k0, &v0, &[1.0, 1.0, 0.5, 1.0, 1.0, 1.0]) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!((op, index), ("attention", 2));
        }
        other => panic!("expected InvalidMask, got {other:?}"),
    }
}

#[test]
#[serial_test::serial]
fn typed_reshape_is_a_zero_dispatch_view() {
    // T4a: the metadata-only view. Bits survive verbatim, the shape
    // changes, and [S, H] <-> [B, heads, S, D] round-trips — the
    // embedding path's GEMM-to-attention transitions. Move semantics:
    // a fresh upload per case (the reshape consumes its source).
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();

    let shape = Shape::new(&[2u32, 3]).expect("fixture");
    let values = [1.0, -0.0, f32::MIN, 3.5, -7.25, 0.0];
    let t = GpuTensor::from_host(&ctx, &values, &shape).expect("upload");
    let r = t.reshape(&[3, 2]).expect("reshape");
    assert_eq!(r.shape().dims(), &[3, 2]);
    assert_eq!(bits(&r.to_host().expect("rb")), bits(&values));

    // Round-trip back to [2,3] through the reshaped tensor.
    let back = r.reshape(&[2, 3]).expect("back");
    assert_eq!(back.shape().dims(), &[2, 3]);
    assert_eq!(bits(&back.to_host().expect("rb")), bits(&values));

    // The scalar target (rank 0) from [1,1].
    let scalar_src = Shape::new(&[1u32, 1]).expect("fixture");
    let s = GpuTensor::from_host(&ctx, &[f32::MIN], &scalar_src).expect("upload");
    let scalar = s.reshape(&[]).expect("scalar target");
    assert_eq!(scalar.shape().dims(), &[] as &[u32]);
    assert_eq!(bits(&scalar.to_host().expect("rb")), bits(&[f32::MIN]));

    // The count gate: 6 elements cannot become [4] (the source is
    // consumed and dropped — the mismatch is a caller bug).
    let t = GpuTensor::from_host(&ctx, &values, &shape).expect("upload");
    match t.reshape(&[4]) {
        Err(TensorError::ReshapeCountMismatch { op, expected, got }) => {
            assert_eq!((op, expected, got.as_slice()), ("reshape", 6, &[4][..]));
        }
        other => panic!("expected ReshapeCountMismatch, got {other:?}"),
    }

    // Empty -> empty.
    let empty_shape = Shape::new(&[0u32, 4]).expect("fixture");
    let e = GpuTensor::from_host(&ctx, &[], &empty_shape).expect("upload");
    let e2 = e.reshape(&[0]).expect("empty view");
    assert_eq!(e2.shape().dims(), &[0]);
    assert!(e2.to_host().expect("rb").is_empty());
}
