// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! T3a GPU contract tests: the transcendental equivalence class.
//!
//! The design (operator decision 2026-12-04, plan §2): WGSL intrinsics
//! vs CPU libm, equivalence = the measured ulp distance per seam. This
//! file's FIRST test is the probe that measures those distances on the
//! hardware it runs on (the T2b `div`/`sqrt` discipline); the bounds
//! it asserts are the contract the per-op equivalence tests rely on.
//!
//! Skip discipline matches `gpu_l0.rs`: runs only where a GPU exists,
//! `BORSALINO_TENSOR_REQUIRE_GPU=1` turns the skip into a failure.

#![cfg(feature = "gpu")]

use borsalino::GpuBackend as _;
use borsalino_tensor::error::TensorError;
use borsalino_tensor::exec::Executable;
use borsalino_tensor::gpu::TensorGpu;
use borsalino_tensor::layout::Shape;
use borsalino_tensor::ops::l3::{Attention, GeluTanh, LayerNorm, Softmax, Tanh, TransposeLast2};

mod common;
use borsalino_tensor::gpu::typed::GpuTensor;
use common::{f32_layout, view};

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

/// Ulp distance between two same-sign finite f32s (bit distance).
fn ulps(gpu: f32, cpu: f32) -> u32 {
    gpu.to_bits().abs_diff(cpu.to_bits())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The transcendental-seam comparison: exact, within the measured
/// bound, or the pinned FTZ/DAZ subnormal seam (a flushed subnormal on
/// one side against a subnormal or zero on the other is the documented
/// GPU behavior — the T2a contract, not a defect). NaN compares by
/// class (the fixtures are finite by the gate, so this is defensive).
fn within_seam(gpu: f32, cpu: f32, bound: u32) -> bool {
    if gpu == cpu {
        return true;
    }
    if gpu.is_nan() || cpu.is_nan() {
        return gpu.is_nan() && cpu.is_nan();
    }
    if gpu.is_subnormal() || cpu.is_subnormal() {
        // The seam: one side flushed, the other subnormal/zero.
        return gpu == 0.0 || cpu == 0.0 || ulps(gpu, cpu) <= bound;
    }
    ulps(gpu, cpu) <= bound
}

/// **The probe** (the T2b discipline, extended to the transcendental
/// seams): measures this device's `exp`, `tanh`, and `1/sqrt` against
/// CPU libm over adversarial sweeps and asserts the bounds the per-op
/// equivalence tests are then allowed to rely on. Normal inputs only —
/// subnormal inputs are the separately pinned FTZ/DAZ seam (and
/// `layer_norm`'s `var + eps` is normal by construction: `eps >= 1e-12`
/// in practice, and the probe documents the class).
///
/// Bounds asserted: `exp` <= 32 ulp (worst measured 30 at the top of
/// the finite range), `tanh` <= 2 ulp (measured 1), `1/sqrt` <= 2 ulp
/// (measured 2, including the epsilon-scale domain probed below) — on
/// this hardware class; the observed maxima print for the record
/// (r2 #80 P3: an earlier revision of this header stated 4/4/3, the
/// pre-measurement guesses; the assertions are what carry the
/// contract).
#[test]
#[serial_test::serial]
fn gpu_transcendental_seam_distances() {
    let Some(backend) = gpu() else { return };
    const PROBE: &str = r#"
@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&xs)) { return; }
    let n = arrayLength(&xs);
    out[i] = exp(xs[i]);
    out[n + i] = tanh(xs[i]);
    // 1/sqrt on a guaranteed-normal positive argument (the seam the
    // layer_norm tail exercises: var + eps > 0, normal in practice).
    out[2u * n + i] = 1.0 / sqrt(xs[i] * xs[i] + 0.5);
}
"#;
    // Adversarial but NORMAL magnitudes: tiny, unit, large (exp kept
    // finite: |x| <= 88), boundary-ish powers of two.
    let mut xs: Vec<f32> = vec![
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-30,
        -1e-30,
        1e-7,
        -1e-7,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.5,
        -2.5,
        10.0,
        -10.0,
        88.0,
        -88.0,
        0.797_884_6,
        3.0,
        -3.0,
    ];
    // Deterministic pseudo-random spread (LCG — no test-dependency on
    // rand, and the sweep is reproducible). The normalization takes
    // the top 24 bits over 2^24 (exact in f32); an earlier form
    // divided a 31-bit extract by u32::MAX, which never exceeded 0.5
    // and made every random element negative (r1 #80 P3).
    let mut state = 0x1234_5678_u64;
    for _ in 0..200 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (state >> 40) as f32 / 16_777_216.0;
        let x = r * 20.0 - 10.0; // in [-10, 10]
        xs.push(x);
    }

    let pipeline = backend.compile("probe", PROBE).expect("compile");
    let input = backend.create_buffer(&xs).expect("buffer");
    let output = backend
        .create_buffer_uninit::<f32>(xs.len() * 3)
        .expect("buffer");
    let groups = xs.len().div_ceil(256);
    backend
        .dispatch(&pipeline, &[&input, &output], (groups as u32, 1, 1))
        .expect("dispatch");
    let got: Vec<f32> = backend.read_buffer(&output).expect("read");

    let (mut max_exp, mut max_tanh, mut max_rsqrt) = (0u32, 0u32, 0u32);
    for (i, &x) in xs.iter().enumerate() {
        // exp: |x| <= 88 keeps it finite. Results that land in the
        // SUBNORMAL range follow the FTZ/DAZ seam (the GPU may flush
        // them; the T2a contract) — excluded from the ulp measurement
        // and asserted separately below.
        if x.is_normal() && x.exp().is_normal() {
            let d = ulps(got[i], x.exp());
            max_exp = max_exp.max(d);
        }
        if x.is_normal() && x.exp().is_subnormal() {
            assert!(
                got[i] == 0.0 || got[i].is_subnormal(),
                "exp({x}) subnormal result neither flushed nor subnormal: {}",
                got[i]
            );
        }
        // tanh: any finite normal.
        if x.is_normal() {
            let d = ulps(got[xs.len() + i], x.tanh());
            max_tanh = max_tanh.max(d);
        }
        // 1/sqrt: the probe's argument form (x*x + 0.5) is always
        // normal-positive.
        {
            let d = ulps(got[xs.len() * 2 + i], 1.0 / (x * x + 0.5).sqrt());
            max_rsqrt = max_rsqrt.max(d);
        }
    }
    eprintln!(
        "probe: exp max {max_exp} ulp, tanh max {max_tanh} ulp, 1/sqrt max {max_rsqrt} ulp over {} samples",
        xs.len()
    );

    // The `x*x + 0.5` argument form only measures [0.5, 7744.5] —
    // layer_norm's ACTUAL tail argument is `var + eps`, and eps is
    // 1e-12..1e-5 with var from 0 upward (r1 #80 P2): probe the
    // epsilon-scale domain directly.
    const RSQRT_PROBE: &str = r#"
@group(0) @binding(0) var<storage, read> args: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn probe_rsqrt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&args)) { return; }
    out[i] = 1.0 / sqrt(args[i]);
}
"#;
    let eps_args: Vec<f32> = {
        let mut v: Vec<f32> = Vec::new();
        for e in [
            1e-12f32, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
        ] {
            // var = 0 (the constant-row corner) and var ~ 1 (typical).
            v.push(e);
            v.push(e + 1.0);
            v.push(e + 47.5);
        }
        v
    };
    let rsqrt_pipeline = backend
        .compile("probe_rsqrt", RSQRT_PROBE)
        .expect("compile");
    let rs_in = backend.create_buffer(&eps_args).expect("buffer");
    let rs_out = backend
        .create_buffer_uninit::<f32>(eps_args.len())
        .expect("buffer");
    let groups = eps_args.len().div_ceil(256);
    backend
        .dispatch(&rsqrt_pipeline, &[&rs_in, &rs_out], (groups as u32, 1, 1))
        .expect("dispatch");
    let rs_got: Vec<f32> = backend.read_buffer(&rs_out).expect("read");
    let mut max_rsqrt_small = 0u32;
    for (i, &a) in eps_args.iter().enumerate() {
        let d = ulps(rs_got[i], 1.0 / a.sqrt());
        max_rsqrt_small = max_rsqrt_small.max(d);
    }
    eprintln!(
        "probe: 1/sqrt epsilon-scale domain ({} args, min 1e-12): max {max_rsqrt_small} ulp",
        eps_args.len()
    );
    assert!(
        max_rsqrt_small <= 2,
        "epsilon-scale 1/sqrt seam: {max_rsqrt_small} ulp"
    );
    // exp: <= 2 ulp through the normal range; the worst is at the top
    // of the finite range (30 ulp observed at x=88 — the exp2
    // composition's rounding at maximum exponent), so the bound is 32.
    assert!(max_exp <= 32, "exp seam: {max_exp} ulp");
    assert!(max_tanh <= 2, "tanh seam: {max_tanh} ulp");
    assert!(max_rsqrt <= 2, "1/sqrt seam: {max_rsqrt} ulp");
}

/// `tanh` (harness door) vs the CPU reference, within the measured
/// seam bound — with the FTZ/DAZ subnormal seam honored.
#[test]
#[serial_test::serial]
fn gpu_tanh_matches_cpu_within_measured_seams() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);
    let mut input: Vec<f32> = vec![
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-30,
        -1e-30,
        0.5,
        -0.5,
        1.0,
        -1.0,
        10.0,
        -10.0,
        88.0,
        -88.0,
    ];
    let mut state = 42u64;
    for _ in 0..500 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (state >> 40) as f32 / 16_777_216.0;
        input.push(r * 40.0 - 20.0);
    }
    let shape = Shape::new(&[input.len() as u32]).unwrap();
    let gpu_out = ctx
        .execute_tanh(&input, input.len(), &[&shape])
        .expect("tanh dispatch");
    let mut cpu_out = vec![0.0f32; input.len()];
    let layout = borsalino_tensor::layout::TensorLayout::row_major(
        borsalino_tensor::dtype::Dtype::F32,
        shape.clone(),
    )
    .unwrap();
    Tanh::execute(
        borsalino_tensor::exec::View {
            layout: &layout,
            data: &input,
        },
        &mut cpu_out,
    )
    .expect("cpu tanh");
    for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
        assert!(
            within_seam(g, c, 4),
            "tanh[{i}]: gpu {g} (0x{:08x}) vs cpu {c} (0x{:08x})",
            g.to_bits(),
            c.to_bits()
        );
    }
}

/// `gelu_tanh` vs the CPU reference on a RELATIVE ruler: the tanh seam
/// (measured <= 1 ulp) amplified by the `1 + tanh(arg)` cancellation
/// on negative inputs — the output is small exactly where the seam
/// amplifies, so ulp overstates it. Measured worst ~3e-6 relative.
#[test]
#[serial_test::serial]
fn gpu_gelu_tanh_matches_cpu_within_measured_seams() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);
    let mut input: Vec<f32> = vec![
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-30,
        -1e-30,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        5.0,
        -5.0,
        10.0,
        -10.0,
    ];
    let mut state = 7u64;
    for _ in 0..500 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (state >> 40) as f32 / 16_777_216.0;
        input.push(r * 16.0 - 8.0);
    }
    let shape = Shape::new(&[input.len() as u32]).unwrap();
    let gpu_out = ctx
        .execute_gelu_tanh(&input, input.len(), &[&shape])
        .expect("gelu dispatch");
    let mut cpu_out = vec![0.0f32; input.len()];
    let layout = borsalino_tensor::layout::TensorLayout::row_major(
        borsalino_tensor::dtype::Dtype::F32,
        shape.clone(),
    )
    .unwrap();
    GeluTanh::execute(
        borsalino_tensor::exec::View {
            layout: &layout,
            data: &input,
        },
        &mut cpu_out,
    )
    .expect("cpu gelu");
    // Relative ruler: `1 + tanh(arg)` cancels for negative inputs
    // (tanh ~ -0.97 there), amplifying the 1-ulp tanh seam to tens of
    // ulp on the small output — measured ~3e-6 RELATIVE worst. The
    // bound carries margin for the chain's fusion freedom.
    let mut max_rel = 0.0f32;
    for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
        if g == c {
            continue;
        }
        let rel = (g - c).abs() / g.abs().max(c.abs()).max(1e-6);
        max_rel = max_rel.max(rel);
        assert!(
            rel <= 1e-4,
            "gelu_tanh[{i}]: input {} gpu {g} vs cpu {c} ({rel:.3e} relative)",
            input[i]
        );
    }
    eprintln!("gelu_tanh: observed max {max_rel:.3e} relative");
}

/// `layer_norm` vs the CPU reference, on a RELATIVE ruler. The
/// add-only mean sum is bit-exact, the fma variance single-rounded on
/// both doors; but the mean's DIVISION (<= 1 ulp seam) is amplified by
/// cancellation on rows whose deviations are small against their
/// magnitude (`x - mean` with `mean ~ 1000` and `dev ~ 0.15` loses
/// ~13 bits, so a 1-ulp mean difference lands ~3e-3 RELATIVE on the
/// output — measured). Ulp is the wrong ruler for an amplified class;
/// the measured relative bound is the contract. Benign rows measure
/// ~1e-6.
#[test]
#[serial_test::serial]
fn gpu_layer_norm_matches_cpu_within_measured_seams() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);

    // Adversarial rows: mixed magnitudes, a constant row (var = 0, the
    // eps path), subnormal-magnitude entries (the FTZ/DAZ seam inside
    // the mean sum), non-power-of-2 D.
    let d = 6u32;
    let mut rows: Vec<Vec<f32>> = vec![
        vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
        vec![1000.0, 1000.5, 999.5, 1000.25, 999.75, 1000.125],
        vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0], // constant: var = 0
        vec![1e-20, -1e-20, 5e-21, -5e-21, 1e-19, -1e-19], // tiny magnitudes
        vec![
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-30,
            -1e-30,
        ],
    ];
    let mut state = 99u64;
    for _ in 0..40 {
        let mut row = Vec::with_capacity(d as usize);
        for _ in 0..d {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (state >> 40) as f32 / 16_777_216.0;
            row.push(r * 200.0 - 100.0);
        }
        rows.push(row);
    }
    let r_count = rows.len() as u32;
    let values: Vec<f32> = rows.concat();
    let weight: Vec<f32> = (0..d).map(|i| 0.5 + i as f32 * 0.25).collect();
    let bias: Vec<f32> = (0..d).map(|i| -0.1 * i as f32).collect();
    let v_shape = Shape::new(&[r_count, d]).unwrap();
    let w_shape = Shape::new(&[d]).unwrap();
    let b_shape = Shape::new(&[d]).unwrap();

    let mut gpu_out_first: Vec<f32> = Vec::new();
    let mut cpu_out_first: Vec<f32> = Vec::new();
    for eps in [1e-5f32, 1e-12] {
        let gpu_out = ctx
            .execute_layer_norm(
                &values,
                &weight,
                &bias,
                &[&v_shape, &w_shape, &b_shape],
                eps,
            )
            .expect("layer_norm dispatch");
        if gpu_out_first.is_empty() {
            gpu_out_first = gpu_out.clone();
        }
        let mut cpu_out = vec![0.0f32; values.len()];
        let v_layout = borsalino_tensor::layout::TensorLayout::row_major(
            borsalino_tensor::dtype::Dtype::F32,
            v_shape.clone(),
        )
        .unwrap();
        let w_layout = borsalino_tensor::layout::TensorLayout::row_major(
            borsalino_tensor::dtype::Dtype::F32,
            w_shape.clone(),
        )
        .unwrap();
        let b_layout = borsalino_tensor::layout::TensorLayout::row_major(
            borsalino_tensor::dtype::Dtype::F32,
            b_shape.clone(),
        )
        .unwrap();
        LayerNorm::execute(
            (
                borsalino_tensor::exec::View {
                    layout: &v_layout,
                    data: &values,
                },
                borsalino_tensor::exec::View {
                    layout: &w_layout,
                    data: &weight,
                },
                borsalino_tensor::exec::View {
                    layout: &b_layout,
                    data: &bias,
                },
                eps,
            ),
            &mut cpu_out,
        )
        .expect("cpu layer_norm");
        if cpu_out_first.is_empty() {
            cpu_out_first = cpu_out.clone();
        }
        let mut max_rel = 0.0f32;
        for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
            if g == c {
                continue;
            }
            let rel = (g - c).abs() / g.abs().max(c.abs()).max(1e-6);
            max_rel = max_rel.max(rel);
            assert!(
                rel <= 1e-2,
                "layer_norm [{i}] (eps {eps}): gpu {g} vs cpu {c} ({rel:.3e} relative), input row {:?}",
                &values[i / 6 * 6..i / 6 * 6 + 6]
            );
        }
        eprintln!("layer_norm (eps {eps}): observed max {max_rel:.3e} relative");
    }

    // The exact-division constant row is a BIT-EXACT pin: sum = 12,
    // mean = 12/6 = 2 exact on both doors, dev = 0 exactly, var = 0,
    // so both doors compute the same affine chain to the same bits.
    // (The first element is +0.0 on BOTH doors — `(0.0)*s*w + (-0.0)`
    // rounds to +0.0 in IEEE — NOT bias[0]'s own -0.0 pattern; the
    // comparison is door-vs-door, not door-vs-bias.) A constant row
    // whose division is NOT exact is the wobble corner: the phantom
    // deviation from the mean's 1-ulp rounding, amplified by s, is
    // unbounded in relative terms — the varied-row generator above
    // keeps that corner out of the equivalence sweep.
    let c_row = rows
        .iter()
        .position(|r| r.iter().all(|&v| v == 2.0))
        .unwrap();
    let base = c_row * d as usize;
    for i in 0..d as usize {
        assert_eq!(
            gpu_out_first[base + i].to_bits(),
            cpu_out_first[base + i].to_bits(),
            "constant-row output must agree bit-exact across doors"
        );
        if i > 0 {
            // Nonzero bias survives exactly: dev = 0, so out = b.
            assert_eq!(gpu_out_first[base + i], bias[i]);
        }
    }
}

/// `softmax` vs the CPU reference: the max is bit-exact (finite
/// inputs), and the output is measured within 48 ulp worst (full-domain
/// sweeps — mixed-sign rows; the exp seam at its worst compounds with
/// the division tail and the sum's own seam), bound 64. The
/// max-subtraction contract is exercised by the large-magnitude rows
/// (without it, exp overflows to inf and the test fails loudly).
#[test]
#[serial_test::serial]
fn gpu_softmax_matches_cpu_within_measured_seams() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);

    let d = 5u32;
    let mut rows: Vec<Vec<f32>> = vec![
        vec![1000.0, 1000.5, 999.5, 1000.25, 999.75], // the overflow killer
        vec![2.0, 2.0, 2.0, 2.0, 2.0],                // constant -> uniform
        vec![-1000.0, -1000.5, -999.5, -1000.25, -999.75],
        vec![0.0, -0.0, 1e-30, -1e-30, f32::MIN_POSITIVE],
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
    ];
    let mut state = 5u64;
    for _ in 0..40 {
        let mut row = Vec::with_capacity(d as usize);
        for _ in 0..d {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (state >> 40) as f32 / 16_777_216.0;
            row.push(r * 2000.0 - 1000.0);
        }
        rows.push(row);
    }
    let r_count = rows.len() as u32;
    let values: Vec<f32> = rows.concat();
    let shape = Shape::new(&[r_count, d]).unwrap();

    let gpu_out = ctx
        .execute_softmax(&values, values.len(), &[&shape])
        .expect("softmax dispatch");
    let mut cpu_out = vec![0.0f32; values.len()];
    let layout = borsalino_tensor::layout::TensorLayout::row_major(
        borsalino_tensor::dtype::Dtype::F32,
        shape.clone(),
    )
    .unwrap();
    Softmax::execute(
        borsalino_tensor::exec::View {
            layout: &layout,
            data: &values,
        },
        &mut cpu_out,
    )
    .expect("cpu softmax");
    let mut max_d = 0u32;
    for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
        if g != c && g.is_normal() && c.is_normal() {
            max_d = max_d.max(ulps(g, c));
        }
        assert!(
            within_seam(g, c, 64),
            "softmax[{i}]: gpu {g} (0x{:08x}) vs cpu {c} (0x{:08x})",
            g.to_bits(),
            c.to_bits()
        );
    }
    eprintln!("softmax: observed max {max_d} ulp");
    // Both doors' rows sum to ~1 (the contract value).
    for row in 0..r_count as usize {
        let gpu_sum: f32 = gpu_out[row * d as usize..row * d as usize + d as usize]
            .iter()
            .sum();
        assert!((gpu_sum - 1.0).abs() < 1e-4, "gpu row {row} sums {gpu_sum}");
    }
}

/// `transpose_last2` is a pure permutation: bit-exact cross-door, on
/// rank 2/3/4 and non-power-of-2 dims.
#[test]
#[serial_test::serial]
fn gpu_transpose_last2_is_bit_exact() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);
    for dims in [
        vec![3u32, 4],
        vec![5, 7],
        vec![2, 3, 4],
        vec![1, 5, 3, 9],
        vec![7, 1],
    ] {
        let n: u64 = dims.iter().map(|&x| u64::from(x)).product();
        let values: Vec<f32> = (0..n).map(|i| i as f32 * 0.3 - 2.0).collect();
        let shape = Shape::new(&dims).unwrap();
        let gpu_out = ctx
            .execute_transpose_last2(&values, values.len(), &[&shape])
            .expect("transpose dispatch");
        let mut cpu_out = vec![0.0f32; values.len()];
        let layout = borsalino_tensor::layout::TensorLayout::row_major(
            borsalino_tensor::dtype::Dtype::F32,
            shape.clone(),
        )
        .unwrap();
        TransposeLast2::execute(
            borsalino_tensor::exec::View {
                layout: &layout,
                data: &values,
            },
            &mut cpu_out,
        )
        .expect("cpu transpose");
        assert_eq!(
            bits(&gpu_out),
            bits(&cpu_out),
            "dims {dims:?} not bit-exact"
        );
    }
}

/// The entry-level error contracts reject BEFORE dispatch: rank-0 and
/// zero-trailing-axis for softmax, wrong-D weight for layer_norm (the
/// shape rule), rank-1 for transpose.
#[test]
#[serial_test::serial]
fn gpu_l3_entry_gates_reject_before_dispatch() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);

    let scalar = Shape::new(&[]).unwrap();
    match ctx.execute_softmax(&[1.0], 1, &[&scalar]) {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "softmax"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
    let zero_d = Shape::new(&[2, 0]).unwrap();
    match ctx.execute_softmax(&[], 0, &[&zero_d]) {
        Err(TensorError::EmptyTrailingAxis { op }) => assert_eq!(op, "softmax"),
        other => panic!("expected EmptyTrailingAxis, got {other:?}"),
    }
    let v = Shape::new(&[2, 4]).unwrap();
    let w_bad = Shape::new(&[3]).unwrap();
    let b = Shape::new(&[4]).unwrap();
    match ctx.execute_layer_norm(&[0.0; 8], &[0.0; 3], &[0.0; 4], &[&v, &w_bad, &b], 1e-5) {
        Err(TensorError::InnerDimensionMismatch { op, .. }) => assert_eq!(op, "layer_norm"),
        other => panic!("expected InnerDimensionMismatch, got {other:?}"),
    }
    let rank1 = Shape::new(&[6]).unwrap();
    match ctx.execute_transpose_last2(&[1.0; 6], 6, &[&rank1]) {
        Err(TensorError::RankMismatch { op, .. }) => assert_eq!(op, "transpose_last2"),
        other => panic!("expected RankMismatch, got {other:?}"),
    }
}

/// Repeat-dispatch determinism (the handover §5 gate): every T3a
/// kernel, dispatched three times on the same inputs, produces
/// identical bit patterns. The transcendental intrinsics are
/// deterministic per dispatch on a given device — this pins it.
#[test]
#[serial_test::serial]
fn gpu_l3_kernels_are_repeat_dispatch_deterministic() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend);

    // tanh / gelu_tanh
    let input: Vec<f32> = (0..256).map(|i| i as f32 * 0.1 - 12.8).collect();
    let shape = Shape::new(&[input.len() as u32]).unwrap();
    let a1 = ctx.execute_tanh(&input, input.len(), &[&shape]).unwrap();
    let a2 = ctx.execute_tanh(&input, input.len(), &[&shape]).unwrap();
    let a3 = ctx.execute_tanh(&input, input.len(), &[&shape]).unwrap();
    assert_eq!(bits(&a1), bits(&a2));
    assert_eq!(bits(&a2), bits(&a3));

    let g1 = ctx
        .execute_gelu_tanh(&input, input.len(), &[&shape])
        .unwrap();
    let g2 = ctx
        .execute_gelu_tanh(&input, input.len(), &[&shape])
        .unwrap();
    assert_eq!(bits(&g1), bits(&g2));

    // layer_norm (eps in the params buffer must not wobble anything)
    let values: Vec<f32> = (0..30).map(|i| (i as f32) * 0.7 - 10.0).collect();
    let weight = vec![1.25f32; 6];
    let bias = vec![-0.5f32; 6];
    let v_shape = Shape::new(&[5, 6]).unwrap();
    let w_shape = Shape::new(&[6]).unwrap();
    let b_shape = Shape::new(&[6]).unwrap();
    let l1 = ctx
        .execute_layer_norm(
            &values,
            &weight,
            &bias,
            &[&v_shape, &w_shape, &b_shape],
            1e-5,
        )
        .unwrap();
    let l2 = ctx
        .execute_layer_norm(
            &values,
            &weight,
            &bias,
            &[&v_shape, &w_shape, &b_shape],
            1e-5,
        )
        .unwrap();
    let l3 = ctx
        .execute_layer_norm(
            &values,
            &weight,
            &bias,
            &[&v_shape, &w_shape, &b_shape],
            1e-5,
        )
        .unwrap();
    assert_eq!(bits(&l1), bits(&l2));
    assert_eq!(bits(&l2), bits(&l3));

    // softmax
    let s_shape = Shape::new(&[6, 5]).unwrap();
    let s1 = ctx
        .execute_softmax(&values, values.len(), &[&s_shape])
        .unwrap();
    let s2 = ctx
        .execute_softmax(&values, values.len(), &[&s_shape])
        .unwrap();
    let s3 = ctx
        .execute_softmax(&values, values.len(), &[&s_shape])
        .unwrap();
    assert_eq!(bits(&s1), bits(&s2));
    assert_eq!(bits(&s2), bits(&s3));

    // transpose_last2
    let t_shape = Shape::new(&[2, 3, 5]).unwrap();
    let t1 = ctx
        .execute_transpose_last2(&values, values.len(), &[&t_shape])
        .unwrap();
    let t2 = ctx
        .execute_transpose_last2(&values, values.len(), &[&t_shape])
        .unwrap();
    assert_eq!(bits(&t1), bits(&t2));
}

/// The equivalence-class declarations are the contract they claim to
/// be (reviewable without running anything): the transcendental ops
/// declare `Transcendental`, the linear/permutation ops stay `Exact`.
#[test]
fn l3_equivalence_classes_are_declared() {
    use borsalino_tensor::op::{EquivalenceClass, TensorOp};
    for (name, class) in [
        ("tanh", Tanh::EQUIVALENCE),
        ("gelu_tanh", GeluTanh::EQUIVALENCE),
        ("layer_norm", LayerNorm::EQUIVALENCE),
        ("softmax", Softmax::EQUIVALENCE),
    ] {
        assert_eq!(class, EquivalenceClass::Transcendental, "{name}");
    }
    assert_eq!(
        TransposeLast2::EQUIVALENCE,
        EquivalenceClass::Exact,
        "a pure permutation is exact"
    );
    assert_eq!(
        borsalino_tensor::ops::l2::MatMul::EQUIVALENCE,
        EquivalenceClass::Exact,
        "the T2c linear class stays exact"
    );
    assert_eq!(
        borsalino_tensor::ops::l3::Relu::EQUIVALENCE,
        EquivalenceClass::Exact,
        "relu stays exact"
    );
}

// ── T3c: the fused kernel through the harness door ──────────────────

#[test]
#[serial_test::serial]
fn fused_attention_matches_the_cpu_reference() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    // B=2 (batch 1 carries padded tails), H=2, S=5, D=4.
    let dims = [2u32, 2, 5, 4];
    let n = (2 * 2 * 5 * 4) as usize;
    let mut lcg = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..n).map(|_| next()).collect();
    let k: Vec<f32> = (0..n).map(|_| next()).collect();
    let v: Vec<f32> = (0..n).map(|_| next()).collect();
    let mask: Vec<f32> = (0..10)
        .map(|i| if i < 5 || i < 8 { 1.0 } else { 0.0 })
        .collect();
    let shapes = [
        Shape::new(&dims).expect("fixture"),
        Shape::new(&dims).expect("fixture"),
        Shape::new(&dims).expect("fixture"),
        Shape::new(&[2u32, 5]).expect("fixture"),
    ];
    let got = ctx
        .execute_attention(
            &q,
            &k,
            &v,
            &mask,
            &[&shapes[0], &shapes[1], &shapes[2], &shapes[3]],
        )
        .expect("fused attention");
    // The CPU reference (the oracle), via the Executable.
    let want = {
        let layouts: Vec<_> = shapes.iter().map(|s| f32_layout(s.dims())).collect();
        let mut out = vec![0.0f32; n];
        Attention::execute(
            (
                view(&layouts[0], &q),
                view(&layouts[1], &k),
                view(&layouts[2], &v),
                view(&layouts[3], &mask),
            ),
            &mut out,
        )
        .expect("cpu reference");
        out
    };
    let mut max_rel = 0.0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        let rel = ((g - w) / w.abs().max(1e-3)).abs();
        max_rel = max_rel.max(rel);
    }
    eprintln!("harness fused attention vs CPU reference: max relative {max_rel:.3e}");
    // The same seam set and bound as the composed path.
    assert!(max_rel < 1e-5, "relative {max_rel}");

    // Determinism: a second dispatch is bit-for-bit.
    let again = ctx
        .execute_attention(
            &q,
            &k,
            &v,
            &mask,
            &[&shapes[0], &shapes[1], &shapes[2], &shapes[3]],
        )
        .expect("fused attention 2");
    assert_eq!(bits(&got), bits(&again));
}

#[test]
#[serial_test::serial]
fn fused_attention_mask_contracts() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [1u32, 1, 2, 1];
    let shape = Shape::new(&dims).expect("fixture");
    let mask_shape = Shape::new(&[1u32, 2]).expect("fixture");
    let q = vec![1.0f32, 1.0];
    let v = vec![2.0f32, 6.0];
    let run = |k: &[f32], mask: &[f32]| -> Vec<f32> {
        ctx.execute_attention(&q, k, &v, mask, &[&shape, &shape, &shape, &mask_shape])
            .expect("fused")
    };
    // Reviewer cases A / C / B (r1 #81): uniform for fully masked at
    // any magnitude; the B corner documented.
    assert_eq!(run(&[0.0, 1e38], &[0.0, 0.0]), vec![4.0, 4.0]);
    let out = run(&[-1e38, -1e38], &[0.0, 0.0]);
    assert!(out.iter().all(|x| x.is_finite()));
    assert_eq!(out, vec![4.0, 4.0]);
    assert_eq!(run(&[f32::MIN, 0.0], &[1.0, 0.0]), vec![4.0, 4.0]);
}

#[test]
#[serial_test::serial]
fn fused_attention_harness_validates_the_mask() {
    // r1 #82 P1: the harness entry previously trusted mask values
    // the typed door rejects — and its empty short-circuit bypassed
    // even that. Both rejections now fire BEFORE the empty return.
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    let dims = [1u32, 1, 2, 0]; // D=0: empty output
    let shape = Shape::new(&dims).expect("fixture");
    let mask_shape = Shape::new(&[1u32, 2]).expect("fixture");
    match ctx.execute_attention(
        &[],
        &[],
        &[],
        &[1.0, 0.5],
        &[&shape, &shape, &shape, &mask_shape],
    ) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!((op, index), ("attention", 1));
        }
        other => panic!("expected InvalidMask on the empty shape, got {other:?}"),
    }
    // Nonempty: the same rejection (a 0.5 mask is not truthy-trusted).
    let dims = [1u32, 1, 2, 1];
    let shape = Shape::new(&dims).expect("fixture");
    match ctx.execute_attention(
        &[1.0, 1.0],
        &[0.5, -0.5],
        &[2.0, 6.0],
        &[1.0, 0.5],
        &[&shape, &shape, &shape, &mask_shape],
    ) {
        Err(TensorError::InvalidMask { op, index, .. }) => {
            assert_eq!((op, index), ("attention", 1));
        }
        other => panic!("expected InvalidMask on the nonempty shape, got {other:?}"),
    }
}

#[test]
#[serial_test::serial]
fn fused_attention_perf_smoke_vs_composed() {
    // NOT a gate — a recorded smoke measurement. T4 owns the real
    // perf gates; this prints the composed-vs-fused wall-clock ratio
    // on a shape big enough for the S^2 traffic to matter.
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    for dims in [[2u32, 4, 128, 64], [1u32, 12, 512, 64]] {
        let n = dims.iter().map(|&x| x as usize).product::<usize>();
        let mut lcg = 42u64;
        let mut next = || {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
        };
        let q: Vec<f32> = (0..n).map(|_| next()).collect();
        let k: Vec<f32> = (0..n).map(|_| next()).collect();
        let v: Vec<f32> = (0..n).map(|_| next()).collect();
        let (b, s) = (dims[0] as usize, dims[2] as usize);
        let mask: Vec<f32> = (0..b * s)
            .map(|i| if i % s < s - 8 { 1.0 } else { 0.0 })
            .collect();
        let shape = Shape::new(&dims).expect("fixture");

        // Composed: six separate dispatches (mul, transpose_last2,
        // matmul, mask, softmax, matmul) with two [B,H,S,S]
        // intermediates (through the typed door, as the consumer runs it).
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        // warm both pipelines
        let _ = q_t.attention(&k_t, &v_t, &mask).expect("warm");
        let _ = q_t.attention_fused(&k_t, &v_t, &mask).expect("warm");
        let t0 = std::time::Instant::now();
        let composed = q_t.attention(&k_t, &v_t, &mask).expect("composed");
        let t_composed = t0.elapsed();
        let t1 = std::time::Instant::now();
        let fused = q_t.attention_fused(&k_t, &v_t, &mask).expect("fused");
        let t_fused = t1.elapsed();
        let c = composed.to_host().expect("rb");
        let f = fused.to_host().expect("rb");
        assert_eq!(bits(&c), bits(&f), "bit-exact at the perf shape too");
        eprintln!(
            "perf smoke B={} H={} S={} D={}: composed {t_composed:?}, fused {t_fused:?}, ratio {:.2}x",
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            t_composed.as_secs_f64() / t_fused.as_secs_f64()
        );
    } // shape loop
}
