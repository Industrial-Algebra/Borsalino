//! T4b — the perf gates. Always-on (no opt-in env, no `#[ignore]`):
//! wherever GPU tests run, the fused attention carries a REGRESSION
//! gate — the fused door must never grossly lose to the composed door
//! — and both doors sit under absolute clamps wide enough for runner
//! noise yet tight enough to catch a catastrophic slowdown. The
//! shape sweep that documents WHERE the fused door wins (and why)
//! runs alongside as a printed, non-asserted measurement; the
//! analysis lives in `docs/perf/2026-12-13-fused-attention-crossover.md`.
//!
//! Skip discipline matches `gpu_l0.rs`: runs only where a GPU exists,
//! fails hard under `BORSALINO_TENSOR_REQUIRE_GPU` if none does.
//!
//! Timing methodology: each door gets warm-up dispatches (pipeline
//! compile + first-touch effects, run OUTSIDE the measurement —
//! warm-up samples must never enter the minimum), then N timed
//! repeats; the MINIMUM of the timed repeats is the estimate. The minimum is the
//! honest "how fast does this path run absent interference" — the
//! noise floor only ever ADDS time, so min-of-N is the robust
//! statistic for a gate that must not flake on a loaded CI runner.
#![cfg(feature = "gpu")]

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use borsalino_tensor::gpu::TensorGpu;
use borsalino_tensor::gpu::typed::GpuTensor;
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

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Deterministic LCG in [-1, 1) — the smoke fixture's generator,
/// kept so the sweep's numbers stay comparable with the T3c-era
/// records.
fn lcg_stream(seed: u64, n: usize) -> Vec<f32> {
    let mut lcg = seed;
    let mut next = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lcg >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

/// One benchmark case: build the fixture, warm both doors, time each
/// with min-of-`reps`, and return the two minima. The warm-up count
/// (2) covers the pipeline compile and the first-dispatch allocator
/// effects; the measurement discards nothing it did not warm.
struct Timing {
    composed: Duration,
    fused: Duration,
}

fn time_both(
    ctx: &Arc<TensorGpu<impl borsalino::GpuBackend>>,
    dims: [u32; 4],
    warmups: usize,
    reps: usize,
) -> Timing {
    let n = dims.iter().map(|&x| x as usize).product::<usize>();
    let q = lcg_stream(42, n);
    let k = lcg_stream(43, n);
    let v = lcg_stream(44, n);
    let (b, s) = (dims[0] as usize, dims[2] as usize);
    let mask: Vec<f32> = (0..b * s)
        .map(|i| if i % s < s - 8 { 1.0 } else { 0.0 })
        .collect();
    let shape = Shape::new(&dims).expect("fixture");
    let q_t = GpuTensor::from_host(ctx, &q, &shape).expect("upload");
    let k_t = GpuTensor::from_host(ctx, &k, &shape).expect("upload");
    let v_t = GpuTensor::from_host(ctx, &v, &shape).expect("upload");
    let run = |fused: bool| -> Duration {
        // Warm-ups run OUTSIDE the measurement — their samples must
        // never enter the minimum (r1 #84: a warm-up faster than
        // every timed sample used to win the min outright — samples
        // [1, 2, 10, 11, 12, 13, 14] returned 1, not 10). They exist
        // to absorb the pipeline compile and first-dispatch
        // allocator effects so the timed reps measure steady state.
        for _ in 0..warmups {
            let out = if fused {
                q_t.attention_fused(&k_t, &v_t, &mask).expect("fused")
            } else {
                q_t.attention(&k_t, &v_t, &mask).expect("composed")
            };
            drop(out);
        }
        let mut best = Duration::MAX;
        for _ in 0..reps {
            let t0 = Instant::now();
            let out = if fused {
                q_t.attention_fused(&k_t, &v_t, &mask).expect("fused")
            } else {
                q_t.attention(&k_t, &v_t, &mask).expect("composed")
            };
            let dt = t0.elapsed();
            // The timed region is the dispatch call ALONE — submit
            // plus the synchronous queue-drain wait; the typed door
            // blocks until the GPU work completes, so the measurement
            // covers the full execution. `elapsed()` runs BEFORE the
            // drop, so the result's destructor is outside the timing
            // too, and no to_host runs in this closure — readback is
            // deliberately unmeasured.
            drop(out);
            if dt < best {
                best = dt;
            }
        }
        best
    };
    Timing {
        composed: run(false),
        fused: run(true),
    }
}

/// The pinned gate cases. The RATIO gate (fused ≤ composed × 1.5)
/// lives only in the fused door's WIN region — the shapes where the
/// fused kernel is the RIGHT choice and a regression eats real
/// margin: small S (the dispatch-overhead regime, where the
/// composed path's six per-op dispatches — each a submit plus a
/// `vkQueueWaitIdle` queue-drain — are the floor) and small D (the
/// narrow per-row working set; the D-scaling fingerprint, see the
/// crossover doc). Outside the win region the fused door is DOCUMENTED to
/// lose (0.36x at [1,12,512,64]); there the gate is absolute
/// clamps only — a catastrophic regression net that does not
/// pretend the fused door should be competitive where it is not.
///
/// Bit-exactness is asserted at every gate shape BEFORE any timing:
/// a kernel that breaks correctness at the perf shapes fails
/// deterministically, before timing noise could mask it.
#[test]
#[serial_test::serial]
fn fused_attention_regression_gates() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();

    // (dims, ratio gate?, fused clamp, composed clamp). The clamps
    // sit at >10x the measured 5080 minima — wide for runner noise,
    // tight enough that a serialization bug or allocator pathology
    // blows through them (see the crossover doc's CI-noise section).
    const CASES: [([u32; 4], bool, Duration, Duration); 4] = [
        (
            [1, 4, 16, 64],
            true,
            Duration::from_millis(15),
            Duration::from_millis(40),
        ),
        (
            [1, 4, 32, 64],
            true,
            Duration::from_millis(15),
            Duration::from_millis(40),
        ),
        (
            [1, 4, 128, 16],
            true,
            Duration::from_millis(15),
            Duration::from_millis(40),
        ),
        (
            [1, 12, 512, 64],
            false,
            Duration::from_millis(200),
            Duration::from_millis(100),
        ),
    ];
    for (dims, ratio_gated, fused_clamp, composed_clamp) in CASES {
        // Correctness outranks timing — the bit-exact pin runs
        // before any timing statement can be made about the shape.
        let n = dims.iter().map(|&x| x as usize).product::<usize>();
        let q = lcg_stream(42, n);
        let k = lcg_stream(43, n);
        let v = lcg_stream(44, n);
        let (b, s) = (dims[0] as usize, dims[2] as usize);
        let mask: Vec<f32> = (0..b * s)
            .map(|i| if i % s < s - 8 { 1.0 } else { 0.0 })
            .collect();
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        let composed = q_t.attention(&k_t, &v_t, &mask).expect("composed");
        let fused = q_t.attention_fused(&k_t, &v_t, &mask).expect("fused");
        let c = composed.to_host().expect("readback");
        let f = fused.to_host().expect("readback");
        assert_eq!(bits(&c), bits(&f), "bit-exact at {dims:?}");

        let t = time_both(&ctx, dims, 2, 5);
        eprintln!(
            "gate B={} H={} S={} D={}: composed {:?}, fused {:?}, ratio {:.2}x",
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            t.composed,
            t.fused,
            t.composed.as_secs_f64() / t.fused.as_secs_f64()
        );
        if ratio_gated {
            // The ratio gate: fused must not grossly LOSE to composed
            // in its win region. 3/2 in Duration integer arithmetic —
            // fused*2 <= composed*3 is exactly fused <= composed × 1.5
            // with no float rounding.
            assert!(
                t.fused * 2 <= t.composed * 3,
                "fused regression at {dims:?}: fused {:?} > composed {:?} x 1.5",
                t.fused,
                t.composed
            );
        }
        assert!(
            t.fused <= fused_clamp,
            "fused absolute clamp at {dims:?}: {:?} > {fused_clamp:?}",
            t.fused
        );
        assert!(
            t.composed <= composed_clamp,
            "composed absolute clamp at {dims:?}: {:?} > {composed_clamp:?}",
            t.composed
        );
    }
}

/// The crossover sweep — DOCUMENTED, not asserted. Prints the
/// fused-vs-composed ratio across the S grid (the axis that drives
/// the S² score traffic) at two B·H densities, plus bit-exactness at
/// every point (free: the fixtures are already built). The numbers
/// land in the crossover doc; the asserts here are only the
/// bit-exactness pins, never the timings. Kept in the suite (not
/// `#[ignore]`d) so every GPU CI run re-records the table in its
/// logs — visible under `--nocapture`/`--show-output` (default
/// libtest capture hides a passing test's stderr; the Metal
/// handoff's gate matrix already runs `--nocapture`).
#[test]
#[serial_test::serial]
fn fused_vs_composed_crossover_sweep() {
    let Some(backend) = gpu() else { return };
    let ctx = TensorGpu::new(backend).into_shared();
    for dims in [
        [1u32, 4, 16, 64],
        [1u32, 4, 32, 64],
        [1u32, 4, 64, 64],
        [1u32, 4, 128, 64],
        [1u32, 4, 256, 64],
        [1u32, 4, 512, 64],
        [2u32, 4, 128, 64],
        [4u32, 4, 128, 64],
        [1u32, 12, 128, 64],
        [1u32, 12, 512, 64],
        [1u32, 4, 128, 32],
        [1u32, 4, 128, 16],
        [1u32, 4, 512, 32],
    ] {
        let n = dims.iter().map(|&x| x as usize).product::<usize>();
        let q = lcg_stream(42, n);
        let k = lcg_stream(43, n);
        let v = lcg_stream(44, n);
        let (b, s) = (dims[0] as usize, dims[2] as usize);
        let mask: Vec<f32> = (0..b * s)
            .map(|i| if i % s < s - 8 { 1.0 } else { 0.0 })
            .collect();
        let shape = Shape::new(&dims).expect("fixture");
        let q_t = GpuTensor::from_host(&ctx, &q, &shape).expect("upload");
        let k_t = GpuTensor::from_host(&ctx, &k, &shape).expect("upload");
        let v_t = GpuTensor::from_host(&ctx, &v, &shape).expect("upload");
        let composed = q_t.attention(&k_t, &v_t, &mask).expect("composed");
        let fused = q_t.attention_fused(&k_t, &v_t, &mask).expect("fused");
        let c = composed.to_host().expect("readback");
        let f = fused.to_host().expect("readback");
        assert_eq!(bits(&c), bits(&f), "bit-exact at {dims:?}");

        let t = time_both(&ctx, dims, 2, 5);
        eprintln!(
            "sweep B={} H={} S={} D={}: composed {:?}, fused {:?}, ratio {:.2}x",
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            t.composed,
            t.fused,
            t.composed.as_secs_f64() / t.fused.as_secs_f64()
        );
    }
}
