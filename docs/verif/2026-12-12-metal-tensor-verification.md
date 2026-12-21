# Metal Verification Report — `borsalino-tensor` (Pre-Release-Train Gate)

- **Date:** 2026-12-12
- **Machine:** `hantaro` (Apple Silicon ARM64, `Darwin 27.0.0`, `RELEASE_ARM64_T6050`)
- **`develop` HEAD:** `dc10b2d` (`Merge pull request #83 from Industrial-Algebra/feat/tensor-t4a-golden-embedding`)
- **PR #84 (`feat/tensor-t4b-perf-gates`) HEAD:** `12a7c40` (open, converged at r3; `gpu_perf` also run on Metal from a detached worktree — see §1 and §5)
- **Verdict:** **HOLD RELEASE TRAIN** — 1 seam exceedance (`tanh` / `gelu_tanh`, including `tanh(x) = NaN` at every tested `x ≥ 44.37` and `gelu_tanh(x) = NaN` at every tested `x ≥ 10.1`; suspected fast-math, unverified) + 2 backend findings diagnosed from emitted MSL and source. No fix has been applied, so no finding is confirmed by a passing re-run.

---

## 1. Gate Matrix Results

All GPU suites were run sequentially with `BORSALINO_TENSOR_REQUIRE_GPU=1` and `CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`.

### `develop` (`dc10b2d`, post-#83)

| Suite | Command | Passed | Failed | Ignored | Duration |
|---|---|---:|---:|---:|---:|
| `gpu_l0` | `cargo test -p borsalino-tensor --features gpu --test gpu_l0 -- --nocapture` | 8 | 3 | 0 | 0.35s |
| `gpu_l1` | `cargo test -p borsalino-tensor --features gpu --test gpu_l1 -- --nocapture` | 13 | 5 | 0 | 78.23s |
| `gpu_l2` | `cargo test -p borsalino-tensor --features gpu --test gpu_l2 -- --nocapture` | 8 | 4 | 0 | 0.14s |
| `gpu_l3` | `cargo test -p borsalino-tensor --features gpu --test gpu_l3 -- --nocapture` | 5 | 8 | 0 | 0.25s |
| `gpu_typed` | `cargo test -p borsalino-tensor --features gpu --test gpu_typed -- --nocapture` | 24 | 15 | 0 | 78.06s |
| `gpu_golden` | `cargo test -p borsalino-tensor --features gpu --test gpu_golden -- --nocapture` | 1 | 2 | 0 | 0.46s |
| **Tensor GPU total** | | **59** | **37** | **0** | |
| CPU door (`borsalino-tensor`) | `cargo test -p borsalino-tensor` | 194 (+3 doctests) | 0 | 0 | ~5.0s |
| Root Metal (`borsalino`) | `BORSALINO_REQUIRE_METAL=1 cargo test --features metal` | 47 (+2 doctests) | 0 | 0 (+5 doc) | 0.17s |

### PR #84 (`feat/tensor-t4b-perf-gates` @ `12a7c40`, detached worktree)

| Suite | Command | Passed | Failed | Ignored | Duration |
|---|---|---:|---:|---:|---:|
| `gpu_perf` | `cargo test -p borsalino-tensor --features gpu --test gpu_perf -- --nocapture` | 2 *(vacuous — see §3, §5)* | 0 | 0 | 0.35s |
| CPU door (`borsalino-tensor`) | `cargo test -p borsalino-tensor` | 194 (+3 doctests) | 0 | 0 | — |

---

## 2. Seam Table

Per the seam discipline (§3 of the handoff), no bounds were widened and no tests were skipped.

| Seam | 5080 observed | 5080 bound (asserted) | Metal observed | Status |
|---|---|---|---|---|
| `tanh` | 1 ulp | 2 ulp (`gpu_l3.rs:245`) | **2,376,221,280** raw bit distance (`x = -1e-30` → `+0.0`); **NaN** at every tested `x ≥ 44.37` (incl. `x = 88`); **0.0** at the tested `x ∈ {44.0, 44.3, 44.35, 44.36}` and for all 204 tested `|x| ≤ 2^-25`; up to 2.7×10⁶ bit-dist at `±1e-7` | **EXCEEDED (Finding 3)** |
| `exp` | ≤2 normal / 30 worst @ x=88 | 32 ulp (`gpu_l3.rs:244`) | **30 ulp** (over 220 samples) | PASS |
| `1/sqrt` (incl. eps-scale) | 2 ulp | 2 ulp (`gpu_l3.rs:237,246`) | **1 ulp** (full 220 samples + 36 eps-scale down to `1e-12`) | PASS |
| `softmax` | 48 ulp | 64 ulp | *blocked* (`gpu 0.0` vs `cpu 0.18803786`) | **BLOCKED (Finding 1)** |
| `gelu_tanh` | 2.163e-6 rel | 1e-4 rel (`gpu_l3.rs:369`) | **1.490e-1 rel** at `x = -5` (`-1.4901161e-7` vs `-2.9802322e-7`; true rel `0.5`); **NaN** at every tested `x ≥ 10.1` | **EXCEEDED (Finding 3)** |
| `layer_norm` | 5.5e-3 rel | (measured) | *blocked* (`gpu 0.0` vs `cpu 0.19418928`, rel `1.000e0`) | **BLOCKED (Finding 1)** |
| composed attention | 7.1e-7 rel | 1e-5 | *blocked* (rel `1.000e0`) | **BLOCKED (Finding 1)** |
| fused attention | 1.28e-6 rel | 1e-5 | *blocked* (rel `1.000e0`) | **BLOCKED (Finding 1)** |

---

## 3. Fused-vs-Composed Bit-Exactness Verdict

**UNVERIFIED / BLOCKED BY FINDING 1.**

`typed_attention_fused_is_bit_exact_with_composed` (in `gpu_typed`) and the bit-exactness assertions in `gpu_perf` (PR #84) both passed **vacuously**: both the composed and fused attention paths produced all-zero outputs because `params` buffers read as `0u` under Finding 1. Re-verify after Finding 1 is fixed.

---

## 4. WGSL→MSL & Metal Backend Findings

### Finding 1 (Blocker): `naga_msl_fixup` rewrites `array<u32>` storage buffers to `device const float*`

- **Location:** `src/metal.rs:240-310` (`naga_msl_fixup` / `fix_device_line`)
- **Mechanism:** Naga emits `typedef float type_N[1];` for `array<f32>` and `typedef uint type_M[1];` for `array<u32>`. `naga_msl_fixup` strips all `typedef ... type_N[1];` lines and unconditionally rewrites every `device type_N const& name` to `device const float* name` (and mutable to `device float* name`), ignoring the element type.
- **Observed MSL** (e.g. `~/.cache/borsalino/transpose_2d_925d4e0999aced82.msl`):
  ```metal
  , device const float* params [[buffer(2)]]
  ...
  uint rows = params[0];
  ```
- **Effect:** In MSL, reading `uint` from `device const float*` performs an implicit `float`→`uint` conversion on the raw `u32` bit pattern. Small integer dimensions/indices (e.g. `11` = `0x0000000B`) are denormal `f32` values (`~1.5e-44`) that convert to `0u`.
- **Impact:** Breaks every `params`-carrying kernel (`transpose_2d`, `transpose_last2`, `broadcast_*`, `rowwise_l2_norm`, `masked_mean`, `matmul`, `batched_matmul`, `softmax`, `layer_norm`, `fused_attention`) and `gather` (`indices: array<u32>`). The failure pattern is consistent with this cause; the remaining 32 of the 37 failures are attributed to it by subtraction (37 − 2 Finding 2 − 3 Finding 3), not confirmed per test or by a fixing re-run.

### Finding 2 (Blocker): `arrayLength` underflows `uint` on 0-byte buffers (78s GPU hang)

- **Location:** naga MSL emission for `arrayLength(&buf)` + `src/metal.rs` `bind_buffer_sizes`
- **Observed MSL** (`~/.cache/borsalino/sum_aeead0c001722efb.msl`):
  ```metal
  if (_e4 < (1 + (_buffer_sizes.size0 - 0 - 4) / 4)) {
  ```
- **Effect:** When an input buffer is empty (`size0 == 0`), `0u - 4u` underflows unsigned 32-bit arithmetic to `0xFFFF_FFFC` (`4,294,967,292`), yielding `1_073_741_824` (`2^30`) elements.
- **Impact:** `gpu_sum_of_empty_input_is_zero` (`gpu_l1`) and `typed_empty_contracts_match_harness_dispatched_results` (`gpu_typed`) each loop for ~78 seconds reading out-of-bounds memory and return `NaN` (`0x7fc00000` / `2143289344`) instead of `0.0`.

### Finding 3 (Seam / Correctness): `metal::tanh` & `gelu_tanh` exceed measured bounds and produce `NaN` on finite positive inputs

- **Likely cause (not verified by experiment):** both `newLibraryWithSource:options:error:` call sites in `src/metal.rs` (lines `672` and `1276`) pass `options: nil`, which uses Metal's default `fastMathEnabled = YES`. Confirm by re-running with fast-math disabled; do not assume without measuring.
- **Observed in `gpu_l3`:**
  - `gpu_transcendental_seam_distances`: `tanh` max **2,376,221,280** (`ulps` raw bit distance; `gpu_l3.rs:245` asserts `<= 2`).
  - `gpu_tanh_matches_cpu_within_measured_seams`: fails at the first violating index `tanh[1]` (`x = f32::MIN_POSITIVE`): `gpu 0 (0x00000000)` vs `cpu 1.1754944e-38 (0x00800000)`.
  - `gpu_gelu_tanh_matches_cpu_within_measured_seams`: fails at `gelu_tanh[12]` (`x = -5`): `gpu -1.4901161e-7` vs `cpu -2.9802322e-7` (`1.490e-1` test-relative, `0.5` true relative, vs `1e-4` bound and 5080's `2.163e-6`).
- **Observed per-sample (diagnostic probe, Appendix A; 219 normal samples in the seam-probe set):**
  - **Finite-input `NaN` (not merely a tolerance widening):** `metal::tanh(x)` returns `NaN` (`0x7fc00000`) at every tested positive `x ≥ 44.37` (`44.37, 44.4, 44.5, 45, 50, 64, 88, 100, 1000, 1e6, f32::MAX`) and `0.0` at the tested points `44.0, 44.3, 44.35, 44.36` (exact is `1.0`; `40.0` still returns `1.0` — the boundaries between `40` and `44` and between `44.36` and `44.37` are bracketed by the tested points only). Negative large inputs (`-44.37` through `-f32::MAX`) return `-1.0` exactly.
  - **`gelu_tanh` inherits the `NaN`:** `gelu_tanh(x)` calls `tanh(0.7978846*(x + 0.044715*x^3))`, that argument reaches `44.37` at `x ≈ 10.0617` (analytic, taking the `tanh` threshold as `44.37`), so `gelu_tanh(x)` returns `NaN` at every tested `x ≥ 10.1` (`10.0` returns `10.0`; `10.1, 10.15, 10.16, 10.17, 10.2, 10.5, 11, 12, 20, 100` all return `NaN`; the boundary between `10.0` and `10.1` is not located).
  - **Small-`|x|` accuracy & flush:** `metal::tanh(x)` flushes to `+0.0` for all 204 tested inputs with `|x| ≤ 2^-25` (every `±2^-k`, `k = 25..=126`, plus `±1e-30` and `±f32::MIN_POSITIVE`; the sign is lost; `-1e-30` vs `+0.0` is what produces the raw `2,376,221,280` bit distance because `ulps` in `gpu_l3.rs:43` diffs `u32` bits across the sign bit). On the `±2^-k` grid, 33 of the 38 samples with `k = 4..=22` exceed 2 bit distance (max `262,152` at `-2^-20`, a true relative error of `3.1e-2`); the fixed sweep's other exceedances are `2.70×10^6` bit distance at `±1e-7` (`gpu = ±1.19209e-7`, `|gpu - cpu| = 1.92e-8`) and `26–47` at `|x| ≈ 0.01`.
  - **Consequence:** this is **not** a bound-widening decision — `tanh(88) = NaN` and `gelu_tanh(10.1) = NaN` violate the finite-output contract on ordinary finite inputs.
- **Note:** `exp` (`30 ulp`, bound `32`) and `1/sqrt` (`1 ulp`, bound `2`, including epsilon-scale down to `1e-12`) both pass within the 5080 bounds.

### WGSL→MSL Portability Checklist (§4 of handoff)

- `fn tanh` shadowing builtin: **note** — the current `TANH` kernel (`borsalino-tensor/src/gpu/kernels.rs:408`) is named `fn tanh_kernel` (not `fn tanh`), so shadowing is not exercised; `tanh_kernel` compiled and ran without naga/MSL rejection.
- Entry point naming (MSL `main` reservation): inert for tensor kernels (all named); root `metal::tests::main_entry_point_compiles_and_runs` passed.
- Module-scope helper fns reading storage bindings (`fused_score` in `FUSED_ATTENTION`): compiled to MSL and dispatched without compile/pipeline error (runtime correctness blocked by Finding 1).
- Workgroup 256 & storage buffer count: no Metal limits hit.

---

## 5. Informational Perf Notes & PR #84 (`T4b`) Status

*(Not a release-train gate. PR #84 adds `borsalino-tensor/tests/gpu_perf.rs` and `docs/perf/2026-12-13-fused-attention-crossover.md`; it did not modify `docs/plans/2026-12-12-metal-tensor-verification-handoff.md`, but its crossover doc notes that the Metal session should re-record the 13-shape crossover table using min-of-N (`gpu_perf`, 2 warm-ups excluded + 5 timed reps).)*

**All Metal attention timings below are INVALID as workload measurements** because Finding 1 zeroes every `params` buffer: both the composed and fused paths execute degenerate zero-dimension loops and produce all-zero outputs. They are recorded only to show what `gpu_l3` and `gpu_perf` printed at this baseline, and why `gpu_perf`'s `2 passed; 0 failed` on Metal is **vacuous**.

### `gpu_l3` perf smoke (`develop` @ `dc10b2d`, single-shot, invalid under Finding 1)

- `B=2 H=4 S=128 D=64`: composed `1.125ms`, fused `176.834µs`, ratio `6.36x`
- `B=1 H=12 S=512 D=64`: composed `2.020ms`, fused `450.042µs`, ratio `4.49x`

### `gpu_perf` (`PR #84` @ `12a7c40`, min-of-5 after 2 warm-ups, **vacuous under Finding 1**)

- `fused_attention_regression_gates` (4 gated shapes):
  - `[1,4,16,64]`: composed `1.115ms`, fused `180.792µs`, ratio `6.17x`
  - `[1,4,32,64]`: composed `1.125ms`, fused `218.917µs`, ratio `5.14x`
  - `[1,4,128,16]`: composed `1.098ms`, fused `191.917µs`, ratio `5.72x`
  - `[1,12,512,64]`: composed `2.272ms`, fused `202.042µs`, ratio `11.25x`
- `fused_vs_composed_crossover_sweep` (13 shapes): composed `862µs–1.766ms`, fused `135µs–188µs`, ratio `5.41x–9.38x` (fused flat in S and D, consistent with a zeroed loop bound under Finding 1).

**Action after Finding 1 lands:** re-run the full gate matrix *including* `gpu_perf` (post-#84 merge) on Hantaro to verify real fused-vs-composed bit-exactness, real Metal seams (`softmax`, `layer_norm`, composed/fused attention), and a valid min-of-N Metal crossover table.

---

## Appendix A — Per-sample `tanh` / `gelu_tanh` diagnostic probe

The suite tests report the `tanh` seam as a single maximum and assert at the first violating sample, which hides the behaviours in §4 (Finding 3). The probe at the end of this appendix re-uses the suite's own fixtures (the `PROBE` WGSL and `xs` stream from `gpu_transcendental_seam_distances`; the fixed inputs from the two `*_matches_cpu_within_measured_seams` tests) and prints `gpu` vs `cpu` with bit patterns. It asserts nothing and is **not** part of the crate. To reproduce on Hantaro (run nothing else on the GPU meanwhile):

1. Save the code block below as `borsalino-tensor/tests/zz_probe_metal_tanh.rs`.
2. `BORSALINO_TENSOR_REQUIRE_GPU=1 cargo test -p borsalino-tensor --features gpu --test zz_probe_metal_tanh -- --nocapture`
3. Delete the file again (`git status` must be clean).

The block below is the source that produced the recorded output (re-run at this revision: identical, 327 output lines). Per section:

- **Section 1** dispatches `gpu_l3.rs`'s exact `PROBE` WGSL on its 220-element `xs` stream and prints every normal sample with `ulps(gpu, cpu) > 2`. Observed on `hantaro`: 10 of 219 normal samples exceed 2 ulp (`±MIN_POSITIVE`, `±1e-30`, `±1e-7`, `88.0`, `-9.236e-3`, `-6.756e-3`, `1.192e-2`).
- **Section 2** dispatches `TensorGpu::execute_tanh` on `[0, ±MIN_POSITIVE, ±1e-30, ±0.5, ±1, ±10, ±88]`. Observed: `88.0 -> NaN (0x7fc00000)`; `±MIN_POSITIVE` and `±1e-30 -> +0.0`; `-1.0` differs by 2; the rest exact.
- **Section 3** dispatches `TensorGpu::execute_tanh` on `±2^-k` for `k = 0..=126` (254 samples). Observed: 33 of the 38 samples with `k = 4..=22` have `bitdist > 2` (max `262152` at `-2^-20`, a true relative error of `3.1e-2`); **all 204 samples with `k = 25..=126` return `+0.0`**.
- **Section 4** dispatches `TensorGpu::execute_gelu_tanh` on `gpu_l3.rs`'s fixed inputs. Observed: `x = -5 -> gpu -1.4901161e-7 (0xb4200000)` vs `cpu -2.9802322e-7 (0xb4a00000)`.
- **Section 5** dispatches `TensorGpu::execute_tanh` on large `|x|`. Observed: `40 -> 1.0`; `44.0, 44.3, 44.35, 44.36 -> 0.0`; `44.37, 44.4, 44.5, 45, 50, 64, 88, 100, 1000, 1e6, f32::MAX -> NaN`; `-44.37..-f32::MAX -> -1.0`.
- **Section 6** dispatches `TensorGpu::execute_gelu_tanh` on large `|x|`. Observed: `10.0 -> 10.0`; `10.1, 10.15, 10.16, 10.17, 10.2, 10.5, 11, 12, 20, 100 -> NaN`; `-10.2, -12, -100 -> -0.0`.

```rust
//! THROWAWAY PROBE — not part of the PR. Deleted after one run.
//! Prints the per-sample `tanh` (and `gelu_tanh`) deviations on this
//! device that the suite tests only report as a single maximum.

#![cfg(feature = "gpu")]

use borsalino::GpuBackend as _;
use borsalino_tensor::dtype::Dtype;
use borsalino_tensor::exec::{Executable, View};
use borsalino_tensor::gpu::TensorGpu;
use borsalino_tensor::layout::{Shape, TensorLayout};
use borsalino_tensor::ops::l3::{GeluTanh, Tanh};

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
    out[2u * n + i] = 1.0 / sqrt(xs[i] * xs[i] + 0.5);
}
"#;

fn ulps(a: f32, b: f32) -> u32 {
    a.to_bits().abs_diff(b.to_bits())
}

fn cpu_ref(op_input: &[f32]) -> Vec<f32> {
    let shape = Shape::new(&[op_input.len() as u32]).unwrap();
    let layout = TensorLayout::row_major(Dtype::F32, shape).unwrap();
    let mut out = vec![0.0f32; op_input.len()];
    Tanh::execute(
        View {
            layout: &layout,
            data: op_input,
        },
        &mut out,
    )
    .expect("cpu tanh");
    out
}

#[test]
#[serial_test::serial]
fn probe_metal_tanh_per_sample() {
    let backend = borsalino::init().expect("backend");

    // ---- 1. The seam probe's exact sample set, per sample. ----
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
    let mut state = 0x1234_5678_u64;
    for _ in 0..200 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (state >> 40) as f32 / 16_777_216.0;
        xs.push(r * 20.0 - 10.0);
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

    let normal_count = xs.iter().filter(|x| x.is_normal()).count();
    let mut differing = 0usize;
    let mut over_bound = 0usize;
    let mut max_same_sign: u32 = 0;
    let mut max_abs: f32 = 0.0;
    eprintln!("--- seam-probe tanh: samples with bit distance > 2 ---");
    for (i, &x) in xs.iter().enumerate() {
        if !x.is_normal() {
            continue;
        }
        let g = got[xs.len() + i];
        let c = x.tanh();
        let d = ulps(g, c);
        if g != c {
            differing += 1;
        }
        if g.is_sign_negative() == c.is_sign_negative() && g != 0.0 && c != 0.0 {
            max_same_sign = max_same_sign.max(d);
            max_abs = max_abs.max((g - c).abs());
        }
        if d > 2 {
            over_bound += 1;
            eprintln!(
                "x={x:e} (0x{:08x}) gpu={g:e} (0x{:08x}) cpu={c:e} (0x{:08x}) bitdist={d}",
                x.to_bits(),
                g.to_bits(),
                c.to_bits()
            );
        }
    }
    eprintln!(
        "seam-probe tanh summary: {normal_count} normal samples, {differing} differ, {over_bound} over the 2-ulp bound; among same-sign nonzero pairs: max bitdist {max_same_sign}, max |gpu-cpu| {max_abs:e}"
    );

    // ---- 2. The harness tanh door on the suite test's fixed inputs. ----
    let ctx = TensorGpu::new(backend);
    let fixed: Vec<f32> = vec![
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
    let shape = Shape::new(&[fixed.len() as u32]).unwrap();
    let g = ctx
        .execute_tanh(&fixed, fixed.len(), &[&shape])
        .expect("tanh dispatch");
    let c = cpu_ref(&fixed);
    eprintln!("--- harness tanh door, fixed inputs ---");
    for i in 0..fixed.len() {
        eprintln!(
            "x={:e} (0x{:08x}) gpu={:e} (0x{:08x}) cpu={:e} (0x{:08x}) bitdist={}",
            fixed[i],
            fixed[i].to_bits(),
            g[i],
            g[i].to_bits(),
            c[i],
            c[i].to_bits(),
            ulps(g[i], c[i])
        );
    }

    // ---- 3. Where does tanh stop returning zero? Powers of two. ----
    let mut p: Vec<f32> = Vec::new();
    for k in 0..=126u32 {
        let v = f32::from_bits(((127 - k) as u32) << 23); // 2^-k, normal
        p.push(v);
        p.push(-v);
    }
    let pshape = Shape::new(&[p.len() as u32]).unwrap();
    let pg = ctx.execute_tanh(&p, p.len(), &[&pshape]).expect("tanh dispatch");
    let pc = cpu_ref(&p);
    eprintln!("--- harness tanh door, x = ±2^-k: lines where gpu differs from cpu by > 2 ---");
    for (i, &x) in p.iter().enumerate() {
        let d = ulps(pg[i], pc[i]);
        if d > 2 {
            eprintln!(
                "x={:e} (2^{}) gpu={:e} (0x{:08x}) cpu={:e} (0x{:08x}) bitdist={d}",
                x,
                x.abs().log2().round() as i32,
                pg[i],
                pg[i].to_bits(),
                pc[i],
                pc[i].to_bits()
            );
        }
    }

    // ---- 4. gelu_tanh door on the suite test's fixed inputs. ----
    let gfixed: Vec<f32> = vec![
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
    let gshape = Shape::new(&[gfixed.len() as u32]).unwrap();
    let gg = ctx
        .execute_gelu_tanh(&gfixed, gfixed.len(), &[&gshape])
        .expect("gelu dispatch");
    let glayout = TensorLayout::row_major(Dtype::F32, gshape).unwrap();
    let mut gc = vec![0.0f32; gfixed.len()];
    GeluTanh::execute(
        View {
            layout: &glayout,
            data: &gfixed,
        },
        &mut gc,
    )
    .expect("cpu gelu");
    eprintln!("--- harness gelu_tanh door, fixed inputs (all) ---");
    for i in 0..gfixed.len() {
        let (a, b) = (gg[i], gc[i]);
        let rel = (a - b).abs() / a.abs().max(b.abs()).max(1e-6);
        eprintln!(
            "x={:e} gpu={:e} (0x{:08x}) cpu={:e} (0x{:08x}) |gpu-cpu|={:e} test-rel={rel:.3e} true-rel={}",
            gfixed[i],
            a,
            a.to_bits(),
            b,
            b.to_bits(),
            (a - b).abs(),
            if b == 0.0 { f64::NAN } else { ((a as f64 - b as f64) / b as f64).abs() }
        );
    }

    // ---- 5. tanh at large |x|: where does the NaN start? ----
    let big: Vec<f32> = vec![
        16.0, 20.0, 30.0, 40.0, 44.0, 44.3, 44.35, 44.36, 44.37, 44.4, 44.5, 45.0, 50.0, 64.0,
        88.0, 100.0, 1000.0, 1.0e6, f32::MAX, -44.37, -44.4, -45.0, -88.0, -100.0, -1.0e6,
        -f32::MAX,
    ];
    let big_shape = Shape::new(&[big.len() as u32]).unwrap();
    let bg = ctx.execute_tanh(&big, big.len(), &[&big_shape]).expect("tanh dispatch");
    let bc = cpu_ref(&big);
    eprintln!("--- harness tanh door, large |x| ---");
    for i in 0..big.len() {
        eprintln!(
            "x={:e} gpu={:e} (0x{:08x}) cpu={:e} (0x{:08x})",
            big[i],
            bg[i],
            bg[i].to_bits(),
            bc[i],
            bc[i].to_bits()
        );
    }

    // ---- 6. gelu_tanh at large |x| (its kernel calls the builtin tanh
    // on 0.7978846*(x + 0.044715*x^3)). ----
    let gbig: Vec<f32> = vec![
        10.0, 10.1, 10.15, 10.16, 10.17, 10.2, 10.5, 11.0, 12.0, 20.0, 100.0, -10.2, -12.0, -100.0,
    ];
    let gbig_shape = Shape::new(&[gbig.len() as u32]).unwrap();
    let gbg = ctx
        .execute_gelu_tanh(&gbig, gbig.len(), &[&gbig_shape])
        .expect("gelu dispatch");
    let gbig_layout = TensorLayout::row_major(Dtype::F32, gbig_shape).unwrap();
    let mut gbc = vec![0.0f32; gbig.len()];
    GeluTanh::execute(
        View {
            layout: &gbig_layout,
            data: &gbig,
        },
        &mut gbc,
    )
    .expect("cpu gelu");
    eprintln!("--- harness gelu_tanh door, large |x| ---");
    for i in 0..gbig.len() {
        eprintln!(
            "x={:e} gpu={:e} (0x{:08x}) cpu={:e} (0x{:08x})",
            gbig[i],
            gbg[i],
            gbg[i].to_bits(),
            gbc[i],
            gbc[i].to_bits()
        );
    }
}
```
