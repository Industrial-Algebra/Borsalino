# Metal Verification Report — `borsalino-tensor` (Pre-Release-Train Gate)

- **Date:** 2026-12-12
- **Machine:** `hantaro` (Apple Silicon ARM64, `Darwin 27.0.0`, `RELEASE_ARM64_T6050`)
- **`develop` HEAD:** `dc10b2d` (`Merge pull request #83 from Industrial-Algebra/feat/tensor-t4a-golden-embedding`)
- **PR #84 (`feat/tensor-t4b-perf-gates`) HEAD:** `12a7c40` (open, converged at r3; `gpu_perf` also run on Metal from a detached worktree — see §1 and §5)
- **Verdict:** **HOLD RELEASE TRAIN** — 1 seam exceedance (`tanh` / `gelu_tanh`, including `tanh(x) = NaN` for `x ≥ 44.37` and `gelu_tanh(x) = NaN` for `x ≥ 10.1`; suspected fast-math, unverified) + 2 backend findings diagnosed from emitted MSL and source. No fix has been applied, so no finding is confirmed by a passing re-run.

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
| `tanh` | 1 ulp | 2 ulp (`gpu_l3.rs:245`) | **2,376,221,280** raw bit distance (`x = -1e-30` → `+0.0`); **NaN** for `x ≥ 44.37` (incl. `x = 88`); **0.0** for `x ∈ [44.0, 44.36]` and `|x| ≤ 2^-25`; up to 2.7×10⁶ bit-dist at `±1e-7` | **EXCEEDED (Finding 3)** |
| `exp` | ≤2 normal / 30 worst @ x=88 | 32 ulp (`gpu_l3.rs:244`) | **30 ulp** (over 220 samples) | PASS |
| `1/sqrt` (incl. eps-scale) | 2 ulp | 2 ulp (`gpu_l3.rs:237,246`) | **1 ulp** (full 220 samples + 36 eps-scale down to `1e-12`) | PASS |
| `softmax` | 48 ulp | 64 ulp | *blocked* (`gpu 0.0` vs `cpu 0.18803786`) | **BLOCKED (Finding 1)** |
| `gelu_tanh` | 2.163e-6 rel | 1e-4 rel (`gpu_l3.rs:369`) | **1.490e-1 rel** at `x = -5` (`-1.4901161e-7` vs `-2.9802322e-7`; true rel `0.5`); **NaN** for `x ≥ 10.1` | **EXCEEDED (Finding 3)** |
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
  - **Finite-input `NaN` (not merely a tolerance widening):** `metal::tanh(x)` returns `NaN` (`0x7fc00000`) for positive `x ≥ 44.37` (tested at `44.37, 44.4, 44.5, 45, 50, 64, 88, 100, 1000, 1e6, f32::MAX`) and `0.0` for `x ∈ [44.0, 44.36]` (exact is `1.0`). Negative large inputs (`-44.37` through `-f32::MAX`) return `-1.0` accurately.
  - **`gelu_tanh` inherits the `NaN`:** `gelu_tanh(x)` calls `tanh(0.7978846*(x + 0.044715*x^3))`, whose argument crosses `44.37` near `x ≈ 10.09`, so `gelu_tanh(x)` returns `NaN` for `x ≥ 10.1` (`10.0` returns `10.0`; `10.1, 10.15, 10.2, 11, 12, 20, 100` all return `NaN`).
  - **Small-`|x|` accuracy & flush:** `metal::tanh(x)` flushes to `+0.0` for all `|x| ≤ 2^-25` (including normal inputs down to `f32::MIN_POSITIVE`; `-1e-30` vs `+0.0` is what produces the raw `2,376,221,280` bit distance because `ulps` in `gpu_l3.rs:43` diffs `u32` bits across the sign bit). Between `2^-22` and `2^-4`, errors reach `2.70×10^6` bit distance at `±1e-7` (`gpu = ±1.19209e-7`, `|gpu - cpu| = 1.92e-8`) and `26–47` ulp at `|x| ≈ 0.01`.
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
- `fused_vs_composed_crossover_sweep` (13 shapes): composed `862µs–1.766ms`, fused `135µs–188µs`, ratio `5.41x–9.38x` (fused flat in S and D — the fingerprint of a zeroed loop bound under Finding 1).

**Action after Finding 1 lands:** re-run the full gate matrix *including* `gpu_perf` (post-#84 merge) on Hantaro to verify real fused-vs-composed bit-exactness, real Metal seams (`softmax`, `layer_norm`, composed/fused attention), and a valid min-of-N Metal crossover table.

---

## Appendix A — Per-sample `tanh` / `gelu_tanh` diagnostic probe

To reproduce the per-sample observations in §2 and §4 (Finding 3) on Hantaro, run the following as a temporary integration test (`borsalino-tensor/tests/zz_probe_metal_tanh.rs`, deleted after the run) with `BORSALINO_TENSOR_REQUIRE_GPU=1 cargo test -p borsalino-tensor --features gpu --test zz_probe_metal_tanh -- --nocapture`:

- **Section 1** dispatches `gpu_l3.rs`'s exact `PROBE` WGSL on its 220-element `xs` stream and prints every normal sample with `ulps(gpu, cpu) > 2`. Observed on `hantaro`: 10 of 219 normal samples exceed 2 ulp (`±MIN_POSITIVE`, `±1e-30`, `±1e-7`, `88.0`, `-9.236e-3`, `-6.756e-3`, `1.192e-2`).
- **Section 2** dispatches `TensorGpu::execute_tanh` on `[0, ±MIN_POSITIVE, ±1e-30, ±0.5, ±1, ±10, ±88]`. Observed: `88.0 -> NaN (0x7fc00000)`; `±MIN_POSITIVE` and `±1e-30 -> +0.0`.
- **Section 3** dispatches `TensorGpu::execute_tanh` on `±2^-k` for `k = 0..=126`. Observed: `bitdist > 2` for `k = 4..=22` and `+0.0` for all `k = 25..=126`.
- **Section 4** dispatches `TensorGpu::execute_gelu_tanh` on `gpu_l3.rs`'s fixed inputs. Observed: `x = -5 -> gpu -1.4901161e-7 (0xb4200000)` vs `cpu -2.9802322e-7 (0xb4a00000)`.
- **Section 5** dispatches `TensorGpu::execute_tanh` on large `|x|`. Observed: `40 -> 1.0`; `44.0, 44.3, 44.35, 44.36 -> 0.0`; `44.37, 44.4, 44.5, 45, 50, 64, 88, 100, 1000, 1e6, f32::MAX -> NaN`; `-44.37..-f32::MAX -> -1.0`.
- **Section 6** dispatches `TensorGpu::execute_gelu_tanh` on large `|x|`. Observed: `10.0 -> 10.0`; `10.1, 10.15, 10.16, 10.17, 10.2, 10.5, 11, 12, 20, 100 -> NaN`; `-10.2, -12, -100 -> -0.0`.
