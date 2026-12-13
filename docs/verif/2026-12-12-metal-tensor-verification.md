# Metal Verification Report — `borsalino-tensor` (Pre-Release-Train Gate)

- **Date:** 2026-12-12
- **Machine:** `hantaro` (Apple Silicon ARM64, `Darwin 27.0.0`, `RELEASE_ARM64_T6050`)
- **`develop` HEAD:** `dc10b2d` (`Merge pull request #83 from Industrial-Algebra/feat/tensor-t4a-golden-embedding`)
- **Verdict:** **HOLD RELEASE TRAIN** — 1 seam exceedance (`tanh` / `gelu_tanh`; suspected fast-math, unverified) + 2 backend findings diagnosed from emitted MSL and source. No fix has been applied, so no finding is confirmed by a passing re-run.

---

## 1. Gate Matrix Results

All GPU suites were run sequentially with `BORSALINO_TENSOR_REQUIRE_GPU=1` and `CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`.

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

---

## 2. Seam Table

Per the seam discipline (§3 of the handoff), no bounds were widened and no tests were skipped.

| Seam | 5080 observed | 5080 bound (asserted) | Metal observed | Status |
|---|---|---|---|---|
| `tanh` | 1 ulp | (class-A measured) | **2,376,221,280 ulp** (`MIN_POSITIVE` → `0.0`; fast-math divergence) | **EXCEEDED (Finding 3)** |
| `exp` | ≤2 normal / 30 worst @ x=88 | 32 | **30 ulp** (over 220 samples) | PASS |
| `1/sqrt` (incl. eps-scale) | 2 ulp | (measured) | **1 ulp** (full 220 samples + 36 eps-scale down to `1e-12`) | PASS |
| `softmax` | 48 ulp | 64 | *blocked* (`gpu 0.0` vs `cpu 0.18803786`) | **BLOCKED (Finding 1)** |
| `gelu_tanh` | 2.163e-6 rel | (measured) | **1.490e-1 rel** at `input = -5` (`-1.4901161e-7` vs `-2.9802322e-7`) | **EXCEEDED (Finding 3)** |
| `layer_norm` | 5.5e-3 rel | (measured) | *blocked* (`gpu 0.0` vs `cpu 0.19418928`, rel `1.000e0`) | **BLOCKED (Finding 1)** |
| composed attention | 7.1e-7 rel | 1e-5 | *blocked* (rel `1.000e0`) | **BLOCKED (Finding 1)** |
| fused attention | 1.28e-6 rel | 1e-5 | *blocked* (rel `1.000e0`) | **BLOCKED (Finding 1)** |

---

## 3. Fused-vs-Composed Bit-Exactness Verdict

**UNVERIFIED / BLOCKED BY FINDING 1.**

`typed_attention_fused_is_bit_exact_with_composed` passed **vacuously**: both the composed and fused attention paths produced all-zero outputs because `params` buffers read as `0u` under Finding 1. Re-verify after Finding 1 is fixed.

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

### Finding 3 (Seam / Fast-Math): `metal::tanh` & `gelu_tanh` exceed measured bounds

- **Likely cause (not verified by experiment):** `src/metal.rs:1277` compiles with `newLibraryWithSource:options:error:` and `options: nil`, which is Metal's default `fastMathEnabled = YES`. Confirm by re-running with fast-math disabled.
- **Observed:**
  - `gpu_transcendental_seam_distances`: `tanh` max **2,376,221,280 ulp** (vs 5080's 1 ulp).
  - `gpu_tanh_matches_cpu_within_measured_seams`: `tanh[1]: gpu 0 (0x00000000) vs cpu 1.1754944e-38 (0x00800000)` (`f32::MIN_POSITIVE` flushes to `0.0`).
  - `gpu_gelu_tanh_matches_cpu_within_measured_seams`: `gelu_tanh[12]: input -5 gpu -1.4901161e-7 vs cpu -2.9802322e-7 (1.490e-1 relative)` (vs 5080's `2.163e-6`).
- **Note:** `exp` (30 ulp) and `1/sqrt` (1 ulp) both pass within the 5080 bounds.

### WGSL→MSL Portability Checklist (§4 of handoff)

- `fn tanh` shadowing builtin: compiled and ran without naga/MSL rejection.
- Entry point naming (MSL `main` reservation): inert for tensor kernels (all named); root `metal::tests::main_entry_point_compiles_and_runs` passed.
- Module-scope helper fns reading storage bindings (`fused_score` in `FUSED_ATTENTION`): compiled to MSL and dispatched without compile/pipeline error (runtime correctness blocked by Finding 1).
- Workgroup 256 & storage buffer count: no Metal limits hit.

---

## 5. Informational Perf Notes

*(Not a release-train gate; note that both composed and fused paths ran with zeroed `params` due to Finding 1, so these timings are not yet valid workload measurements.)*

- `perf smoke B=2 H=4 S=128 D=64`: composed `1.125ms`, fused `176.834µs`, ratio `6.36x`
- `perf smoke B=1 H=12 S=512 D=64`: composed `2.020ms`, fused `450.042µs`, ratio `4.49x`
