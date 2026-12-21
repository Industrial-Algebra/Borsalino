# Metal Tensor Remediation — Final Verification Record

- **Date:** 2026-12-18 (UTC; measured 2026-12-17 21:20–21:25 EST)
- **Machine:** `hantaro` (Apple M5 Max, `Darwin 27.0.0 arm64`)
- **Toolchain:** `rustc 1.102.0-nightly (781473635 2026-12-17)`
- **`develop` HEAD under test:** `d19dca5` (`Merge pull request #90 from Industrial-Algebra/ci/metal-tensor-gpu-gate`) — contains every remediation PR: #85 (the original record), #86 (Finding 1), #87 + #88 (Finding 3), #89 (Finding 2), #90 (the CI gate)
- **Predecessor record:** `docs/verif/2026-12-12-metal-tensor-verification.md` — verdict then: **HOLD RELEASE TRAIN**
- **Verdict now:** **all three findings that caused the hold are FIXED and verified by passing re-runs at this HEAD.** One seam stays open by operator decision (the `gelu_tanh` residual, §5) — recorded for the `borsalino-tensor` owners, excluded by name in CI. The release-train decision itself belongs to the operator; this record establishes that the hold's stated causes are cleared.

---

## 1. Gate Matrix Results

All GPU suites were run sequentially on Hantaro with `BORSALINO_TENSOR_REQUIRE_GPU=1` and `CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`, at `d19dca5`. No tensor GPU test was skipped or filtered for this record; the one failure below is the recorded residual (§5). The root Metal run ignores 5 doctests (the `+5 doc` column).

| Suite | Command | Passed | Failed | Ignored | Duration |
|---|---|---:|---:|---:|---:|
| `gpu_l0` | `cargo test -p borsalino-tensor --features gpu --test gpu_l0 -- --nocapture` | 11 | 0 | 0 | 0.05s |
| `gpu_l1` | `cargo test -p borsalino-tensor --features gpu --test gpu_l1 -- --nocapture` | 18 | 0 | 0 | 0.37s |
| `gpu_l2` | `cargo test -p borsalino-tensor --features gpu --test gpu_l2 -- --nocapture` | 12 | 0 | 0 | 0.11s |
| `gpu_l3` | `cargo test -p borsalino-tensor --features gpu --test gpu_l3 -- --nocapture` | 12 | 1 | 0 | 0.25s |
| `gpu_typed` | `cargo test -p borsalino-tensor --features gpu --test gpu_typed -- --nocapture` | 39 | 0 | 0 | 0.24s |
| `gpu_golden` | `cargo test -p borsalino-tensor --features gpu --test gpu_golden -- --nocapture` | 3 | 0 | 0 | 5.50s |
| `gpu_perf` | `cargo test -p borsalino-tensor --features gpu --test gpu_perf -- --nocapture` | 2 | 0 | 0 | 0.85s |
| **Tensor GPU total** | | **97** | **1** | **0** | |
| CPU door (`borsalino-tensor`) | `cargo test -p borsalino-tensor` | 194 (+3 doctests) | 0 | 0 | ~5s |
| Root Metal (`borsalino`) | `BORSALINO_REQUIRE_METAL=1 cargo test --features metal` | 62 (+2 doctests) | 0 | 0 (+5 doc) | 0.22s |

The single failure is `gpu_gelu_tanh_matches_cpu_within_measured_seams` (`gpu_l3`), the recorded residual. Baseline for comparison (`2026-12-12`): tensor GPU **59/37** with two ~78 s hangs; every suite now finishes in seconds. Progression across the program: **59/37 → 88/8 (#86) → 93/3 (+#87) → 95/1 (+#89)**; the two additional passes here are `gpu_perf`'s two tests, which the baseline ran separately and vacuously (§6).

CI on `develop` after #90 is green, including the new `Run tensor GPU suites (metal)` step (CI run 2026-12-18T02:21:15Z). The CI step excludes the one residual test by name; this record runs it.

## 2. Seam Table

Every row now has a Metal measurement — no row is blocked. The matrix and seam lines were measured at `d19dca5`; the `gelu_tanh` sweep tally is from #87's probe (build `8510c42`, source-identical to its converged code). 5080 values are historical: quoted from the predecessor record, except the golden row, which is recorded in `borsalino-tensor/tests/gpu_golden.rs:97-99`. Bounds are the tests' own assertions, unchanged throughout the program (no bound was widened).

| Seam | 5080 observed | Bound (asserted) | Metal observed at `d19dca5` | Status |
|---|---|---|---|---|
| `tanh` | 1 ulp | 2 ulp (`gpu_l3.rs:245`) | **2 ulp** (220 samples) | PASS (was EXCEEDED, Finding 3) |
| `exp` | ≤2 normal / 30 worst @ x=88 | 32 ulp (`gpu_l3.rs:244`) | **1 ulp** (220 samples) | PASS |
| `1/sqrt` (incl. eps-scale) | 2 ulp | 2 ulp (`gpu_l3.rs:237,246`) | **1 ulp** (220 samples); **0 ulp** over the 36 epsilon-scale args down to `1e-12` | PASS |
| `softmax` | 48 ulp | 64 ulp | **2 ulp** | PASS (was BLOCKED, Finding 1) |
| `gelu_tanh` | 2.163e-6 rel | 1e-4 rel (`gpu_l3.rs:370-371`) | **2.980e-1 rel** at `x = -5` (`-0.0` vs `-2.9802322e-7`); 29 of 515 sweep samples exceed the bound (sweep tally from #87's probe, §5) | **OPEN — recorded residual (§5)** |
| `layer_norm` | 5.5e-3 rel | 1e-2 rel (`gpu_l3.rs:492-493`) | **2.521e-7 rel** (eps 1e-5); **1.946e-7 rel** (eps 1e-12) | PASS (was BLOCKED, Finding 1) |
| composed attention (typed door) | 7.1e-7 rel | 1e-5 | **7.004e-7 rel** | PASS (was BLOCKED, Finding 1) |
| fused attention (typed door / harness) | 1.28e-6 rel | 1e-5 | **7.004e-7 rel** (typed door); **1.435e-6 rel** (harness, `gpu_l3`) | PASS (was BLOCKED, Finding 1) |
| golden path (MiniLM layer 0) | 5.155e-7 vector-rel | 1e-5 | **5.363e-7 rel** (GPU vs numpy fixture, 29 cases); **2.815e-7 rel** (GPU vs CPU twin) | PASS (was 1/2, Finding 1 + fast math) |

Raw measurement lines (`gpu_l3`, `gpu_typed`, `gpu_golden`, `--nocapture`):

```text
probe: exp max 1 ulp, tanh max 2 ulp, 1/sqrt max 1 ulp over 220 samples
probe: 1/sqrt epsilon-scale domain (36 args, min 1e-12): max 0 ulp
layer_norm (eps 0.00001): observed max 2.521e-7 relative
layer_norm (eps 0.000000000001): observed max 1.946e-7 relative
harness fused attention vs CPU reference: max relative 1.435e-6
softmax: observed max 2 ulp
gelu_tanh[12]: input -5 gpu -0 vs cpu -0.00000029802322 (2.980e-1 relative)
fused attention vs CPU reference: max relative 7.004e-7
typed attention vs CPU reference: max relative 7.004e-7
golden gpu vs fixture: 29 cases, worst rel 5.363e-7
golden gpu vs cpu twin: 29 cases, worst rel 2.815e-7
```

## 3. Fused-vs-Composed Bit-Exactness Verdict

**VERIFIED — no longer vacuous.** `typed_attention_fused_is_bit_exact_with_composed` (`gpu_typed`) passes at `d19dca5` on real, non-zero data. In the predecessor record this test passed vacuously because Finding 1 zeroed every `params` buffer; Finding 1's fix (#86) is what makes the pass meaningful. `gpu_perf`'s two tests (which include their own bit-exactness assertions) also pass (§6).

## 4. The Three Findings, Resolved

| Finding | Fix | Verification at this HEAD |
|---|---|---|
| **1 — MSL fixup erased binding element types** (`array<u32>` read as `float*`) | PR **#86**: `naga_msl_fixup` carries naga's own `typedef <T> type_N[1];` element type into the pointer rewrite; pure `translate_wgsl` extraction with golden tests; MSL cache key versioned | `u32_storage_binding_keeps_its_element_type` and the golden translation tests pass; the previously blocked seams (softmax, layer_norm, attention, golden) are all measured and within bounds |
| **3 — fast-math `NaN` and accuracy loss** | PR **#87** (carried onto `develop` by **#88**): every Metal library compiles with `MTLCompileOptions fastMathEnabled = NO` at both compile sites (operator decision: precise math for every Borsalino Metal pipeline) | `tanh` 2 ulp, finite everywhere in the sweep; `exp` 1 ulp; `softmax` 2 ulp; `layer_norm` 2.521e-7; fused attention 1.435e-6. The three failures PR #86 left unattributed were all fast math |
| **2 — `arrayLength` underflow on empty bindings** | PR **#89**: naga's count `1 + (_buffer_sizes.sizeN - O - S) / T` is guarded as `((_buffer_sizes.sizeN < (O + S)) ? 0u : 1 + …)`, token-boundary safe; cache version 2 → 3 | `gpu_sum_of_empty_input_is_zero` and `typed_empty_contracts_match_harness_dispatched_results` pass; the ~78 s hangs are gone (all suites < 6 s) |

**Cache invalidation.** `MSL_CACHE_FORMAT_VERSION` is now **3**, folded into `msl_cache_key`. MSL cached on Hantaro before the fixes (36 files at the time of the original record) is unreachable: version-1 (unversioned) and version-2 entries are misses by construction, pinned by `pre_version_cache_key_is_a_miss` and `version_2_cache_key_is_a_miss`. Cache hits are observable by test (`cached_msl_hit_serves_the_cached_text`, `cached_msl_round_trip_serves_the_written_body`), and both compile paths use identical compile options.

**Review history.** Each fix PR went through the `ia-moment` loop to CONVERGED on the PR thread: #86 (1 round), #87 (3 rounds), #88 (1 round + a fresh round whose two findings were remediated on #89), #89 (3 rounds), #90 (1 round). Dispositions and loop summaries are on each PR.

## 5. The One Open Seam: `gelu_tanh` on Metal (recorded, not fixed)

This is the only remaining unfiltered failure, and the failing TEST predates the fixes — but the failure profile is not unchanged. **Measured by PR #91's reviewer, running the same 515-input probe on the pre-fix `dc10b2d` and on `d19dca5`:** precise math changes which points fail — 32 violators before, 29 after (11 newly exceed the bound, 14 cease to) — and increases the worst discrepancy against the CPU **on the test's ruler** `|g-c| / max(|g|,|c|,1e-6)` (the floor is active at both maxima) from `1.533e-1` to `2.980e-1`. On the ordinary, unfloored relative error `|g-c|/|c|` the peak was `1.0` on BOTH revisions — the GPU returning `-0.0` against a tiny nonzero CPU value (sample 452 before, sample 12 after). At index 308 (`x = -5.018979`) GPU and CPU originally agreed exactly (error 0); now the GPU returns `-0.0` against the same CPU value (error `1.496e-1`). So the accurate statement is a trade-off: the fast-math `NaN` cases are fixed, while the near-saturation cancellation discrepancies shift and, at the worst point, grow. It remains a recorded residual, not a candidate for bound-widening in this program.

**Measured** (PR #87's final probe, build `8510c42`; the seam test's own 515-sample sweep and ruler):

- 29 of 515 samples exceed the `1e-4` ruler, all negative `x ∈ [-5.145, -3.432]` (Metal-evaluated `|arg| ∈ [4.181, 8.965]`); max relative error `2.980e-1`; the other 486 samples max `8.280e-5`. Nine violators return `-0.0` (exact saturation); the other twenty have non-zero outputs with ruler values `1.278e-4` to `1.465e-1`.
- Metal's precise `tanh` differs from macOS libm's by one or two binary32 spacings at the Metal-evaluated argument of every violator: `+1` toward `±1` in 21 cases, `+2` in 1 (`x = -5`), `-1` toward `0` in 7. Metal returns exactly `1.0` from `arg = 8.317766`; libm only from `9.010914`.
- **Inferred** (from the measurements and `GELU_TANH`'s formula): the kernel multiplies by `1 + tanh(arg)`, so near `-1` the *relative output error* divides each spacing by the small `1 + tanh(arg)` (subject to the ruler's `1e-6` floor) — the cancellation amplifies a 1–2 spacing difference past the bound.
- Metal evaluates the argument expression fma-contracted (echo kernel matches `x + 0.044715 * c` as one fma on all 513 non-subnormal-argument sweep inputs); equivalence to the kernel's internal register is inferred, not read.
- **Calculated, not measured:** the one-spacing crossover is `atanh(1 - 2^-24/1e-4) ≈ 4.0590` (two-spacing: `≈ 3.7123`) — a sensitivity estimate, not a measured cutoff; the smallest MEASURED violating `|arg|` is `4.181389`. Against double-precision `math.tanh` rounded to binary32, libm is the correctly rounded result on all 29 arguments; Metal is 1–2 spacings off. The 5080's behavior at these arguments is not established; there the test agrees with the CPU reference to `2.163e-6`.

**Disposition (operator decisions).** 2026-12-13: recorded for the `borsalino-tensor` owners — a per-backend ruler for negative inputs with `|arg| ≳ 4.1`, or a cancellation-free formula such as `x / (1 + exp(-2·arg))`; no bound widened, no polyfill. 2026-12-17: the CI gate (#90) excludes this one test **by name**, with a workflow comment pointing to the record — a tracked exclusion while the seam stays open, distinct from the unfiltered result recorded here.

## 6. Informational Perf Notes — the Real Metal Crossover Table

Not a release-train gate. In the predecessor record every Metal attention timing was invalid (Finding 1 zeroed `params`, so fused looked flat and always won). The table below is the valid re-recording requested there: `gpu_perf`, min-of-5 after 2 warm-ups, at `d19dca5`.

`fused_vs_composed_crossover_sweep` (13 shapes):

| Shape (B,H,S,D) | Composed | Fused | Ratio (composed/fused) |
|---|---:|---:|---:|
| 1,4,16,64 | 1.164291ms | 479.291µs | 2.43x |
| 1,4,32,64 | 911.875µs | 759.5µs | 1.20x |
| 1,4,64,64 | 954.833µs | 1.4315ms | 0.67x |
| 1,4,128,64 | 984.167µs | 2.650625ms | 0.37x |
| 1,4,256,64 | 1.145666ms | 5.141541ms | 0.22x |
| 1,4,512,64 | 1.813667ms | 9.990125ms | 0.18x |
| 2,4,128,64 | 1.062042ms | 2.629083ms | 0.40x |
| 4,4,128,64 | 1.129833ms | 2.612584ms | 0.43x |
| 1,12,128,64 | 1.107167ms | 2.650791ms | 0.42x |
| 1,12,512,64 | 3.28225ms | 10.062417ms | 0.33x |
| 1,4,128,32 | 985.542µs | 1.432667ms | 0.69x |
| 1,4,128,16 | 954.916µs | 821.292µs | 1.16x |
| 1,4,512,32 | 1.558417ms | 5.15475ms | 0.30x |

`fused_attention_regression_gates` (4 gated shapes, all passing): [1,4,16,64] 915.333µs vs 442.833µs (2.07x); [1,4,32,64] 885.708µs vs 792.125µs (1.12x); [1,4,128,16] 967.25µs vs 858.083µs (1.13x); [1,12,512,64] 3.296916ms vs 10.041666ms (0.33x).

`gpu_l3` single-shot perf smoke (informational only): B=2 H=4 S=128 D=64 composed 1.265541ms, fused 3.309792ms (0.38x); B=1 H=12 S=512 D=64 composed 3.316958ms, fused 10.157042ms (0.33x).

**Reading.** On Metal the fused kernel wins only at the smallest shapes (S=16/32 at D=64, and S=128 at D=16); composed wins from S≈64 at D=64 and grows to ~5.5x at S=512. This is a real workload measurement replacing the vacuous baseline, and it is a **performance** observation, not a correctness one (fused is bit-exact with composed, §3). It is a candidate follow-up for the fused attention kernel on Metal; whether it changes any release decision is the operator's call.

## 7. Follow-Ups Recorded During the Program (none blocking)

- **`gelu_tanh` residual** — §5; `borsalino-tensor` owners, with the named CI exclusion until then.
- **Fused-attention Metal performance** — §6; the fused kernel loses to composed at larger shapes on Metal.
- **Struct-with-trailing-runtime-array bindings do not compile on Metal** (pre-existing on `develop`, found by #89's review): the alias removal in `naga_msl_fixup` drops a typedef the struct still references. PR C's struct-tail golden fixture is translation-only. No tensor kernel uses that shape today.
- **`fix_device_line` declarator matching** (recorded at #86): inherited parser edge cases, unreachable from naga 27's one-declarator-per-line output.
- **Translation tests are macOS-only** (recorded at #86): `mod metal` is `cfg(all(feature = "metal", target_os = "macos"))`, so the pure translation tests run only where Metal builds.

---

*Program: `docs/plans/2026-12-13-metal-tensor-remediation-design.md`. The gate matrix, the raw seam lines, and the timings in this record were measured at `d19dca5` on Hantaro (commands given with each table). The `gelu_tanh` sweep figures are from #87's probe at `8510c42`, and the pre/post comparison in §5 was measured by PR #91's reviewer on `dc10b2d` and `d19dca5`. 5080 figures are historical, sourced as noted in §2. The `ia-moment` review loops and their dispositions live on PRs #85–#91.*
