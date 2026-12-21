# Metal Remediation Design — borsalino-tensor Release-Train Findings

**Date:** 2026-12-13
**Status:** design, pending operator validation
**Input:** `docs/verif/2026-12-12-metal-tensor-verification.md` (PR #85, merged
at `develop` `b5c2612`) — verdict **HOLD RELEASE TRAIN** on three findings in
the Borsalino core Metal backend (`src/metal.rs`). The Vulkan session concurs.

## 1. Decisions already taken

- **Structure (operator):** three sequential `fix/*` PRs — Finding 1, then
  Finding 3, then Finding 2 — each with its own TDD cycle, `ia-moment`
  review loop and full Metal matrix re-run, followed by a `verif/*` PR
  recording the final gate. The operator merges every PR (gitflow Rule 4).
- **CI (operator):** once the fixes are green, the `borsalino-tensor` GPU
  suites become a required check on the macOS self-hosted job.

## 2. Root causes, as far as evidence establishes them

| # | Finding | Evidence status |
|---|---|---|
| F1 | `naga_msl_fixup` erases the element type of every bare runtime-sized array binding: it drops naga's `typedef <T> type_N[1];` lines and rewrites `device type_N const& x` to `device const float* x` (mutable: `device float* x`). An `array<u32>` `params` buffer is therefore read as `float` and converted, so small integers (denormal `f32` bit patterns) become `0u`. | Diagnosed from emitted MSL and source. 32 of the 37 suite failures attributed by subtraction, **not** confirmed by a fixing re-run. |
| F2 | naga's MSL lowering of `arrayLength` is `1 + (_buffer_sizes.sizeN - O - S) / T`. Its own source comment: *"It will fail if there are zero elements in the array, but the WebGPU validating-shader-binding rules … prevent that."* Borsalino's Metal dispatch does no such validation, so a 0-byte binding underflows to `2^30` elements. | Root cause confirmed in naga 27.0.3 `src/back/msl/writer.rs` (`write_runtime_size` and the two `"1 + "` call sites). Not confirmed by a fixing re-run. |
| F3 | `metal::tanh(x)` returns `NaN` at every tested `x ≥ 44.37`, `0.0` on `x ∈ {44.0 … 44.36}`, and `+0.0` (sign lost) for all 204 tested `|x| ≤ 2^-25`; `gelu_tanh` inherits the `NaN` for `x ≥ 10.1`. Both `newLibraryWithSource:options:error:` call sites (`compile`, `compile_msl`) pass `options: nil`, i.e. Metal's default `fastMathEnabled = YES`. | **Hypothesis only.** Fast math has not been isolated by experiment. |

Supporting facts established during this investigation:

- `naga_msl_fixup` was introduced in `1d63365` (2026-06-03, the M3 SIGSEGV
  hunt) alongside the fixes that actually resolved the crash (objc/string
  handling, the pipeline-descriptor API, zero-length buffer allocation).
  Its doc comment attributes the rewrite to a Metal 3 pipeline-creation
  crash on naga's reference-to-array syntax; no reproduction is recorded.
  The function has **no unit tests**.
- The on-disk MSL cache (`~/.cache/borsalino/<entry>_<fnv1a(wgsl)>.msl`)
  stores **post-fixup** MSL and is keyed by the WGSL source alone. `compile`
  writes it; `compile_cached` reads it. A change to the fixup (or to compile
  options) that does not change the key leaves stale, broken MSL served
  forever to `compile_cached` users. The `borsalino-tensor` harness calls
  `compile` directly and so only *writes* the cache.
- `ci.yml`'s macOS job runs `cargo test --features metal` only (root
  package). The `borsalino-tensor` GPU suites (96 tests) have never executed
  in CI on Metal.

## 3. Program

| PR | Branch | Fixes | Depends on |
|---|---|---|---|
| A | `fix/metal-msl-fixup-element-type` | F1 + cache-key versioning + pure translation helper | — |
| B | `fix/metal-precise-math` | F3 (after the root-cause experiment) | A |
| C | `fix/metal-array-length-empty` | F2 | A, B |
| D | `ci/metal-tensor-gate` | tensor GPU suites in the macOS job | C |
| E | `verif/metal-tensor-remediation` | final gate record | D |

F1 goes first because it unblocks the most (32 attributed failures and every
seam that is currently *blocked*), and its regression test is a pure function.
F3 follows because its fix cannot be designed until the one-variable
experiment has run. F2 goes last because it needs the most design (an
emitted-code guard) and its failing tests hang for ~78 s each until fixed.

Every PR lands on `develop` through review; nothing is pushed to a protected
branch.

## 4. PR A — Finding 1: stop erasing binding element types

**Change.** Repair the rewrite: collect naga's `typedef <T> type_N[1];`
lines into an alias → element-type map and emit `device const <T>* name` /
`device <T>* name`, instead of hardcoding `float`. An alias with no
recorded typedef is left exactly as naga emitted it — never guessed.
Nothing else in the fixup changes (`metal::uint3` → `uint3` and
empty-struct removal stay).

**Why repair rather than delete the rewrite.** The fixup's doc comment
says naga's reference-to-array form crashed pipeline creation on Metal 3.
No reproduction is recorded, and wgpu ships that exact form to Metal on
every Mac — but the toolchain matrix cannot be tested from here, and
removing a workaround is a second change. The repair fixes the bug with
the smallest behaviour change. Retiring the rewrite is a possible later
simplification, out of scope.

**Testability extraction.** Move the WGSL→MSL steps of `compile` (parse,
validate, binding map, `msl::write_string`, emitted-name lookup,
`sizes_buffer_bindings`, fixup) into one pure function returning
`{ msl, sizes_bindings, emitted_entry }`. `compile` calls it. This is
behavior-preserving and lets PR A and PR C unit-test the *real*
translation pipeline on CPU, without a device. (`mod metal` is gated on
`target_os = "macos"`, so these tests compile and run only on macOS
today: the self-hosted macOS CI job and local runs. Running them on the
Linux jobs is a recorded follow-up, §9.)

**Cache-key versioning.** Replace the two copies of the FNV-1a computation
with one `msl_cache_key(entry_point, wgsl_source)` that folds in a
`MSL_CACHE_FORMAT_VERSION` constant. Bump it now; document that any change to
fixup output or compile options must bump it again.

**Tests (TDD, red before green).**

1. *Pure, real naga:* a WGSL module with `array<u32>`, `array<vec2<f32>>`
   and `array<f32>` storage bindings is passed through the pure helper;
   each parameter is rewritten with the element type naga emitted
   (`device const uint* params`), and no `type_N` alias survives. Red today
   (`device const float* params`).
2. *Pure, cache:* a cache file written at the pre-versioning path
   (`fnv1a(wgsl)`, no version) is a miss for `compile_cached` and is
   rewritten at the new path (temp cache dir, as in
   `legacy_cache_is_a_miss_not_a_stuck_error`).
3. *GPU regression (root crate, runs in the macOS CI job):* a kernel reads
   `params: array<u32>` (values whose bit patterns are denormal `f32`, e.g.
   `11`, `7`) and writes `out[i] = params[i]`. Red today (`0u`).
4. *Integration on Hantaro:* full `borsalino-tensor` GPU matrix,
   `BORSALINO_TENSOR_REQUIRE_GPU=1`, suites serially. Each remaining failure
   is mapped to F2 or F3 in the PR body; anything unmapped is investigated
   before the PR is opened.

## 5. PR B — Finding 3: finite-input `NaN` in `tanh` / `gelu_tanh`

**Step 1 — red test.** A root-crate Metal test dispatches
`out[i] = tanh(x[i])` over `[88.0, 44.37, 100.0, 44.0, 1e-30, -1e-30, 2^-25,
-2^-25]` and asserts: every output finite; `tanh(x) == 1.0` for `x ≥ 44.37`;
negative inputs stay negative; results within 2 ulp of `x.tanh()`. Fails
today.

**Step 2 — one-variable experiment.** Construct `MTLCompileOptions` with fast
math disabled (`setFastMathEnabled:NO`, equivalent to `MTLMathModeSafe` and
available on every macOS Borsalino supports) at the `compile` site only. Run.

- **Green:** hypothesis confirmed. Route both sites (`compile`,
  `compile_msl`) through one shared helper so they cannot drift, and re-run
  the root Metal suite and `gpu_l3`.
- **Still red:** hypothesis rejected. Return to investigation with the new
  evidence (how naga lowers `tanh` in the cached `tanh_kernel_*.msl`;
  behavior of `precise::tanh`); no further change is stacked on a failed one.

**Step 3 — policy, decided with data.** Measure the seams with the report's
Appendix A probe under the experiment's build and take the decision to the
operator:

- *(Recommended)* **Precise math for every Borsalino Metal pipeline.**
  Matches what the Vulkan side already gets (SPIR-V compiled by the driver
  without fast-math); removes the `NaN`, the sign loss and the small-`|x|`
  flush in one change; removes fast-math reassociation/contraction as a
  source of kernel-to-kernel bit differences, which the fused-vs-composed
  bit-exactness claim needs. Cost: slower transcendentals on Metal; a
  behavior change for every existing Metal user, recorded in the CHANGELOG.
- *Alternative:* keep fast math and rewrite transcendental calls to
  `precise::` variants in the fixup. Textual rewriting is fragile
  (user-defined functions, naga's renamed helpers) and leaves fast math's
  other liberties (denormal flushing, `NaN`/`Inf` assumptions) in place.

Any seam that still exceeds its 5080 bound under precise math is a real
measurement and an operator decision (handoff §3). No bound is widened and no
test is skipped by this program.

**Tests.** The step-1 test; a second root-crate test that exercises the
`compile_cached` path (miss, then hit) with the same finite-output
assertions, so the `compile_msl` site is covered; `gpu_l3` on Hantaro.

## 6. PR C — Finding 2: `arrayLength` of an empty binding

**Change.** Add a post-processing pass next to `naga_msl_fixup` that rewrites
each emitted length expression

```metal
1 + (_buffer_sizes.sizeN - O - S) / T
```

into its minimum-binding-size-guarded form:

```metal
((_buffer_sizes.sizeN < (O + S)) ? 0u : 1u + ((_buffer_sizes.sizeN - O - S) / T))
```

For `n ≥ 1` elements this is exactly naga's value; for a byte size below
`O + S` it yields `0` instead of wrapping. naga emits the `1 + ` prefix at two
sites (`writer.rs:2775` for `arrayLength`, `:3015` for bounds checks — inert
under Borsalino's `Unchecked` policy); the pass handles both shapes. The
`MSL_CACHE_FORMAT_VERSION` is bumped again so cached, unguarded MSL is
invalidated.

**Why this and not the alternatives.** Rejecting zero-length bindings at
dispatch would match WebGPU but breaks the tensor layer's empty-input
contracts on Metal only (two tests would have to be skipped — forbidden).
Changing kernels to pass lengths as parameters is a cross-cutting rewrite of
every kernel and of the view-binding path. An upstream naga change is
explicitly out of scope upstream (the comment above relies on WebGPU
validation).

**Tests.**

1. *Pure, real naga (golden):* WGSL using `arrayLength` on a bare array and
   on a struct with a trailing array, through the pure helper. Assert the
   guarded expression is present **and that no unguarded `1 + (_buffer_sizes.`
   remains** — so a naga upgrade that changes the emission fails loudly
   instead of silently dropping the guard.
2. *GPU regression:* `out[0] = arrayLength(&xs)` with an empty `xs` expects
   `0`; with five elements expects `5`. The red test writes only the length
   (it never indexes `xs`), so it fails fast rather than hanging ~78 s. The
   empty binding is a zero-length whole *buffer*: a zero-length *view* is
   rejected by the substrate by design (`GpuBuffer::view`), and
   `dispatch_ex` and `dispatch_v_ex` share `bind_buffer_sizes`.
3. *Integration:* `gpu_sum_of_empty_input_is_zero` (`gpu_l1`) and
   `typed_empty_contracts_match_harness_dispatched_results` (`gpu_typed`)
   pass without the hang.

## 7. PR D — CI gate; PR E — final record

**PR D.** Add `BORSALINO_TENSOR_REQUIRE_GPU=1 cargo test -p borsalino-tensor
--features gpu` to `ci.yml`'s `test-macos` job, after PR C is on `develop`
so the PR is green on arrival. Implementation checks: the suites' added
runtime on the self-hosted Mac, and that the runner cannot execute two GPU
jobs concurrently (`serial_test::serial` is process-local; the runner's
concurrency must be 1, or the step takes a cross-process lock).

*Outcome (2026-12-17, PR C merged at `3eff8df`).* The step runs
`cargo test -p borsalino-tensor --features gpu -- --skip
gpu_gelu_tanh_matches_cpu_within_measured_seams`: **one test excluded by
name**, by operator decision (2026-12-17, option 1), with a comment in the
workflow naming the residual and pointing here and to PR #87's record. The
`gelu_tanh` residual itself is resolved later by the tensor owners, not by
this program. Measured on `develop @ 3eff8df`: the exact gate command exits
0 in **22 s** (all suites including `gpu_perf`; `gpu_l3` 12 passed + 1
filtered out). Serialization verified on Hantaro: ONE `Runner.Listener`
(one job at a time), cargo's sequential test targets, and `serial_test`
within each process — no cross-process lock needed.

**PR E.** `docs/verif/2026-12-XX-metal-tensor-remediation-verification.md` on
a `verif/*` branch: the full gate matrix (six suites, `gpu_perf`, CPU door,
root Metal) at the post-fix `develop` HEAD; the seam table with every row now
measurable; the fused-vs-composed bit-exactness verdict; the Metal crossover
table (informational); a note that pre-fix MSL caches on Hantaro are
invalidated by the versioned key.

## 8. Verification protocol, per fix PR

1. `cargo fmt --all --check`
2. `cargo clippy --all-targets --all-features -- -D warnings` (and the
   default-feature configuration CI runs)
3. `BORSALINO_REQUIRE_METAL=1 cargo test --features metal` on Hantaro
4. The `borsalino-tensor` GPU matrix on Hantaro, serially, with
   `BORSALINO_TENSOR_REQUIRE_GPU=1`, and the CPU door
5. `cargo doc --all-features --no-deps` with `-D warnings`
6. An `ia-moment` review loop (`reviewer`, gpt-6.1-sol floor) to convergence
7. Hand-off for the operator's merge

GPU work is serialized: one suite at a time, and never while a review moment
is running.

## 9. Risks and open decisions

- **Never-measured seams.** `softmax`, `layer_norm`, composed and fused
  attention are *blocked* by F1 and have never been measured on Metal. Once
  PR A lands they may exceed their 5080 bounds. That would be a real
  measurement and a contract decision (per-backend bounds through a PR of
  their own), not something this program widens.
  *Outcome (2026-12-13, after PRs A and B):* `softmax` 2 ulp (bound 64),
  `layer_norm` 2.521e-7 rel, fused attention 1.435e-6 (bound 1e-5) — all
  within their bounds; the fused-vs-composed bit-exactness test passes.
- **`gelu_tanh` on Metal under precise math (measured, PR #87).** On the
  seam test's 515-sample sweep, 29 negative-`x` samples exceed the 1e-4
  ruler (max 2.980e-1; `x ∈ [-5.145, -3.432]`, Metal-evaluated
  `|arg| ∈ [4.181, 8.965]`). Dispatched at the Metal-evaluated argument
  of each violator (verified against an echo kernel of `GELU_TANH`'s
  argument expression, which matches fma-contracted `x + 0.044715 * c`
  on all 513 samples with non-subnormal CPU argument results), Metal's precise `tanh` differs
  from macOS libm's by one or two binary32 spacings: 21 cases `+1`
  toward `±1`, 1 case `+2` (`x = -5`), and 7 cases `-1` toward `0`, with
  9 exact-saturation (`-1.0`) cases; Metal returns `1.0` from
  `arg = 8.317766` where libm does so only from `9.010914`. The kernel
  multiplies by `1 + tanh(arg)`, so near `-1` cancellation amplifies a
  1–2 spacing `tanh` difference in the *relative output error* (which
  divides by `1 + tanh(arg)`, subject to the ruler's `1e-6` floor).
  Operator decision (2026-12-13): recorded for the `borsalino-tensor`
  owners — a per-backend ruler for `|arg| ≳ 4.1` on negative inputs, or
  a formula without the cancellation. The unfiltered suite still fails
  on this one test on Metal until then. CI policy is a separate,
  later decision (PR #90, operator 2026-12-17): the macOS gate excludes
  the test BY NAME, so the gate is green while the seam stays open.
  PR E carries the residual in the seam table.
- **Fused-vs-composed bit-exactness** may fail with a real difference on
  Apple's compiler. Precise math should make it *more* likely to hold; if it
  does not, the options are contract decisions (handoff §5).
- **F3's hypothesis may be wrong.** The experiment is designed to reject it
  cheaply, before any policy is chosen.
- **F1's workaround stays.** Whether the reference-to-array crash claim
  still holds is untested. This program keeps the rewrite and only stops
  it from erasing types; retiring it needs evidence across the macOS
  toolchain matrix.
- **Stale caches.** Hantaro holds 36 pre-fix cached MSL files. The versioned
  key makes them unreachable; nothing needs deleting by hand.

### Recorded follow-ups (PR #86 review, round 1 — outside this program's PRs)

- **Tighten the fix-up's declarator match.** `fix_device_line` takes the
  parameter name from the first `&` after `device type_N`, and its
  mutability from `contains("const&")` over the rest of the line — both
  inherited from the original code. naga 27 emits one `device` declarator
  per line (verified across every cached MSL file, helper-function
  parameters included), so an address-of `&` later in the line or two
  declarators on one line cannot arise from its output. Match the exact
  `device <alias> const& <name>` / `device <alias>& <name>` declarator at
  the match position, and add CPU regressions for those two inputs.
- **Run the device-free translation tests off macOS.** `mod metal` is
  `cfg(all(feature = "metal", target_os = "macos"))`, so `translate_wgsl`
  and its tests exist only on macOS. Expose the translation module to
  non-macOS test builds so the Linux CI jobs execute them.

- **Struct-with-trailing-runtime-array bindings do not compile on Metal**
  (found by PR #89's round-1 review, present on `develop` and on the PR):
  the alias removal in `naga_msl_fixup` drops a `typedef` the struct
  declaration still references, so `kernel ... { Block ... }` fails with
  `unknown type name 'type_N'`. The golden struct-tail fixture added in
  PR C is translation-only and must not be read as runtime validation.
  Follow-up for the alias fixup; no Borsalino tensor kernel uses that
  shape today.

## 10. Standing rules

- TDD for every change: a failing test first, watched fail, then the
  smallest change that makes it pass (`ia-coding-standards`).
- No bound widened, no test skipped, no seam re-classified without the
  operator.
- One finding per PR; no unrelated refactoring.
- The operator merges every PR.
