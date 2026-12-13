# Metal Verification Handoff — borsalino-tensor (release-train gate)

**For:** a session on Hantaro (the self-hosted macOS ARM64 runner
machine — the same box that serves the `test-macos` CI job).
**From:** the Borsalino tensor-extension sessions (T2–T4, the 5080
workstation).
**When:** once now (post-#82 baseline, pre-T4-landing) and again at
release-train time (after T4a/T4b merge). The procedure below is the
repeatable form — run it at whatever `develop` HEAD is current and
record the HEAD.

## 1. Why this exists

Every GPU claim in the tensor extension was measured and verified on
**Vulkan / RTX 5080**. The macOS CI job runs
`cargo test --features metal` — **the root package only**; the
borsalino-tensor GPU suites (91+ tests) have never *executed* on
Metal. `cargo check --target aarch64-apple-darwin --features metal`
(on the Linux box) proves the code *compiles* for the target —
nothing more. Ahead of the release train (borsalino 0.9.0 + the
borsalino-tensor release), the Metal door must actually run.

## 2. What to run (the gate matrix)

On Hantaro, at the recorded `develop` HEAD:

```sh
# The tensor GPU suites on Metal (borsalino::init() resolves Metal on
# macOS; the gpu() test helper hard-fails without a GPU when this is
# set, rather than silently skipping):
export BORSALINO_TENSOR_REQUIRE_GPU=1
cargo test -p borsalino-tensor --features gpu            # all 6 suites
# Per-suite, with the printed probe/smoke measurements visible:
cargo test -p borsalino-tensor --features gpu --test gpu_l0 -- --nocapture
cargo test -p borsalino-tensor --features gpu --test gpu_l1 -- --nocapture
cargo test -p borsalino-tensor --features gpu --test gpu_l2 -- --nocapture
cargo test -p borsalino-tensor --features gpu --test gpu_l3 -- --nocapture
cargo test -p borsalino-tensor --features gpu --test gpu_typed -- --nocapture
cargo test -p borsalino-tensor                       # the CPU door (188 tests)
# The root package's Metal suite (what CI already covers):
BORSALINO_REQUIRE_METAL=1 cargo test --features metal
```

Record per-suite pass counts. Expected counts at post-#82 develop
(`a7e4a5e`) are in the next section; T4a/T4b will have grown them —
the counts to compare against are the PR's commit message.

## 3. The seam discipline — read before trusting a failure

The T3a/T3b/T3c tolerance bounds are **measured contracts, not
universal constants**: they were probed on the 5080's
`exp`/`tanh`/`rsqrt`/division implementations and the tests *assert*
those bounds. Apple GPUs are a different transcendental stack
(MSL/Apple compiler, different fast-math paths). A bound-exceedance
failure on Metal is **expected to be a real measurement, not a bug**
in either stack.

**The rule:** if a seam bound fails, STOP. Do not widen the bound,
do not skip the test. Record the observed value vs the asserted
bound, fill the seam table below, and report back — bound widening is
an operator decision (the T2b discipline: bounds are per-backend
measured facts; a bound that must differ per backend is a contract
change, and it goes through a PR like everything else).

Seam table to fill (the 5080 baseline, full-domain, post-LCG fix):

| Seam | 5080 observed | 5080 bound (asserted) | Metal observed |
|---|---|---|---|
| tanh | 1 ulp | (class-A measured) | ___ |
| exp | ≤2 normal / 30 worst @ x=88 | 32 | ___ |
| 1/sqrt (incl. eps-scale) | 2 ulp | (measured) | ___ |
| softmax | 48 ulp | 64 | ___ |
| gelu_tanh | 2.163e-6 rel | (measured) | ___ |
| layer_norm | 5.5e-3 rel | (measured) | ___ |
| composed attention | 7.1e-7 rel | 1e-5 | ___ |
| fused attention | 1.28e-6 rel | 1e-5 | ___ |

## 4. The WGSL→MSL portability risk list

Everything we know bites at the naga→MSL boundary, from the T-rounds.
Each item is either already handled (verify it still holds) or an
open Metal-specific question:

- **`fn tanh` shadows the builtin** — naga rejects recursive
  resolution; our kernels name a module-scope `fn tanh` deliberately
  (T2b). Verify the MSL path accepts it.
- **`var` is reserved** in WGSL (not Rust — in the WGSL source).
- **MSL reserves `main`** — naga's TranslationInfo carries the
  emitted-name map; #79 (Metal view verification, Borsalino core)
  handled the entry-point naming. The tensor kernels' entry points
  are named (not `main`), so this should be inert — verify.
- **Module-scope helper fns read storage bindings** (`fused_score`)
  — legal WGSL, legal in MSL, but this is the pattern naga's MSL
  backend was least exercised on. The FUSED_ATTENTION kernel is the
  risk concentration: three passes, in-kernel mask select with the
  `f32::MIN` decimal literal, `bitcast<f32>(params[n])`, `fma()`
  (MSL has `fma` — but see §5).
- **`naga::Options::default()` has `fake_missing_bindings: true`** —
  a footgun if validation is re-run outside the dispatch path.
- **Workgroup 256** — Metal's max threads per threadgroup is 1024;
  fine. Reduction parallelism is across rows only (T2b discipline) —
  no atomics anywhere in the tensor kernels, so no Metal atomic
  ordering questions.
- **Storage buffer count** — the binding layout is operands in port
  order, output last, params trailing; the deepest graphs (the fused
  attention, 4 operands) stay well inside Metal's buffer limits.

## 5. The bit-exactness claims — Metal is a different compile chain

Two claims were verified on Vulkan and are **not guaranteed** to
transfer:

1. **`attention_fused` ≡ `attention` composed, bit-for-bit.** The
   fused kernel replicates the composed arithmetic step-for-step
   (same fma forms, same orders, scale bits from one source). On
   Vulkan this held at 3 shapes + determinism. On Metal, naga emits
   MSL and Apple's compiler optimizes differently — if the fused
   form's fma chains get re-associated (or the composed path's
   multi-kernel form rounds differently), the bit-exact test will
   fail with a REAL difference. That is a finding to report, not a
   test to relax: the fix options (documented per-backend divergence,
   or a tolerance-class pin instead of bit-equality on Metal) are
   contract decisions.
2. **The fma-vs-mul+add compile-chain re-fusion inference** (the #82
   r1 non-kill) is stack-specific evidence — it says nothing about
   Metal and no Metal claim should cite it.
3. **The literal-zero-addend fold (r2 #83, the intermittent).** The
   NVIDIA driver intermittently (per-process-stable, ~30-40% of
   loaded runs) compiled `fma(p, v, 0.0)` — a LITERAL zero addend —
   into a bare multiply, illegal per SPIR-V signed-zero semantics,
   visible only on the -0.0 product corner. The kernels now avoid
   every literal-zero fma addend (the fused attention zero-initializes
   and accumulates through the read-modify-write). Watch for the same
   fold class on Apple's compiler: the #82 r1 signed-zero fixture
   (Q=K=0, V=-0.0) is exactly the canary — if fused-vs-composed
   bit-exactness fails ONLY on that fixture on Metal, it is this
   class, and the fix belongs in the kernel form, not the test.

## 6. What to record and where

Write `docs/verif/2026-12-XX-metal-tensor-verification.md` (dated)
containing: the HEAD, per-suite counts, the filled seam table, the
fused-vs-composed bit-exactness verdict, any WGSL/MSL findings, and
per-observation perf notes (**informational only** — the perf GATES
are Vulkan/5080 business from T4b; Metal perf is not a gate at this
train). Commit it on a `verif/metal-tensor-*` branch, PR it, and let
review run. Any bound exceedance or bit-exactness break goes in the
PR body top-first — those are the two things that can hold the
release train.

## 7. Environment notes

- `source /etc/set-environment 2>/dev/null` before cargo (fleet
  shell).
- The CI job's PATH/linker notes apply to interactive sessions too
  (nix profiles on PATH, `CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`
  if the nix gcc-wrapper shadows Apple's cc — see the `test-macos`
  job in `.github/workflows/ci.yml`).
- `borsalino-tensor`'s `gpu` feature unifies `borsalino` with BOTH
  backend features; on macOS only metal builds, on Linux only
  vulkan — no flag choosing needed.
- The GPU tests serialize on the GPU (`serial_test::serial`) —
  never run two suites concurrently (the 5080 deadlock precedent;
  the same discipline applies to Apple's GPU).
