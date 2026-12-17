# PR B — Metal: Finite `tanh` / Precise Math — Implementation Plan

> **REQUIRED SUB-SKILL:** Use the executing-plans skill to implement this plan task-by-task.

**Goal:** Make `tanh` / `gelu_tanh` finite and sign-preserving on finite
inputs on Metal (Finding 3 of `docs/verif/2026-12-12-metal-tensor-verification.md`),
by establishing the cause experimentally first and then applying the
operator-chosen numerics policy at both compile sites.

**Architecture:** Both `newLibraryWithSource:options:error:` call sites
(`compile` for fresh WGSL, `compile_msl` for cached MSL) pass
`options: nil`, i.e. Metal's default `fastMathEnabled = YES`. The cause is
a hypothesis until Step 2's one-variable experiment. If confirmed, the
chosen policy is applied through one shared helper so the two sites cannot
drift.

**Tech stack:** Rust nightly, objc `msg_send!` to `MTLCompileOptions`,
`serial_test::serial` GPU tests, the tensor crate's `gpu_l3` seams and the
verification report's Appendix A probe for measurement.

**Design:** `docs/plans/2026-12-13-metal-tensor-remediation-design.md` §5.
**Stacked on:** `fix/metal-msl-fixup-element-type` (PR #86).

**Environment (Hantaro):** `source /etc/set-environment 2>/dev/null;
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`. One `cargo
test` at a time; no review moment while GPU work runs.

---

### Task 0: Branch and baseline

**TDD scenario:** Modifying tested code — run the existing tests first.

1. `git checkout -b fix/metal-precise-math fix/metal-msl-fixup-element-type`
   (expected HEAD `f40b04d`).
2. `BORSALINO_REQUIRE_METAL=1 cargo test --features metal` — expected
   52 passed, 0 failed.

### Task 1: Red test — finite, saturating, sign-preserving `tanh`

**Files:** Modify `src/metal.rs` (tests module, after
`u32_storage_binding_keeps_its_element_type`)

**Step 1: Write the failing test**

```rust
    /// Regression (Metal verification 2026-12, Finding 3): on finite
    /// inputs `tanh` must be finite, saturate to ±1 for large `|x|`, and
    /// keep the sign of tiny inputs. With the default compile options
    /// Metal returned NaN for every tested `x ≥ 44.37`, `0.0` on
    /// `x ∈ {44.0 … 44.36}`, and `+0.0` (sign lost) for `|x| ≤ 2^-25`.
    #[test]
    #[serial_test::serial]
    fn tanh_is_finite_and_sign_preserving() {
        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;

            @compute @workgroup_size(64)
            fn tanh_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if (i >= 8u) { return; }
                output[i] = tanh(input[i]);
            }
        "#;

        let xs: [f32; 8] = [88.0, 44.37, 44.0, 100.0, -88.0, -44.37, 1e-30, -1e-30];
        let pipeline = backend.compile("tanh_probe", wgsl).unwrap();
        let input = backend.create_buffer(&xs).unwrap();
        let output = backend.create_buffer_uninit::<f32>(8).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();

        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        for (&x, &g) in xs.iter().zip(got.iter()) {
            let expected = x.tanh();
            assert!(g.is_finite(), "tanh({x:e}) = {g:e}: not finite");
            assert_eq!(
                g.is_sign_negative(),
                expected.is_sign_negative(),
                "tanh({x:e}) = {g:e}: sign lost (cpu {expected:e})"
            );
            let distance = g.to_bits().abs_diff(expected.to_bits());
            assert!(
                distance <= 2,
                "tanh({x:e}) = {g:e} (0x{:08x}), cpu {expected:e} (0x{:08x}): {distance} bit distance",
                g.to_bits(),
                expected.to_bits()
            );
        }
    }
```

**Step 2: Run it to verify it fails**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal tanh_is_finite`
Expected: FAIL — `tanh(8.8e1) = NaN: not finite`.

**Step 3: Commit** — `test(metal): tanh returns NaN on finite inputs (Finding 3)`.

### Task 2: One-variable experiment (root cause, not the fix)

**TDD scenario:** Minimal change to make Task 1 pass — **one site only**,
to isolate the variable.

**Files:** Modify `src/metal.rs` — `compile`'s `newLibraryWithSource` call
only.

Replace `options: std::ptr::null_mut::<c_void>()` at the `compile` site
with an owned options object, constructed just before the call and
released just after it:

```rust
            // EXPERIMENT: fast math off (MTLCompileOptions defaults to YES).
            let opts: *mut c_void = msg_send![class!(MTLCompileOptions), new];
            let _: () = msg_send![obj(opts), setFastMathEnabled: false];
            let library: *mut c_void = msg_send![
                dev as *const objc::runtime::Object,
                newLibraryWithSource: ns_src
                options: opts
                error: &mut err
            ];
            let _: () = msg_send![obj(opts), release];
```

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal tanh_is_finite`

- **PASS → hypothesis confirmed.** Record it; go to Task 3.
- **FAIL → hypothesis rejected.** `git checkout src/metal.rs` (keep only
  Task 1's commit) and return to investigation: print the emitted MSL for
  `tanh_probe` from `~/.cache/borsalino/tanh_probe_*.msl` and check how
  naga lowers `tanh`; try `precise::tanh` by hand in a scratch kernel.
  Do not stack a second change on a failed one.

**Commit (only if PASS):** `experiment(metal): fast math off at the compile site — tanh finite` — to be superseded by Task 4's helper (amend or reset before the PR is opened).

### Task 3: Measure, then STOP for the operator's policy decision

**Files:** none committed. The probe is the verification report's Appendix
A source, extracted to `borsalino-tensor/tests/zz_probe_metal_tanh.rs`
for one run and deleted after (the appendix's own procedure).

1. `awk '/^```rust$/{p=1; next} /^```$/{p=0} p' docs/verif/2026-12-12-metal-tensor-verification.md > borsalino-tensor/tests/zz_probe_metal_tanh.rs`
2. `BORSALINO_TENSOR_REQUIRE_GPU=1 cargo test -p borsalino-tensor --features gpu --test zz_probe_metal_tanh -- --nocapture`
   Record per section; compare against Appendix A's "Observed" lines.
3. `rm borsalino-tensor/tests/zz_probe_metal_tanh.rs`
4. Serially: `gpu_l3`, `gpu_golden` (and `gpu_l1`, `gpu_typed` if time
   allows — each hangs ~80 s on Finding 2). Record which of PR A's three
   unattributed failures clear.
5. Present to the operator: the seam numbers under the experiment build,
   which failures cleared, and the two policies from design §5 —
   (A) precise math for every Borsalino Metal pipeline (recommended),
   (B) fast math kept, transcendentals rewritten to `precise::`.
   Any seam still over its 5080 bound under (A) is the operator's call
   (handoff §3). **Do not implement Task 4 before the decision.**

### Task 4: Apply the chosen policy at both sites

**TDD scenario:** Modifying tested code; new coverage for the cached path.

**Step 1: Write the failing-path coverage first.** A second GPU test runs
the same assertions through `compile_cached` twice (miss, then hit) with
the cache redirected to a temp dir (`RestoreEnv`), so the `compile_msl`
site is exercised. Before Task 4's change at that site, the second call
serves the cached MSL compiled with `options: nil` → NaN → RED.

**Step 2 (policy A):** Replace Task 2's inline object with

```rust
/// `MTLCompileOptions` for every library Borsalino compiles: fast math
/// disabled (`setFastMathEnabled:NO`, i.e. `MTLMathModeSafe`). Metal's
/// default is YES, which returned NaN for `tanh(x ≥ 44.37)` and flushed
/// signed zeros (Metal verification 2026-12, Finding 3).
///
/// Owned (+1 from `new`); the caller must `release` it after
/// `newLibraryWithSource`.
unsafe fn compile_options() -> *mut c_void {
    let opts: *mut c_void = msg_send![class!(MTLCompileOptions), new];
    let _: () = msg_send![obj(opts), setFastMathEnabled: false];
    opts
}
```

used at **both** `newLibraryWithSource` sites (`compile`, `compile_msl`),
each releasing it after the call. The doc on `MSL_CACHE_FORMAT_VERSION`
loses "or the compile options" — options apply at compile time in both
paths and never change the cached text.

**Step 3:** Run the full root Metal suite — expected 54 passed.

**Step 4: Commit** — `fix(metal): compile every Metal library with fast math disabled`.

### Task 5: CHANGELOG and module docs

Under `## [Unreleased]`:

```markdown
### Changed (borsalino) — Metal: pipelines compile with fast math disabled

- Every Metal library is now compiled with `MTLCompileOptions`
  `fastMathEnabled = NO` (both the WGSL and the cached-MSL paths). With
  Metal's default (fast math on), `tanh(x)` returned `NaN` for every
  tested `x ≥ 44.37` and `+0.0` (sign lost) for `|x| ≤ 2^-25`, and
  `gelu_tanh(x)` returned `NaN` for `x ≥ 10.1`. Results on Metal may
  differ in the last bits from earlier releases; transcendentals are
  slower. Found by the `borsalino-tensor` Metal gate (Finding 3, PR #85).
```

Module doc (`src/metal.rs` top): one bullet in "Borsalino-owned Metal
objects" for the compile-options helper. Commit:
`docs(changelog): Metal precise math`.

### Task 6: Verification and matrix

1. `cargo fmt --all --check`
2. `cargo test`; `cargo test --features verify`;
   `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
3. The tensor matrix, serially, `BORSALINO_TENSOR_REQUIRE_GPU=1`: CPU
   door, then `gpu_l0` … `gpu_golden`. Expected: Finding 2's two tests
   remain (PR C); every seam test passes or its exceedance is recorded
   observed-vs-bound for the operator.
4. The Appendix A probe once more on the final build; record.

### Task 7: Open the PR and run the review loop

Base: `develop` once #86 has merged (rebase first); otherwise open against
`fix/metal-msl-fixup-element-type` and retarget after #86 merges. Body:
the experiment (red → green at one site), the seam table before/after,
the matrix with each remaining failure classified, the policy decision and
who made it. `ia-moment` reviewer loop to convergence; operator merges.
