# PR A — Metal Fix-up Keeps Binding Element Types — Implementation Plan

> **REQUIRED SUB-SKILL:** Use the executing-plans skill to implement this plan task-by-task.

**Goal:** Make `naga_msl_fixup` carry each runtime-sized array's element
type (Finding 1 of `docs/verif/2026-12-12-metal-tensor-verification.md`),
and version the MSL cache key so pre-fix caches are never served.

**Architecture:** naga emits `typedef <T> type_N[1];` plus
`device type_N const& name` / `device type_N& name` for every bare
runtime-sized storage array. The fix-up strips the typedef and rewrites the
parameter to pointer syntax — today hardcoding `float`. The fix records the
typedef aliases first and substitutes naga's own element-type name. The
WGSL→MSL half of `compile` moves into a pure `translate_wgsl` so the real
pipeline is testable without a device. The on-disk MSL cache key gains a
format-version constant.

**Tech stack:** Rust (nightly, edition 2024), naga 27.0.3 (`wgsl-in`,
`msl-out`), objc `msg_send!` to Metal, `serial_test::serial` for GPU tests.

**Design:** `docs/plans/2026-12-13-metal-tensor-remediation-design.md` §4.
The repair path is primary: the fix-up's doc comment claims naga's raw
reference-to-array form crashes pipeline creation on Metal 3. That claim is
unverified, but removing the workaround is a second change this PR does not
make.

**Environment (Hantaro):** before every cargo command,
`source /etc/set-environment 2>/dev/null` and
`export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc`.
GPU tests serialize: one `cargo test` at a time.

**Execution note (2026-12-13):** Tasks 0–7 executed. Two corrections
learned on the way: the Task 5 hash loop as first written dereferenced a
`u8` (fixed above), and Task 7's prediction was off — the matrix went
59/37 → 88/8, but three of the remaining failures (`gpu_l3`'s
`layer_norm` zero-variance row and both `gpu_golden` twins) were **not**
Finding 1 after all. They are recorded in PR A's body as unattributed,
with the fast-math hypothesis for PR B's experiment to confirm or reject.
---

### Task 0: Baseline

**TDD scenario:** Modifying tested code — run the existing tests first.

**Files:** none

**Step 1:** Confirm branch and tree.

Run: `git status --short && git branch --show-current`
Expected: clean; `fix/metal-msl-fixup-element-type`.

**Step 2:** Run the root Metal suite.

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
Expected: all green (47 tests + 2 doctests at `b5c2612`). Record the count.

### Task 1: GPU regression test — red

**TDD scenario:** New test reproducing the bug (full TDD cycle with Task 3).

**Files:**
- Modify: `src/metal.rs` (tests module, after `vector_scale_1024`)

**Step 1: Write the failing test**

```rust
    /// Regression (Metal verification 2026-12, Finding 1): the MSL fix-up
    /// rewrote every runtime-sized array binding to `float*`, erasing the
    /// element type naga carries in `typedef <T> type_N[1];`. A
    /// `params: array<u32>` buffer was therefore read as `float` and
    /// converted, so small integers — denormal `f32` bit patterns — came
    /// back as `0u`. Values chosen to hit every class: denormals, `-0.0`,
    /// and a normal.
    #[test]
    #[serial_test::serial]
    fn u32_storage_binding_keeps_its_element_type() {
        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> params: array<u32>;
            @group(0) @binding(1) var<storage, read_write> out: array<u32>;

            @compute @workgroup_size(64)
            fn echo_params(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if (i >= 4u) { return; }
                out[i] = params[i];
            }
        "#;

        let params: [u32; 4] = [11, 7, 0x8000_0000, 0x4049_0fdb];
        let pipeline = backend.compile("echo_params", wgsl).unwrap();
        let input = backend.create_buffer(&params).unwrap();
        let output = backend.create_buffer_uninit::<u32>(4).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();

        let result: Vec<u32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, params.to_vec());
    }
```

**Step 2: Run it to verify it fails**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal u32_storage_binding_keeps_its_element_type`
Expected: FAIL — `left: [0, 0, 0, 3]`, `right: [11, 7, 2147483648, 1078530011]`.

**Step 3: Commit**

```bash
git add src/metal.rs
git commit -m "test(metal): u32 storage binding loses its element type (Finding 1)"
```

### Task 2: Pure fix-up test — red

**TDD scenario:** New test (full TDD cycle with Task 3).

**Files:**
- Modify: `src/metal.rs` (tests module, CPU-only section, after
  `sizes_header_round_trips`)

**Step 1: Write the failing tests**

```rust
    /// `naga_msl_fixup` must carry each runtime-sized array's element type
    /// from naga's `typedef <T> type_N[1];` into the rewritten parameter:
    /// `array<u32>` is `device const uint*`, never `float*`.
    #[test]
    fn fixup_preserves_array_element_types() {
        // The shape naga 27 emits (binding per line, alias per array).
        let msl = "\
typedef float type_1[1];
typedef uint type_2[1];

kernel void k(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1 const& xs [[buffer(0)]]
, device type_2 const& params [[buffer(1)]]
, device type_2& out [[buffer(2)]]
) {
  out[0] = params[0] + uint(xs[0]);
}
";
        let fixed = naga_msl_fixup(msl);
        assert!(
            fixed.contains("device const float* xs [[buffer(0)]]"),
            "{fixed}"
        );
        assert!(
            fixed.contains("device const uint* params [[buffer(1)]]"),
            "{fixed}"
        );
        assert!(fixed.contains("device uint* out [[buffer(2)]]"), "{fixed}");
        assert!(
            !fixed.contains("type_"),
            "recorded typedef aliases must not survive: {fixed}"
        );
        assert!(
            fixed.contains("uint3 gid"),
            "the unrelated metal::uint3 rewrite stays: {fixed}"
        );
    }

    /// An array alias with no recorded typedef is left exactly as naga
    /// emitted it — both the use and its typedef. Guessing `float` is the
    /// bug this replaces.
    #[test]
    fn fixup_leaves_unrecorded_array_aliases_untouched() {
        let msl = "\
typedef float type_1[2];

kernel void k(
  device type_9 const& odd [[buffer(0)]]
) {
}
";
        assert_eq!(naga_msl_fixup(msl), msl);
    }
```

**Step 2: Run them to verify the failure**

Run: `cargo test --features metal fixup_`
Expected: 2 FAILED — the first prints `device const float* params`; the
second prints the stripped/rewritten text.

**Step 3: Commit**

```bash
git add src/metal.rs
git commit -m "test(metal): pin element-type preservation in naga_msl_fixup"
```

### Task 3: Carry the element type — green

**TDD scenario:** Minimal code to pass Tasks 1–2.

**Files:**
- Modify: `src/metal.rs` — `naga_msl_fixup`, `fix_device_line`, new
  `array_typedef`, `identifier`; doc comment on `naga_msl_fixup`

**Step 1: Implement**

Replace the doc comment and body of `naga_msl_fixup` with:

```rust
/// Post-process naga-generated MSL to pointer-syntax parameters.
/// Naga emits each runtime-sized storage array as a `typedef <T>
/// type_N[1];` alias used as `device type_N const& name` /
/// `device type_N& name`; this rewrites those parameters to
/// `device const <T>* name` / `device <T>* name`, carrying naga's own
/// element-type name (the typedef's `<T>`) — an alias with no recorded
/// typedef is left untouched. Also normalises `metal::uint3` to
/// `uint3` and drops empty structs.
///
/// The rewrite exists because the reference-to-array form was reported
/// to crash pipeline creation on Metal 3; it must never change a
/// binding's type (Metal verification 2026-12, Finding 1: `array<u32>`
/// bindings read back as `float`, i.e. `0u`).
fn naga_msl_fixup(msl: &str) -> String {
    // Element type of each runtime-array alias: `typedef uint type_2[1];`
    // → `type_2` → `uint`.
    let element_types: std::collections::HashMap<&str, &str> =
        msl.lines().filter_map(|line| array_typedef(line.trim())).collect();

    let mut out = String::with_capacity(msl.len());

    for line in msl.lines() {
        let trimmed = line.trim();

        // Drop each recorded alias's typedef line
        if array_typedef(trimmed).is_some() {
            continue;
        }

        // Skip empty struct declarations like `struct add_oneInput {};`
        if trimmed.starts_with("struct ") && trimmed.ends_with(" {};") {
            continue;
        }

        // NOTE: (unchanged `_mslBufferSizes` comment)

        // Fix `metal::uint3` → `uint3`
        let line = line.replace("metal::uint3", "uint3");

        // Fix `device type_N const& name` → `device const <T>* name`
        if let Some(fixed) = fix_device_line(&line, false, &element_types) {
            out.push_str(&fixed);
            out.push('\n');
            continue;
        }

        // Fix `device type_N& name` → `device <T>* name`
        if let Some(fixed) = fix_device_line(&line, true, &element_types) {
            out.push_str(&fixed);
            out.push('\n');
            continue;
        }

        out.push_str(&line);
        out.push('\n');
    }

    out
}

/// `typedef <T> type_N[1];` → `Some((type_N, T))`. Anything else is
/// `None` — in particular a fixed-size alias (`[2];`), which naga does
/// not use for bindings and this fix-up must not touch.
fn array_typedef(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix("typedef ")?.strip_suffix("[1];")?;
    let (element, alias) = rest.rsplit_once(' ')?;
    Some((alias, element))
}

/// Leading identifier of `s` (ASCII alphanumerics and `_`).
fn identifier(s: &str) -> &str {
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    &s[..end]
}
```

Change `fix_device_line`'s signature and the two lines that pick the
type:

```rust
fn fix_device_line(
    line: &str,
    mutable: bool,
    element_types: &std::collections::HashMap<&str, &str>,
) -> Option<String> {
    let type_start = line.find("device type_")?;
    let after_device = &line[type_start..];

    // Check if this line matches the requested mutability
    let has_const = after_device.contains("const&");
    if mutable && has_const {
        return None; // Mutable pass: skip lines with const&
    }
    if !mutable && !has_const {
        return None; // Const pass: skip lines without const&
    }

    // The alias sits between `device ` and ` const&` / `&`.
    let alias = identifier(&after_device["device ".len()..]);
    let element = element_types.get(alias)?; // unrecorded: leave as emitted

    let idx_after_type = after_device.find('&')? + 1;
    let rest = after_device[idx_after_type..].trim_start();
    let name_end = rest
        .find(|c: char| !c.is_alphanumeric() && c != '_')
        .unwrap_or(rest.len());
    let name = &rest[..name_end];
    let suffix = &rest[name_end..];
    let prefix = if mutable {
        format!("device {element}* ")
    } else {
        format!("device const {element}* ")
    };
    let before = &line[..type_start];
    Some(format!("{before}{prefix}{name}{suffix}"))
}
```

**Step 2: Run the three tests to verify they pass**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
Expected: all green, including the three new tests.

**Step 3: Commit**

```bash
git add src/metal.rs
git commit -m "fix(metal): carry naga's element type through the MSL fix-up"
```

### Task 4: Pure `translate_wgsl` + a test on real naga output

**TDD scenario:** Modifying tested code (Task 0 baseline is green;
re-run after). Adds coverage the fix's generality needs: vector
elements, whose MSL type name is naga's choice.

**Files:**
- Modify: `src/metal.rs` — new `TranslatedMsl`, `translate_wgsl`;
  `compile` calls it

**Step 1: Extract (behavior-preserving)**

Add above `impl GpuBackend for MetalBackend`:

```rust
/// The device-independent product of translating one WGSL entry point.
struct TranslatedMsl {
    /// Post-processed MSL, ready for `newLibraryWithSource`.
    msl: String,
    /// Binding numbers of the runtime-array globals — the field order of
    /// naga's `_mslBufferSizes` (see [`sizes_buffer_bindings`]).
    sizes_bindings: Vec<u32>,
    /// The entry-point name naga EMITTED, i.e. the name the compiled
    /// library contains (see [`emitted_entry_name`]).
    emitted_entry: String,
}

/// Translate one WGSL entry point to post-processed MSL — parse,
/// validate, bind `@group(0) @binding(N)` to `buffer(N)`, emit, fix up.
///
/// Touches no device, so the whole chain is unit-testable.
///
/// # Errors
///
/// Returns [`GpuError::CompileFailed`] if the source does not parse,
/// validate, or translate.
fn translate_wgsl(entry_point: &str, wgsl_source: &str) -> Result<TranslatedMsl> {
    // (move `compile`'s body from `wgsl::parse_str` through
    //  `msl_source = naga_msl_fixup(&msl_source);` here, verbatim)
    Ok(TranslatedMsl {
        msl: msl_source,
        sizes_bindings,
        emitted_entry,
    })
}
```

`compile` begins:

```rust
    fn compile(&self, entry_point: &str, wgsl_source: &str) -> Result<ComputePipeline> {
        let TranslatedMsl {
            msl: msl_source,
            sizes_bindings,
            emitted_entry,
        } = translate_wgsl(entry_point, wgsl_source)?;

        // Best-effort disk cache (unchanged block) …
```

**Step 2: Write the real-naga test** (CPU-only section)

```rust
    /// Through real naga output, every storage binding keeps the element
    /// type naga emitted — scalars and vectors, read-only and read-write.
    #[test]
    fn translation_keeps_binding_element_types() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> pairs: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read> xs: array<f32>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= 4u) { return; }
    out[i] = params[i] + u32(pairs[i].x) + u32(xs[i]);
}
"#;
        let t = translate_wgsl("probe", wgsl).unwrap();
        assert_eq!(t.emitted_entry, "probe");
        assert_eq!(t.sizes_bindings, vec![0, 1, 2, 3]);
        let line = |binding: u8| -> String {
            t.msl
                .lines()
                .find(|l| l.contains(&format!("[[buffer({binding})]]")))
                .unwrap_or_else(|| panic!("no parameter at buffer {binding}:\n{}", t.msl))
                .trim()
                .to_string()
        };
        assert_eq!(line(0), ", device const uint* params [[buffer(0)]]");
        assert_eq!(line(2), ", device uint* out [[buffer(2)]]");
        assert_eq!(line(3), ", device const float* xs [[buffer(3)]]");
        // naga's name for vec2<f32> ends in `float2`; it must be carried.
        let pairs = line(1);
        assert!(
            pairs.starts_with(", device const ") && pairs.contains("float2* pairs"),
            "{pairs}"
        );
        assert!(
            !t.msl.contains("device const float* pairs"),
            "a vector binding must not collapse to float*: {pairs}"
        );
        assert!(!t.msl.contains("type_"), "{}", t.msl);
    }
```

**Step 3: Run**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
Expected: all green. If the vector assertion's `float2` spelling differs,
print `t.msl` once, read naga's actual typedef, and adjust only that
assertion's expected type name — never the implementation.

**Step 4: Commit**

```bash
git add src/metal.rs
git commit -m "refactor(metal): extract pure translate_wgsl; pin binding types on real naga output"
```

### Task 5: Version the MSL cache key

**TDD scenario:** New behavior — red first.

**Files:**
- Modify: `src/metal.rs` — new `MSL_CACHE_FORMAT_VERSION`, `msl_cache_key`,
  `msl_cache_dir`; `compile` and `compile_cached` use them; tests

**Step 1: Hoist the env guard** in the tests module: move
`struct RestoreEnv` and its `impl Drop` out of
`legacy_cache_is_a_miss_not_a_stuck_error` to module scope so a second
test can use it.

**Step 2: Write the failing test**

```rust
    /// The cache key includes `MSL_CACHE_FORMAT_VERSION`. MSL cached
    /// under the pre-version key (bare FNV-1a of the WGSL) predates the
    /// fix-up that keeps binding element types; serving it would
    /// resurrect Finding 1 for every `compile_cached` user. A file is
    /// staged at the OLD key with a body that cannot compile: serving it
    /// fails, a miss compiles fresh and writes at the NEW key.
    #[test]
    #[serial_test::serial]
    fn pre_version_cache_key_is_a_miss() {
        let Some(backend) = test_device() else { return };
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn k(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&input)) { return; }
    output[id.x] = input[id.x] + 2.0;
}
"#;
        let tmp = std::env::temp_dir().join("borsalino_pre_version_cache_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join("borsalino");
        let _ = std::fs::create_dir_all(&dir);
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        // The pre-version key: FNV-1a over the WGSL bytes alone.
        let mut old_key: u64 = 0xcbf29ce484222325;
        for &b in wgsl.as_bytes() {
            old_key ^= b as u64;
            old_key = old_key.wrapping_mul(0x100000001b3);
        }
        let stale = dir.join(format!("k_{old_key:016x}.msl"));
        std::fs::write(
            &stale,
            format!("{}\nkernel void k() {{ this is not metal }}", make_sizes_header(&[0, 1], "k")),
        )
        .unwrap();

        let pipeline = backend.compile_cached("k", wgsl);
        let p = match pipeline {
            Ok(p) => p,
            Err(e) => panic!("a pre-version cache must be a miss, never served: {e:?}"),
        };
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        backend.dispatch(&p, &[&input, &output], (1, 1, 1)).unwrap();
        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(got, vec![3.0, 4.0, 5.0, 6.0]);

        let fresh = dir.join(format!("k_{:016x}.msl", msl_cache_key(wgsl)));
        assert!(fresh.is_file(), "cache rewritten at the versioned key");

        let _ = std::fs::remove_dir_all(&tmp);
    }
```

**Step 3: Run to verify it fails**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal pre_version_cache_key_is_a_miss`
Expected: FAIL — compile error from the stale body is served
(`CompileFailed`), because `msl_cache_key` does not exist yet the build
first fails; add the functions in Step 4 *without* the version byte and
re-run to see the behavioral failure, then add the version.

**Step 4: Implement**

```rust
/// Format version of the on-disk MSL cache. Folded into
/// [`msl_cache_key`], so a cache written under another version is a
/// miss. Bump whenever the cached MSL's meaning changes — the output of
/// [`naga_msl_fixup`] or the compile options — or stale MSL keeps being
/// served for the same WGSL.
const MSL_CACHE_FORMAT_VERSION: u64 = 2;

/// Cache directory: `$XDG_CACHE_HOME/borsalino`, else `~/.cache/borsalino`.
fn msl_cache_dir() -> std::path::PathBuf {
    std::env::var("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache")
        })
        .join("borsalino")
}

/// Key of a WGSL source's cache entry: FNV-1a over
/// [`MSL_CACHE_FORMAT_VERSION`] and the source bytes.
fn msl_cache_key(wgsl_source: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in MSL_CACHE_FORMAT_VERSION
        .to_le_bytes()
        .iter()
        .chain(wgsl_source.as_bytes())
    {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
```

In `compile` and `compile_cached`, replace the directory expression with
`msl_cache_dir()` and the hash loops with `msl_cache_key(wgsl_source)`.

In `legacy_cache_is_a_miss_not_a_stuck_error`, replace its inline hash
loop with `let hash = msl_cache_key(wgsl);` — its subject is a legacy
*header* at the current key, not a legacy key.

**Step 5: Run**

Run: `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
Expected: all green.

**Step 6: Commit**

```bash
git add src/metal.rs
git commit -m "fix(metal): version the MSL cache key so pre-fix caches are misses"
```

### Task 6: CHANGELOG

**TDD scenario:** Trivial change.

**Files:** Modify: `CHANGELOG.md` (`## [Unreleased]`, new subsection
after the T4a block)

```markdown
### Fixed (borsalino) — Metal: storage bindings keep their element types

- The MSL fix-up rewrote every runtime-sized storage array to `float*`,
  dropping the element type naga emits in `typedef <T> type_N[1];`. An
  `array<u32>` binding (`params`, gather `indices`) was therefore read
  as `float` and converted, and small integers came back as `0u`. The
  fix-up now carries naga's element-type name and leaves an alias with
  no recorded typedef untouched. Found by the `borsalino-tensor` Metal
  gate (Finding 1, PR #85).
- The on-disk MSL cache key now includes a format version, so MSL
  cached before this fix is a miss instead of being served.
```

Run: `cargo fmt --all --check` — Expected: clean. Commit:
`git commit -am "docs(changelog): Metal binding element-type fix"`.

### Task 7: Verification matrix

**Files:** none

Run, in order, each expected green:

1. `cargo fmt --all --check`
2. `cargo clippy --all-targets --all-features -- -D warnings`
3. `cargo clippy --all-targets -- -D warnings`
4. `cargo test`
5. `cargo test --features verify`
6. `BORSALINO_REQUIRE_METAL=1 cargo test --features metal`
7. `RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps`

Then the tensor door on Hantaro, **one suite at a time**, each with
`-- --nocapture`, recording passed/failed:

```sh
export BORSALINO_TENSOR_REQUIRE_GPU=1
cargo test -p borsalino-tensor                    # CPU door
for s in gpu_l0 gpu_l1 gpu_l2 gpu_l3 gpu_typed gpu_golden; do
  cargo test -p borsalino-tensor --features gpu --test $s -- --nocapture
done
```

Expected: every failure maps to Finding 2 (the two empty-input tests)
or Finding 3 (the three `gpu_l3` seam tests). `gpu_l1` and `gpu_typed`
still hang ~78 s on the Finding 2 tests. **Any other failure is not
fixed here:** if it is a seam exceedance on a newly unblocked kernel
(`softmax`, `layer_norm`, attention), record observed-vs-bound for the
operator (design §9) and open the PR with it listed.

### Task 8: Open the PR and run the review loop

1. `git push -u origin fix/metal-msl-fixup-element-type`
2. `gh pr create --base develop --head fix/metal-msl-fixup-element-type
   --title "fix(metal): MSL fix-up keeps binding element types; version the MSL cache key" --body-file <file>`
   — body from a quoted heredoc file: Finding 1 summary, the two tests
   watched fail, the per-suite table from Task 7 with each remaining
   failure mapped, and the design-doc link.
3. An `ia-moment` reviewer loop (agent `reviewer`, gpt-6.1-sol floor) to
   convergence. The reviewer runs no GPU suite while Task 7's runs are
   in flight; GPU work and review never overlap.
4. Hand off for the operator's merge. Do not merge.
