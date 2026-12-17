// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Metal GPU backend for Apple Silicon, delegating device/queue/buffer
//! ownership to [`zunesha::metal::MetalDevice`][zdm] (Phase 3 of the
//! staged Zunesha migration — mirrors the Vulkan backend's shape).
//!
//! Borsalino keeps the consumer half: naga WGSL→MSL translation, the
//! `_mslBufferSizes` ABI, pipeline compilation, dispatch encoding, and
//! epoch accounting around its own submissions. Zunesha owns the
//! MTLDevice, MTLCommandQueue, and every MTLBuffer (allocation,
//! storage-mode strategy, staging transfers, teardown quiescence).
//!
//! ## Raw surfaces used (Zunesha R4 contract)
//!
//! - [`MetalDevice::raw_device`] — MTLDevice for library/pipeline
//!   creation (retained borrow; never released here),
//! - [`MetalDevice::command_queue`] — the substrate's MTLCommandQueue
//!   (consumers dispatch on it; never create their own),
//! - [`MetalDevice::raw_buffer`] — the MTLBuffer behind a
//!   `zunesha::Buffer` for dispatch-time binding.
//!
//! Uses the `objc` crate for `msg_send!` dispatch on ARM64.
//!
//! ## Borsalino-owned Metal objects
//!
//! Three classes remain this backend's to manage (explicitly NOT the
//! substrate's): the `MTLComputePipelineState` products (owned +1 from
//! `new…`, released in `drop_pipeline`), the transient `_mslBufferSizes`
//! constants (owned +1 from `newBufferWithBytes` in `bind_buffer_sizes`,
//! released after `endEncoding` — Metal retains resources referenced by
//! encoded commands, so the early release is safe even for in-flight
//! async command buffers), and the transient `MTLCompileOptions` (owned
//! +1 from `new` in `compile_options`, released as soon as
//! `newLibraryWithSource` returns). Every library is compiled with fast
//! math disabled (`compile_options`).
//!
//! [zdm]: https://docs.rs/zunesha

use std::ffi::c_void;

use naga::back::msl;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use objc::runtime::Object;
use objc::{class, msg_send, sel, sel_impl};
use zunesha::Device as _;

use crate::{
    ComputePipeline, GpuBackend, GpuBuffer, GpuBufferView, GpuError, MemoryStrategy, Pulse, Result,
};

/// Map Borsalino's strategy onto the substrate's (identical shapes —
/// the strategy vocabulary is shared across backends).
fn to_zunesha_strategy(s: MemoryStrategy) -> zunesha::MemoryStrategy {
    match s {
        MemoryStrategy::Auto => zunesha::MemoryStrategy::Auto,
        MemoryStrategy::Unified => zunesha::MemoryStrategy::Unified,
        MemoryStrategy::DeviceLocal => zunesha::MemoryStrategy::DeviceLocal,
    }
}

// ═══════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════

/// Cast a raw Metal object pointer to `*const Object` for `msg_send!`.
unsafe fn obj(ptr: *mut c_void) -> *const Object {
    ptr as *const Object
}

/// Create an NSString from a Rust string. Returns an autoreleased
/// object — callers must NOT release it; the autorelease pool handles it.
unsafe fn nsstring(s: &str) -> *mut c_void {
    let c_str = std::ffi::CString::new(s).expect("string contains null byte");
    msg_send![class!(NSString), stringWithUTF8String: c_str.as_ptr()]
}

/// Read an NSString into a Rust String.
unsafe fn nsstring_read(ns: *mut c_void) -> String {
    // Safety: `ns` is an NSString (or null-checked before use).
    let utf8: *const std::ffi::c_char = unsafe { msg_send![obj(ns), UTF8String] };
    if utf8.is_null() {
        return "(null)".into();
    }
    unsafe { std::ffi::CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

/// `MTLCompileOptions` for every library Borsalino compiles: fast math
/// disabled (`setFastMathEnabled:NO`). Metal's default is fast math ON,
/// which returned NaN for `tanh(x ≥ 44.37)`, flushed signed zeros
/// (`tanh(x) = +0.0` for `|x| ≤ 2^-25`) and let a `12.0 / 6.0` mean leave
/// a residue after subtraction (Metal verification 2026-12, Finding 3).
///
/// # Ownership
///
/// Owned (+1 from `new`); the caller must `release` it after
/// `newLibraryWithSource` returns.
unsafe fn compile_options() -> *mut c_void {
    // Safety: `MTLCompileOptions` is a standard class — `new` returns an
    // owned instance and `setFastMathEnabled:` takes a BOOL.
    unsafe {
        let opts: *mut c_void = msg_send![class!(MTLCompileOptions), new];
        let _: () = msg_send![obj(opts), setFastMathEnabled: false];
        opts
    }
}

// ═══════════════════════════════════════════════════════════════════
// Internal Metal handles
// ═══════════════════════════════════════════════════════════════════

/// Internal state for a Metal compute pipeline, stored behind the opaque
/// `ComputePipeline.raw` pointer: the owned `MTLComputePipelineState` and
/// the naga buffer-sizes layout (see [`sizes_buffer_bindings`]).
struct MetalPipelineInner {
    /// Owned (+1 from `newComputePipelineState…`) pipeline state.
    pipeline: *mut c_void,
    /// Binding numbers of runtime-sized-array globals, in module
    /// declaration order — the field order of naga's synthesized
    /// `_mslBufferSizes` constant. Empty for kernels without runtime
    /// arrays (naga emits no sizes constant for those).
    sizes_bindings: Vec<u32>,
}

/// The owned `MTLComputePipelineState` behind a [`ComputePipeline`].
fn mtl_pipeline(raw: *mut c_void) -> *mut c_void {
    debug_assert!(!raw.is_null());
    // Safety: `raw` was produced by `Box::into_raw::<MetalPipelineInner>`
    // and remains valid while the pipeline is alive.
    unsafe { (*(raw as *const MetalPipelineInner)).pipeline }
}

fn drop_pipeline(raw: *mut c_void) {
    if !raw.is_null() {
        unsafe {
            // Safety: reclaim the box, release the owned state, drop layout.
            let inner = Box::from_raw(raw as *mut MetalPipelineInner);
            let _: () = msg_send![obj(inner.pipeline), release];
        }
    }
}

// ── MSL post-processing ──────────────────────────────────────────

/// First-line marker embedded in cached MSL carrying the buffer-sizes
/// layout (`// borsalino:sizes 0,1,2` — binding numbers in module
/// declaration order). Compilation caches without it are pre-header and
/// treated as misses.
const SIZES_HEADER_PREFIX: &str = "// borsalino:sizes ";
const SIZES_HEADER_ENTRY_SEP: &str = " fn ";

fn make_sizes_header(sizes_bindings: &[u32], entry_name: &str) -> String {
    let list = sizes_bindings
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("{SIZES_HEADER_PREFIX}{list}{SIZES_HEADER_ENTRY_SEP}{entry_name}")
}

/// Split a cached MSL into `(sizes_bindings, emitted_entry_name, body)`.
/// The entry name is the name naga EMITTED (which can differ from the
/// one the caller requested — see `emitted_entry_name`). A header
/// WITHOUT the entry field is legacy: it carries no trustworthy name,
/// and the caller treats it as a cache MISS (recompile and rewrite) —
/// the pre-fix compile wrote caches before the failing lookup, so
/// legacy residue can hold a renamed kernel under the requested name.
/// Returns `None` when the header is absent or malformed (cache
/// miss).
fn split_sizes_header(cached: &str) -> Option<(Vec<u32>, Option<&str>, &str)> {
    let first_line_end = cached.find('\n')?;
    let (first, rest) = cached.split_at(first_line_end);
    let rest = &rest[1..]; // drop the newline
    let list = first.strip_prefix(SIZES_HEADER_PREFIX)?;
    let (list, entry) = match list.split_once(SIZES_HEADER_ENTRY_SEP) {
        Some((sizes, name)) => (sizes, if name.is_empty() { None } else { Some(name) }),
        None => (list, None),
    };
    if list.is_empty() {
        return Some((Vec::new(), entry, rest));
    }
    let bindings = list
        .trim()
        .split(',')
        .map(|n| n.trim().parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()?;
    Some((bindings, entry, rest))
}

/// The MSL function name naga actually emitted for a requested WGSL
/// entry point. naga renames entry points whose names collide with MSL
/// reserved words — `main` is forbidden by the Metal Shading Language
/// Specification (§1.4.4 Restrictions) — so a kernel authored as
/// `fn main` (accepted by the Vulkan door, the most natural WGSL name)
/// compiles to a differently-named MSL kernel. The translation info
/// carries the emitted names, index-aligned with the module's entry
/// points.
///
/// An entry point whose translation FAILED returns the `EntryPointError`
/// rather than falling back to the requested name (r1 P1): a module can
/// legitimately contain entries named, say, `main` AND `main_`, in which
/// case the rename of `main` emits `main_` — a name that EXISTS in the
/// library but belongs to the WRONG kernel. Falling back to the
/// requested name in that case could silently bind another entry's
/// kernel; surfacing the error names the actual problem. Entry points
/// not present in the module keep the requested name (the library
/// lookup then fails with the established not-found error).
fn emitted_entry_name(
    module: &naga::Module,
    translation: &msl::TranslationInfo,
    requested: &str,
) -> Option<std::result::Result<String, msl::EntryPointError>> {
    module
        .entry_points
        .iter()
        .position(|ep| ep.name == requested)
        .and_then(|idx| translation.entry_point_names.get(idx))
        .map(|name| name.clone())
}

/// Cache directory: `$XDG_CACHE_HOME/borsalino`, else `~/.cache/borsalino`.
fn msl_cache_dir() -> std::path::PathBuf {
    std::env::var("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache")
        })
        .join("borsalino")
}

/// Format version of the on-disk MSL cache. Folded into
/// [`msl_cache_key`], so a cache written under another version is a
/// miss. Bump whenever the cached MSL's meaning changes — i.e. the
/// output of [`naga_msl_fixup`] — or stale MSL keeps being served for
/// the same WGSL. Compile options are not part of the key: both the
/// fresh and the cached path compile with [`compile_options`].
const MSL_CACHE_FORMAT_VERSION: u64 = 3;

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

/// Binding numbers of module globals carrying runtime-sized arrays, in
/// **module declaration order** — this is the field order of naga's
/// synthesized `struct _mslBufferSizes` (one `uint sizeN;` per such
/// global; `N` is the module-global index, and the fields are laid out in
/// module order — verified against naga 27's writer). Kernels translated
/// from WGSL `arrayLength` dereference that constant, so dispatch must
/// bind one **byte** size per entry, in THIS order, at the sizes slot.
///
/// Mirrors naga's `needs_array_length`: a global qualifies when its type
/// is a dynamic-sized array, or a struct whose LAST member is one (the
/// storage-buffer block shape).
fn sizes_buffer_bindings(module: &naga::Module) -> Vec<u32> {
    module
        .global_variables
        .iter()
        .filter(|(_, var)| match module.types[var.ty].inner {
            naga::TypeInner::Array {
                size: naga::ArraySize::Dynamic,
                ..
            } => true,
            naga::TypeInner::Struct { ref members, .. } => members.last().is_some_and(|m| {
                matches!(
                    module.types[m.ty].inner,
                    naga::TypeInner::Array {
                        size: naga::ArraySize::Dynamic,
                        ..
                    }
                )
            }),
            _ => false,
        })
        .filter_map(|(_, var)| var.binding.map(|b| b.binding))
        .collect()
}

/// Post-process naga-generated MSL into pointer-syntax parameters.
///
/// naga emits each runtime-sized storage array as a `typedef <T>
/// type_N[1];` alias used as `device type_N const& name` /
/// `device type_N& name`. This rewrites those parameters to
/// `device const <T>* name` / `device <T>* name`, carrying naga's own
/// element-type name from the typedef; an alias with no recorded typedef
/// is left exactly as emitted. It also normalises `metal::uint3` to
/// `uint3`, drops empty structs, and guards every runtime-array count
/// against an empty binding ([`guard_empty_runtime_arrays`]).
///
/// The rewrite exists because the reference-to-array form was reported to
/// crash pipeline creation on Metal 3. It must never change a binding's
/// type: rewriting every array to `float*` made `array<u32>` bindings
/// read back as `0u` (Metal verification 2026-12, Finding 1).
fn naga_msl_fixup(msl: &str) -> String {
    // Element type of each runtime-array alias: `typedef uint type_2[1];`
    // → `type_2` → `uint`.
    let element_types: std::collections::HashMap<&str, &str> = msl
        .lines()
        .filter_map(|line| array_typedef(line.trim()))
        .collect();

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

        // NOTE: the `_mslBufferSizes` struct and its `_buffer_sizes`
        // kernel parameter are KEPT — naga emits them unconditionally
        // (slot 30, per `sizes_buffer` in `compile`), and kernels using
        // `arrayLength` dereference them. The dispatch paths bind the
        // byte-size constant at slot 30 (`bind_buffer_sizes`). Stripping
        // them used to corrupt any arrayLength kernel's signature (the
        // macOS CI failure on the first cut of the batched-kernel guard).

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

    guard_empty_runtime_arrays(&out)
}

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

/// Guard every runtime-array **count** naga emitted against an empty
/// binding (Metal verification 2026-12, Finding 2).
///
/// naga writes `arrayLength(&a)` — and its pre-access bounds check —
/// as `1 + ` followed by the array's max index
/// `(_buffer_sizes.sizeN - O - S) / T` (`put_dynamic_array_max_index`,
/// naga 27; `N` is the module-global index, `O` the array's byte offset
/// inside its binding, `S` the element size, `T` the stride).
/// `_buffer_sizes.sizeN` is the binding's byte size as `uint`, so for a
/// 0-byte binding `0 - O - S` wraps and the count comes back huge
/// (2^30 for a bare `f32` array; 2^28 for
/// `vec3<f32>`/`vec4<f32>`, whose stride is 16; 2^29 for their `f16`
/// counterparts);
/// naga's own comment relies on WebGPU binding validation, which
/// Borsalino does not perform. Each such count becomes
///
/// ```text
/// ((_buffer_sizes.sizeN < (O + S)) ? 0u : 1 + (_buffer_sizes.sizeN - O - S) / T)
/// ```
///
/// which is naga's value whenever at least one element fits, and `0`
/// below that. The comparison runs before any subtraction, so nothing
/// wraps.
///
/// Only a `1 + ` directly followed by a well-formed max index is
/// rewritten, and only at a token boundary. On the left, the `1` must
/// not continue another token: the preceding character must not be
/// alphanumeric, `_`, `.`, `+`, or `-` — the `1` in `11 +` or `v1 +`
/// belongs to another token, and in `4.1 +`, `.1 +`, `1e+1 +`,
/// `1e-1 +` it belongs to a float literal. (Real naga emission only
/// places a count at the start of input or after whitespace or a
/// delimiter; binary operators are space-separated and unary operands
/// parenthesised, so excluding `+`/`-` rejects no real count.) The
/// stride's digit run must also end at a token boundary — a following
/// alphanumeric, `_`, or `.` (a numeric continuation, as in `/ 4.0`)
/// is not naga's emission.
/// A bare max index is not a count (naga emits one only under the
/// `Restrict` policy, which Borsalino never selects), and a remainder
/// that does not parse is left exactly as emitted — this pass never
/// guesses. `translation_guards_runtime_array_lengths` is what fails
/// loudly if a naga upgrade changes the emission.
fn guard_empty_runtime_arrays(msl: &str) -> String {
    const COUNT_PREFIX: &str = "1 + (_buffer_sizes.size";

    let mut out = String::with_capacity(msl.len());
    let mut rest = msl;
    while let Some(start) = rest.find(COUNT_PREFIX) {
        out.push_str(&rest[..start]);
        let tail = &rest[start + COUNT_PREFIX.len()..];
        // Token boundary BEFORE the `1`: `11 +` and `v1 +` are other
        // tokens whose last digit happens to precede ` + (`, and in
        // `4.1 +`, `.1 +`, `1e+1 +`, `1e-1 +` the `1` continues a float
        // literal (`.` and exponent signs are numeric continuations).
        let preceded_by_token = out
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-'));
        let guarded = if preceded_by_token {
            None
        } else {
            guarded_count(tail)
        };
        match guarded {
            Some((guarded, consumed)) => {
                out.push_str("((_buffer_sizes.size");
                out.push_str(&guarded);
                out.push(')');
                rest = &tail[consumed..];
            }
            None => {
                out.push_str(COUNT_PREFIX);
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `N - O - S) / T` (the text naga writes after
/// `1 + (_buffer_sizes.size`) → the guarded remainder (it repeats the
/// four numbers, so it is owned) and how much of `tail` it replaces.
/// Anything else is `None`.
fn guarded_count(tail: &str) -> Option<(String, usize)> {
    let (n, after) = decimal_digits(tail)?;
    let after = after.strip_prefix(" - ")?;
    let (o, after) = decimal_digits(after)?;
    let after = after.strip_prefix(" - ")?;
    let (s, after) = decimal_digits(after)?;
    let after = after.strip_prefix(") / ")?;
    let (t, after) = decimal_digits(after)?;
    // The stride's literal must end at a token boundary: a suffix, a
    // longer token, or a numeric continuation (`.`, as in `/ 4.0`) is
    // not naga's emission.
    if after
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return None;
    }
    Some((
        format!("{n} < ({o} + {s})) ? 0u : 1 + (_buffer_sizes.size{n} - {o} - {s}) / {t}"),
        tail.len() - after.len(),
    ))
}

/// Leading run of ASCII decimal digits → `(digits, remainder)`; `None`
/// when there is none.
fn decimal_digits(s: &str) -> Option<(&str, &str)> {
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    (end > 0).then(|| (&s[..end], &s[end..]))
}

// ═══════════════════════════════════════════════════════════════════
// WGSL → MSL translation (device-independent)
// ═══════════════════════════════════════════════════════════════════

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
    let module = wgsl::parse_str(wgsl_source).map_err(|e| GpuError::CompileFailed {
        entry: entry_point.into(),
        message: e.emit_to_string(wgsl_source),
    })?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&module)
        .map_err(|e| GpuError::CompileFailed {
            entry: entry_point.into(),
            message: e.emit_to_string(wgsl_source),
        })?;

    // Build resource binding map: @group(0) @binding(N) → buffer(N)
    let mut resources = msl::BindingMap::new();
    for (_, global) in module.global_variables.iter() {
        if let Some(ref binding) = global.binding {
            let mutable = matches!(
                global.space,
                naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE)
            );
            resources.insert(
                naga::ResourceBinding {
                    group: binding.group,
                    binding: binding.binding,
                },
                msl::BindTarget {
                    buffer: Some(binding.binding as msl::Slot),
                    texture: None,
                    sampler: None,
                    external_texture: None,
                    mutable,
                },
            );
        }
    }

    let entry_resources = msl::EntryPointResources {
        resources,
        push_constant_buffer: None,
        sizes_buffer: Some(30u8),
    };

    let mut msl_opts = msl::Options {
        fake_missing_bindings: false,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Unchecked,
            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
            ..Default::default()
        },
        ..Default::default()
    };
    msl_opts
        .per_entry_point_map
        .insert(entry_point.into(), entry_resources);

    let (mut msl_source, translation) =
        msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default()).map_err(
            |e| GpuError::CompileFailed {
                entry: entry_point.into(),
                message: format!("MSL emission failed: {e}"),
            },
        )?;

    // naga may have renamed the entry point (MSL reserves `main`,
    // section 1.4.4) — the library contains the EMITTED name, so that
    // is what must be looked up (and cached). A failed translation
    // for the requested entry point is an error, not a fallback; an
    // entry point absent from the module keeps the requested name
    // (the library lookup then fails with the established error).
    let emitted_entry = match emitted_entry_name(&module, &translation, entry_point) {
        None => entry_point.to_string(),
        Some(Err(e)) => {
            return Err(GpuError::CompileFailed {
                entry: entry_point.into(),
                message: format!("entry point '{entry_point}' cannot be translated to MSL: {e}"),
            });
        }
        Some(Ok(name)) => name,
    };

    // The naga buffer-sizes layout must be captured before MSL
    // emission (it is a property of the module, and the dispatch
    // paths bind per-pipeline layout entries — see
    // `sizes_buffer_bindings`).
    let sizes_bindings = sizes_buffer_bindings(&module);

    // Fix naga MSL for Metal 3 compatibility
    msl_source = naga_msl_fixup(&msl_source);

    Ok(TranslatedMsl {
        msl: msl_source,
        sizes_bindings,
        emitted_entry,
    })
}

// ═══════════════════════════════════════════════════════════════════
// MetalBackend
// ═══════════════════════════════════════════════════════════════════

/// Metal GPU backend for Apple Silicon, on the Zunesha substrate.
pub struct MetalBackend {
    /// The substrate device (owns MTLDevice + MTLCommandQueue + buffers).
    z: std::sync::Arc<zunesha::metal::MetalDevice>,
    /// Epoch tracker for GC safety — counts Borsalino's in-flight
    /// dispatches. Shared with async `Pulse`s so they cannot outlive it
    /// (review finding: a raw `&'a GpuEpochTracker` in `MetalPulseInner`
    /// could dangle). Consumer-side accounting, mirroring Vulkan — the
    /// substrate's own tracker is not wired to consumer dispatches.
    epoch: std::sync::Arc<crate::epoch::GpuEpochTracker>,
}

/// Contents function for substrate-backed buffers — returns the
/// [`SUBSTRATE_BUFFER_TAG`] sentinel instead of a raw `contents()`
/// pointer (reads go through the substrate's `read_buffer`, which needs
/// the device — and a Private buffer's `contents()` would be stale
/// staging anyway). Phase 3 removed the last Borsalino-allocated buffer
/// kind (every buffer is substrate-backed now); the tag survives as the
/// public `contents()` value for substrate buffers and as the
/// delegation marker the Phase-3 tests assert (mirroring Vulkan).
const SUBSTRATE_BUFFER_TAG: *const c_void = std::ptr::without_provenance::<c_void>(1);

fn contents_metal_zunesha_buffer(_raw: *mut c_void) -> *const c_void {
    SUBSTRATE_BUFFER_TAG
}

/// Drop function for substrate-backed buffers — reclaims the box; the
/// `zunesha::Buffer` inside drops and the substrate releases the
/// MTLBuffer (and any staging twin) under its own teardown discipline.
fn drop_metal_zunesha_buffer(raw: *mut c_void) {
    if !raw.is_null() {
        unsafe {
            drop(Box::from_raw(raw as *mut MetalZuneshaBufferInner));
        }
    }
}

/// Inner state for a substrate-backed [`GpuBuffer`].
struct MetalZuneshaBufferInner {
    /// The substrate buffer (owns the MTLBuffer + staging).
    zbuf: zunesha::Buffer,
    /// Device share — buffers must not outlive the substrate device
    /// (documented Zunesha invariant; mirrored from the Vulkan backend).
    _device: std::sync::Arc<zunesha::metal::MetalDevice>,
}

// Send/Sync: auto-derived — zunesha::Buffer is Send + Sync (upstream
// unsafe impls over its raw handles) and Arc<MetalDevice> likewise
// (review r2 P3: the redundant local impls are gone; safety lives in
// Zunesha's documented invariants).

impl MetalBackend {
    /// The substrate MTLBuffer behind a [`GpuBuffer`] for dispatch-time
    /// binding (Zunesha R4: consumers must not release it).
    fn buffer_handle(&self, buf: &GpuBuffer) -> *mut c_void {
        // Safety: `raw` was produced by `Box::into_raw::<MetalZuneshaBufferInner>`
        // by this backend and remains valid while the buffer is alive.
        let inner = unsafe { &*(buf.raw as *const MetalZuneshaBufferInner) };
        self.z.raw_buffer(&inner.zbuf)
    }

    /// Wrap a substrate buffer in Borsalino's opaque `GpuBuffer`.
    fn wrap_zunesha_buffer(
        &self,
        zbuf: zunesha::Buffer,
        len: usize,
        element_size: usize,
    ) -> GpuBuffer {
        GpuBuffer {
            raw: Box::into_raw(Box::new(MetalZuneshaBufferInner {
                zbuf,
                _device: std::sync::Arc::clone(&self.z),
            })) as *mut c_void,
            len,
            element_size,
            drop_fn: drop_metal_zunesha_buffer,
            contents_fn: contents_metal_zunesha_buffer,
        }
    }
}

/// Inner state for an async Metal dispatch [`Pulse`].
struct MetalPulseInner {
    cmd: *mut std::ffi::c_void,
    /// Owned share of the backend's tracker — the pulse may outlive the
    /// backend, so it must not borrow it (P1 review finding).
    epoch: std::sync::Arc<crate::epoch::GpuEpochTracker>,
    /// Tracks whether end_dispatch has been called (prevents double-decrement
    /// when wait() + drop() both fire).
    epoch_completed: std::sync::atomic::AtomicBool,
}

fn wait_metal_pulse(raw: *mut std::ffi::c_void) {
    if !raw.is_null() {
        let inner = unsafe { &*(raw as *const MetalPulseInner) };
        let _: () = unsafe { msg_send![obj(inner.cmd), waitUntilCompleted] };
        // Balance the begin_dispatch from dispatch_async.
        if !inner
            .epoch_completed
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            inner.epoch.end_dispatch();
        }
    }
}

fn drop_metal_pulse(raw: *mut std::ffi::c_void) {
    if !raw.is_null() {
        let inner = unsafe { Box::from_raw(raw as *mut MetalPulseInner) };
        unsafe {
            // Ensure GPU completes before releasing the command buffer.
            let _: () = msg_send![obj(inner.cmd), waitUntilCompleted];
            // Balance the begin_dispatch from dispatch_async (only if
            // wait() hasn't already done so).
            if !inner
                .epoch_completed
                .swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                inner.epoch.end_dispatch();
            }
            let _: () = msg_send![obj(inner.cmd), release];
        }
    }
}

/// Bind the naga `_mslBufferSizes` constant (slot 30 — must match
/// `sizes_buffer` in `compile`): one byte size per runtime-array global,
/// in the pipeline's **module declaration order** (the struct's field
/// order — naga 27 assigns `uint sizeN` per runtime-array global by
/// module-global index; review round 1 P1: binding order ≠ field order,
/// and the old fixed `[u32; 8]` truncated wider layouts).
///
/// Returns `None` (binding nothing) when the pipeline has no runtime-array
/// globals — naga emits no sizes constant for those kernels.
///
/// # Ownership
///
/// `newBufferWithBytes` is a `new…` method (+1 retain). The caller must
/// `release` the returned buffer after `endEncoding` — Metal retains
/// resources referenced by encoded commands in the command buffer, so the
/// release is safe even for async dispatches whose command buffers are
/// still in flight.
unsafe fn bind_buffer_sizes(
    dev: *mut std::ffi::c_void,
    encoder: *mut std::ffi::c_void,
    pipeline_raw: *mut std::ffi::c_void,
    byte_lens: &[u64],
) -> std::result::Result<Option<*mut std::ffi::c_void>, GpuError> {
    const SIZES_SLOT: u64 = 30;

    // Safety: `pipeline_raw` was produced by `Box::into_raw::<MetalPipelineInner>`
    // and remains valid while the pipeline is alive.
    let inner = unsafe { &*(pipeline_raw as *const MetalPipelineInner) };
    let layout: &[u32] = inner.sizes_bindings.as_slice();
    if layout.is_empty() {
        // Successful absence: this kernel has no runtime-array globals, so
        // naga emitted no sizes constant and there is nothing to bind.
        return Ok(None);
    }

    // One byte size per layout entry, in declaration order. Unbound
    // bindings contribute 0 (the kernel cannot validly use them). Each
    // entry is the VIEW's byte length — Metal bindings carry no range,
    // so naga's `_mslBufferSizes` constant is the only thing that tells
    // the shader the runtime-array length; a view must report its own
    // span, not the parent buffer's.
    let sizes: Vec<u32> = layout
        .iter()
        .map(|&binding| {
            byte_lens
                .get(binding as usize)
                .map(|&byte_len| byte_len as u32)
                .unwrap_or(0)
        })
        .collect();

    let buf: *mut std::ffi::c_void = unsafe {
        msg_send![
            obj(dev),
            newBufferWithBytes: sizes.as_ptr() as *const std::ffi::c_void
            length: (sizes.len() * std::mem::size_of::<u32>()) as u64
            options: 0u64
        ]
    };
    if buf.is_null() {
        return Err(GpuError::DispatchFailed {
            message: "failed to allocate _mslBufferSizes constant".into(),
        });
    }
    unsafe {
        let _: () = msg_send![obj(encoder), setBuffer: buf offset: 0u64 atIndex: SIZES_SLOT];
    }
    Ok(Some(buf))
}

/// Release a sizes buffer previously returned by [`bind_buffer_sizes`].
/// `None` (kernel without a sizes constant) releases nothing.
unsafe fn release_sizes_buffer(buf: Option<*mut std::ffi::c_void>) {
    if let Some(buf) = buf {
        if !buf.is_null() {
            unsafe {
                let _: () = msg_send![obj(buf), release];
            }
        }
    }
}

impl GpuBackend for MetalBackend {
    fn init() -> Result<Self> {
        Self::init_with_strategy(MemoryStrategy::Auto)
    }

    fn init_with_strategy(strategy: MemoryStrategy) -> Result<Self> {
        let z = zunesha::metal::MetalDevice::init_with_strategy(to_zunesha_strategy(strategy))
            .map_err(|e| GpuError::InitFailed(format!("zunesha device init: {e}")))?;
        Ok(Self {
            z: std::sync::Arc::new(z),
            epoch: std::sync::Arc::new(crate::epoch::GpuEpochTracker::new()),
        })
    }

    fn compile(&self, entry_point: &str, wgsl_source: &str) -> Result<ComputePipeline> {
        let TranslatedMsl {
            msl: msl_source,
            sizes_bindings,
            emitted_entry,
        } = translate_wgsl(entry_point, wgsl_source)?;

        // Best-effort disk cache (completes compile_cached's design — the
        // MSL carries the sizes header so the layout round-trips).
        {
            let dir = msl_cache_dir();
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!(
                "{entry_point}_{:016x}.msl",
                msl_cache_key(wgsl_source)
            ));
            let _ = std::fs::write(
                &path,
                format!(
                    "{}\n{}",
                    make_sizes_header(&sizes_bindings, &emitted_entry),
                    msl_source
                ),
            );
        }

        let dev = self.z.raw_device();

        unsafe {
            // Step 1: MTLLibrary from source
            let ns_src = nsstring(&msl_source);
            let mut err: *mut c_void = std::ptr::null_mut();
            let opts = compile_options();
            let library: *mut c_void = msg_send![
                dev as *const objc::runtime::Object,
                newLibraryWithSource: ns_src
                options: opts
                error: &mut err
            ];
            // The library is built; the options are no longer referenced.
            let _: () = msg_send![obj(opts), release];

            if library.is_null() {
                let msg = if !err.is_null() {
                    let desc: *mut c_void =
                        msg_send![err as *const objc::runtime::Object, localizedDescription];
                    let s = nsstring_read(desc);
                    // (err/perr is an autoreleased out-param — the pool owns it)
                    s
                } else {
                    "unknown compilation error".into()
                };
                return Err(GpuError::CompileFailed {
                    entry: entry_point.into(),
                    message: msg,
                });
            }

            // Step 2: MTLFunction — by the EMITTED name (see
            // `emitted_entry_name`; for un-renamed entry points this is
            // exactly `entry_point`).
            let ns_entry = nsstring(&emitted_entry);
            let func: *mut c_void =
                msg_send![library as *const objc::runtime::Object, newFunctionWithName: ns_entry];

            if func.is_null() {
                let _: () = msg_send![library as *const objc::runtime::Object, release];
                return Err(GpuError::PipelineFailed {
                    entry: entry_point.into(),
                    message: format!(
                        "function '{entry_point}' (emitted as '{emitted_entry}') not found in compiled library"
                    ),
                });
            }

            // Step 3: MTLComputePipelineState via descriptor path
            let desc: *mut c_void = msg_send![class!(MTLComputePipelineDescriptor), new];
            let _: () = msg_send![desc as *const objc::runtime::Object, setComputeFunction: func];
            let mut perr: *mut c_void = std::ptr::null_mut();
            let pipeline: *mut c_void = msg_send![
                dev as *const objc::runtime::Object,
                newComputePipelineStateWithDescriptor: desc
                options: 0u64
                reflection: std::ptr::null_mut::<c_void>()
                error: &mut perr
            ];

            if pipeline.is_null() {
                let msg = if !perr.is_null() {
                    let desc: *mut c_void = msg_send![obj(perr), localizedDescription];
                    let s = nsstring_read(desc);
                    // (err/perr is an autoreleased out-param — the pool owns it)
                    s
                } else {
                    "unknown pipeline error".into()
                };
                // desc is +1 from `new` — the failure path used to leak
                // it (review finding). func/library are also +1.
                let _: () = msg_send![obj(desc), release];
                let _: () = msg_send![obj(func), release];
                let _: () = msg_send![obj(library), release];
                return Err(GpuError::PipelineFailed {
                    entry: entry_point.into(),
                    message: msg,
                });
            }

            // Release intermediates (desc may be retained by the pipeline)
            // `new` returns a retained object — release our reference.
            let _: () = msg_send![obj(desc), release];
            let _: () = msg_send![obj(func), release];
            let _: () = msg_send![obj(library), release];

            Ok(ComputePipeline {
                raw: Box::into_raw(Box::new(MetalPipelineInner {
                    pipeline,
                    sizes_bindings,
                })) as *mut c_void,
                drop_fn: drop_pipeline,
            })
        }
    }

    fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer> {
        let zbuf = self
            .z
            .create_buffer(data)
            .map_err(|e| GpuError::BufferCreationFailed {
                message: format!("zunesha create_buffer: {e}"),
            })?;
        Ok(self.wrap_zunesha_buffer(zbuf, data.len(), std::mem::size_of::<T>()))
    }

    fn create_buffer_uninit<T: bytemuck::Pod>(&self, len: usize) -> Result<GpuBuffer> {
        let zbuf =
            self.z
                .create_buffer_uninit::<T>(len)
                .map_err(|e| GpuError::BufferCreationFailed {
                    message: format!("zunesha create_buffer_uninit: {e}"),
                })?;
        Ok(self.wrap_zunesha_buffer(zbuf, len, std::mem::size_of::<T>()))
    }

    /// Phase 3 (mirrors the Vulkan §5.1 contract): delegates to the
    /// substrate's forced Private + persistent-staging path — no silent
    /// Shared fallback, exactly matching the Vulkan backend's
    /// post-0.1.1 contract.
    fn create_device_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer> {
        let zbuf =
            self.z
                .create_device_buffer(data)
                .map_err(|e| GpuError::BufferCreationFailed {
                    message: format!("zunesha create_device_buffer: {e}"),
                })?;
        Ok(self.wrap_zunesha_buffer(zbuf, data.len(), std::mem::size_of::<T>()))
    }

    fn create_device_buffer_uninit<T: bytemuck::Pod>(&self, len: usize) -> Result<GpuBuffer> {
        let zbuf = self.z.create_device_buffer_uninit::<T>(len).map_err(|e| {
            GpuError::BufferCreationFailed {
                message: format!("zunesha create_device_buffer_uninit: {e}"),
            }
        })?;
        Ok(self.wrap_zunesha_buffer(zbuf, len, std::mem::size_of::<T>()))
    }

    fn dispatch(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_ex(pipeline, buffers, workgroups, (256, 1, 1))
    }

    fn dispatch_ex(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
        _threads_per_group: (u32, u32, u32),
    ) -> Result<()> {
        // Scoped autorelease pool: the command buffer and encoder are
        // autoreleased (+0) objc objects; without a pool on a plain Rust
        // worker thread they would never be reclaimed (and with one owned
        // by someone else, reclaimed at that pool's whim). Draining per
        // dispatch bounds them deterministically (P2 review finding).
        objc::rc::autoreleasepool(|| unsafe {
            let cmd: *mut c_void = msg_send![obj(self.z.command_queue()), commandBuffer];
            if cmd.is_null() {
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLCommandBuffer".into(),
                });
            }

            let encoder: *mut c_void = msg_send![obj(cmd), computeCommandEncoder];
            if encoder.is_null() {
                // cmd is autoreleased — do not release it here.
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLComputeCommandEncoder".into(),
                });
            }

            // Set pipeline
            let _: () =
                msg_send![obj(encoder), setComputePipelineState: mtl_pipeline(pipeline.raw)];

            // Bind user buffers
            let byte_lens: Vec<u64> = buffers
                .iter()
                .map(|g| (g.len * g.element_size) as u64)
                .collect();
            for (i, buf) in buffers.iter().enumerate() {
                let _: () = msg_send![
                    obj(encoder),
                    setBuffer: self.buffer_handle(buf)
                    offset: 0u64
                    atIndex: i as u64
                ];
            }

            // Bind the naga buffer-sizes constant (arrayLength support).
            // Ok(None) = kernel has no sizes constant; only allocation
            // failure is an error here.
            let sizes_buf =
                bind_buffer_sizes(self.z.raw_device(), encoder, pipeline.raw, &byte_lens)?;

            // Dispatch
            let _: () = msg_send![
                obj(encoder),
                dispatchThreadgroups: (workgroups.0 as u64, workgroups.1 as u64, workgroups.2 as u64)
                threadsPerThreadgroup: (_threads_per_group.0 as u64, _threads_per_group.1 as u64, _threads_per_group.2 as u64)
            ];

            // Finish
            let _: () = msg_send![obj(encoder), endEncoding];
            // Encoded resources are retained by the command buffer — the
            // sizes buffer can go now (objc ownership rule: new → release).
            release_sizes_buffer(sizes_buf);

            self.epoch.begin_dispatch();

            let _: () = msg_send![obj(cmd), commit];
            let _: () = msg_send![obj(cmd), waitUntilCompleted];

            self.epoch.end_dispatch();

            // `commandBuffer` returns an autoreleased object — this pool
            // owns it; no explicit release (the old release was the
            // over-release that SIGSEGV'd at drain).
            Ok(())
        })

        // The sync path waits for completion inside the pool, so nothing
        // escapes it.
    }

    fn dispatch_async(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
    ) -> Result<Pulse> {
        // Scoped pool: bounds the encoder and any intermediates. The
        // command buffer deliberately ESCAPES this pool — the explicit
        // retain below (+1) owns it past the drain, balanced by the
        // release in wait_metal_pulse / drop_metal_pulse.
        objc::rc::autoreleasepool(|| unsafe {
            let cmd: *mut c_void = msg_send![obj(self.z.command_queue()), commandBuffer];
            if cmd.is_null() {
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLCommandBuffer".into(),
                });
            }

            let encoder: *mut c_void = msg_send![obj(cmd), computeCommandEncoder];
            if encoder.is_null() {
                // cmd is autoreleased — do not release it here.
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLComputeCommandEncoder".into(),
                });
            }

            let _: () =
                msg_send![obj(encoder), setComputePipelineState: mtl_pipeline(pipeline.raw)];

            let byte_lens: Vec<u64> = buffers
                .iter()
                .map(|g| (g.len * g.element_size) as u64)
                .collect();
            for (i, buf) in buffers.iter().enumerate() {
                let _: () = msg_send![
                    obj(encoder),
                    setBuffer: self.buffer_handle(buf)
                    offset: 0u64
                    atIndex: i as u64
                ];
            }

            // Bind the naga buffer-sizes constant (arrayLength support).
            // Ok(None) = kernel has no sizes constant; only allocation
            // failure is an error here.
            let sizes_buf =
                bind_buffer_sizes(self.z.raw_device(), encoder, pipeline.raw, &byte_lens)?;

            let _: () = msg_send![
                obj(encoder),
                dispatchThreadgroups: (workgroups.0 as u64, workgroups.1 as u64, workgroups.2 as u64)
                threadsPerThreadgroup: (256u64, 1u64, 1u64)
            ];

            let _: () = msg_send![obj(encoder), endEncoding];
            // Encoded resources are retained by the (async) command buffer
            // until it completes — release our +1 now.
            release_sizes_buffer(sizes_buf);

            self.epoch.begin_dispatch();

            let _: () = msg_send![obj(cmd), commit];

            // +1 retain: the command buffer escapes the pool scope.
            // Balanced by the release in wait_metal_pulse /
            // drop_metal_pulse.
            let _: () = msg_send![obj(cmd), retain];

            // Store command buffer in Pulse; wait+release on demand.
            // The epoch tracker is shared (Arc) — the pulse owns a
            // reference and cannot dangle if the backend is dropped first.
            let inner = Box::new(MetalPulseInner {
                cmd,
                epoch: std::sync::Arc::clone(&self.epoch),
                epoch_completed: std::sync::atomic::AtomicBool::new(false),
            });

            Ok(Pulse {
                raw: Box::into_raw(inner) as *mut std::ffi::c_void,
                wait_fn: wait_metal_pulse,
                drop_fn: drop_metal_pulse,
            })
        })
    }

    /// Delegates to the substrate: `Private`-storage buffers (the
    /// `DeviceLocal` strategy and `create_device_buffer` products) are
    /// only readable through the substrate's staging-blit path — a raw
    /// `contents()` read would return stale staging bytes.
    fn dispatch_v_ex(
        &self,
        pipeline: &ComputePipeline,
        views: &[GpuBufferView<'_>],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<()> {
        // Mirror of `dispatch_ex` with view bindings: each binding points
        // into its PARENT buffer at the view's byte offset, and the
        // naga buffer-sizes constant reports the VIEW's byte length (the
        // shader-visible runtime-array length). Metal takes the offset
        // directly on `setBuffer`.
        //
        // Alignment gate (before any GPU work): Metal's documented floor
        // for storage-buffer binding offsets is 4 bytes. Unlike Vulkan
        // there is no queryable device limit, so the check is the
        // conservative documented floor — and it is NOT implied by
        // element alignment alone: a `u8` buffer mints 1-byte-aligned
        // view offsets, which this rejects (r1 P1).
        for (i, view) in views.iter().enumerate() {
            if view.offset_bytes() % 4 != 0 {
                return Err(GpuError::InvalidBinding {
                    message: format!(
                        "view binding {i}: offset {} bytes violates Metal's 4-byte storage-buffer offset alignment floor",
                        view.offset_bytes()
                    ),
                });
            }
        }
        objc::rc::autoreleasepool(|| unsafe {
            let cmd: *mut c_void = msg_send![obj(self.z.command_queue()), commandBuffer];
            if cmd.is_null() {
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLCommandBuffer".into(),
                });
            }

            let encoder: *mut c_void = msg_send![obj(cmd), computeCommandEncoder];
            if encoder.is_null() {
                // cmd is autoreleased — do not release it here.
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLComputeCommandEncoder".into(),
                });
            }

            // Set pipeline
            let _: () =
                msg_send![obj(encoder), setComputePipelineState: mtl_pipeline(pipeline.raw)];

            // Bind user buffers at VIEW OFFSETS. The offset and the
            // length are SEPARATE values — the first form of this loop
            // bound the view's byte LENGTH as the offset (r1 P1).
            let byte_lens: Vec<u64> = views.iter().map(|v| v.len_bytes()).collect();
            for (i, view) in views.iter().enumerate() {
                let _: () = msg_send![
                    obj(encoder),
                    setBuffer: self.buffer_handle(view.buffer())
                    offset: view.offset_bytes()
                    atIndex: i as u64
                ];
            }

            // Bind the naga buffer-sizes constant (arrayLength support),
            // with each binding reporting the VIEW's byte length.
            let sizes_buf =
                bind_buffer_sizes(self.z.raw_device(), encoder, pipeline.raw, &byte_lens)?;

            // Dispatch
            let _: () = msg_send![
                obj(encoder),
                dispatchThreadgroups: (workgroups.0 as u64, workgroups.1 as u64, workgroups.2 as u64)
                threadsPerThreadgroup: (threads_per_group.0 as u64, threads_per_group.1 as u64, threads_per_group.2 as u64)
            ];

            // Finish
            let _: () = msg_send![obj(encoder), endEncoding];
            // Encoded resources are retained by the command buffer — the
            // sizes buffer can go now (objc ownership rule: new → release).
            release_sizes_buffer(sizes_buf);

            self.epoch.begin_dispatch();

            let _: () = msg_send![obj(cmd), commit];
            let _: () = msg_send![obj(cmd), waitUntilCompleted];

            self.epoch.end_dispatch();

            // `commandBuffer` returns an autoreleased object — this pool
            // drain releases it.
            Ok(())
        })
    }

    fn read_buffer<T: bytemuck::Pod>(&self, buffer: &GpuBuffer) -> Result<Vec<T>> {
        // Safety: `raw` was produced by `Box::into_raw::<MetalZuneshaBufferInner>`
        // by this backend and remains valid while the buffer is alive.
        let inner = unsafe { &*(buffer.raw as *const MetalZuneshaBufferInner) };
        self.z
            .read_buffer::<T>(&inner.zbuf)
            .map_err(|e| GpuError::BufferReadFailed {
                message: format!("zunesha read_buffer: {e}"),
            })
    }

    fn timestamp(&self) -> Result<u64> {
        // CPU monotonic timestamp in nanoseconds.
        // On unified memory (Apple Silicon), GPU execution time closely
        // tracks CPU wall time. For Metal GPU-accurate timestamps,
        // use MTLCommandBuffer.gpuEndTime (requires command buffer liftetime).
        Ok(std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64)
    }

    fn compile_cached(&self, entry_point: &str, wgsl_source: &str) -> Result<ComputePipeline> {
        let cache_dir = msl_cache_dir();
        let _ = std::fs::create_dir_all(&cache_dir);
        let cache_path = cache_dir.join(format!(
            "{entry_point}_{:016x}.msl",
            msl_cache_key(wgsl_source)
        ));

        if let Ok(cached_msl) = std::fs::read_to_string(&cache_path) {
            // The first line must carry the sizes header (see
            // `SIZES_HEADER_PREFIX`) — caches without it predate
            // arrayLength support and are treated as misses.
            //
            // A header WITHOUT the emitted-entry field is ALSO a miss
            // (r1 P1): the pre-fix compile wrote the cache BEFORE the
            // function lookup failed, so a failed `fn main` compile
            // left a legacy-header cache whose body holds the renamed
            // kernel — loading it with the requested name would keep
            // failing forever. A miss recompiles and REWRITES the
            // cache in the current format.
            if let Some((sizes_bindings, Some(emitted), body)) = split_sizes_header(&cached_msl) {
                if !body.is_empty() {
                    return self.compile_msl(
                        entry_point,
                        body,
                        sizes_bindings,
                        &emitted.to_string(),
                    );
                }
            }
        }

        // Cache miss: compile normally
        let pipeline = self.compile(entry_point, wgsl_source)?;
        // MSL is generated internally by compile() — can't easily extract.
        // For now, cache miss compiles fresh each time.
        Ok(pipeline)
    }

    fn dispatch_many(&self, dispatches: &[crate::DispatchSpec<'_>]) -> Result<()> {
        if dispatches.is_empty() {
            return Ok(());
        }

        // Scoped autorelease pool — same ownership discipline as
        // dispatch_ex (P2 review finding).
        objc::rc::autoreleasepool(|| unsafe {
            let cmd: *mut c_void = msg_send![obj(self.z.command_queue()), commandBuffer];
            if cmd.is_null() {
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLCommandBuffer".into(),
                });
            }

            let encoder: *mut c_void = msg_send![obj(cmd), computeCommandEncoder];
            if encoder.is_null() {
                // cmd is autoreleased — do not release it here.
                return Err(GpuError::DispatchFailed {
                    message: "failed to create MTLComputeCommandEncoder".into(),
                });
            }

            // Sizes buffers (one per spec) — released after endEncoding.
            let mut sizes_bufs: Vec<Option<*mut c_void>> = Vec::with_capacity(dispatches.len());

            for spec in dispatches {
                // Set pipeline
                let _: () = msg_send![
                    obj(encoder),
                    setComputePipelineState: mtl_pipeline(spec.pipeline.raw)
                ];

                // Bind buffers
                let byte_lens: Vec<u64> = spec
                    .buffers
                    .iter()
                    .map(|g| (g.len * g.element_size) as u64)
                    .collect();
                for (i, buf) in spec.buffers.iter().enumerate() {
                    let _: () = msg_send![
                        obj(encoder),
                        setBuffer: self.buffer_handle(buf)
                        offset: 0u64
                        atIndex: i as u64
                    ];
                }

                // Bind the naga buffer-sizes constant (arrayLength
                // support) — one per spec; slot 30 is overwritten per
                // dispatch, matching the encoder's sequential encoding.
                // Ok(None) = spec kernel has no sizes constant; release
                // handles absence as a no-op. On failure, release every
                // sizes buffer collected so far before propagating — the
                // final release loop is bypassed by `?` (review r3 P2).
                let sizes_buf = match bind_buffer_sizes(
                    self.z.raw_device(),
                    encoder,
                    spec.pipeline.raw,
                    &byte_lens,
                ) {
                    Ok(sb) => sb,
                    Err(e) => {
                        for sb in sizes_bufs.drain(..) {
                            release_sizes_buffer(sb);
                        }
                        return Err(e);
                    }
                };
                sizes_bufs.push(sizes_buf);

                // Dispatch
                let _: () = msg_send![
                    obj(encoder),
                    dispatchThreadgroups: (
                        spec.workgroups.0 as u64,
                        spec.workgroups.1 as u64,
                        spec.workgroups.2 as u64,
                    )
                    threadsPerThreadgroup: (
                        spec.threads_per_group.0 as u64,
                        spec.threads_per_group.1 as u64,
                        spec.threads_per_group.2 as u64,
                    )
                ];
            }

            let _: () = msg_send![obj(encoder), endEncoding];
            // Encoded resources are retained by the command buffer —
            // release our +1s now.
            for sb in sizes_bufs {
                release_sizes_buffer(sb);
            }

            self.epoch.begin_dispatch();

            let _: () = msg_send![obj(cmd), commit];
            let _: () = msg_send![obj(cmd), waitUntilCompleted];

            self.epoch.end_dispatch();

            // autoreleased command buffer — owned by this pool's drain.
            Ok(())
        })

        // Sync path: everything completed inside the pool.
    }

    fn in_flight(&self) -> u64 {
        self.epoch.in_flight()
    }
}

// ═══════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════

// ── Inherent methods (not part of the GpuBackend trait) ─────────────

impl MetalBackend {
    /// Compile pre-generated MSL directly (skips naga).
    fn compile_msl(
        &self,
        entry_point: &str,
        msl_source: &str,
        sizes_bindings: Vec<u32>,
        emitted_entry: &str,
    ) -> Result<ComputePipeline> {
        let dev = self.z.raw_device();

        unsafe {
            let ns_src = nsstring(msl_source);
            let mut err: *mut c_void = std::ptr::null_mut();
            let opts = compile_options();
            let library: *mut c_void = msg_send![
                dev as *const Object,
                newLibraryWithSource: ns_src
                options: opts
                error: &mut err
            ];
            // The library is built; the options are no longer referenced.
            let _: () = msg_send![obj(opts), release];

            if library.is_null() {
                let msg = if !err.is_null() {
                    let desc: *mut c_void = msg_send![err as *const Object, localizedDescription];
                    let s = nsstring_read(desc);
                    // (err/perr is an autoreleased out-param — the pool owns it)
                    s
                } else {
                    "unknown compilation error".into()
                };
                return Err(GpuError::CompileFailed {
                    entry: entry_point.into(),
                    message: msg,
                });
            }

            // The library contains the EMITTED name (empty = a caller
            // that predates the rename handling: fall back).
            let lookup = if emitted_entry.is_empty() {
                entry_point
            } else {
                emitted_entry
            };
            let ns_entry = nsstring(lookup);
            let func: *mut c_void =
                msg_send![library as *const Object, newFunctionWithName: ns_entry];

            if func.is_null() {
                let _: () = msg_send![library as *const Object, release];
                return Err(GpuError::PipelineFailed {
                    entry: entry_point.into(),
                    message: format!(
                        "function '{entry_point}' (emitted as '{lookup}') not found in compiled library"
                    ),
                });
            }

            let desc: *mut c_void = msg_send![class!(MTLComputePipelineDescriptor), new];
            let _: () = msg_send![desc as *const Object, setComputeFunction: func];
            let mut perr: *mut c_void = std::ptr::null_mut();
            let pipeline: *mut c_void = msg_send![
                dev as *const Object,
                newComputePipelineStateWithDescriptor: desc
                options: 0u64
                reflection: std::ptr::null_mut::<c_void>()
                error: &mut perr
            ];

            if pipeline.is_null() {
                let msg = if !perr.is_null() {
                    let desc: *mut c_void = msg_send![perr as *const Object, localizedDescription];
                    let s = nsstring_read(desc);
                    // (err/perr is an autoreleased out-param — the pool owns it)
                    s
                } else {
                    "unknown pipeline error".into()
                };
                // desc is +1 from `new` — the failure path used to leak
                // it (review finding). func/library are also +1.
                let _: () = msg_send![obj(desc), release];
                let _: () = msg_send![obj(func), release];
                let _: () = msg_send![obj(library), release];
                return Err(GpuError::PipelineFailed {
                    entry: entry_point.into(),
                    message: msg,
                });
            }

            // `new` returns a retained object — release our reference.
            let _: () = msg_send![obj(desc), release];
            let _: () = msg_send![obj(func), release];
            let _: () = msg_send![obj(library), release];

            Ok(ComputePipeline {
                raw: Box::into_raw(Box::new(MetalPipelineInner {
                    pipeline,
                    sizes_bindings,
                })) as *mut c_void,
                drop_fn: drop_pipeline,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── CPU-only: naga buffer-sizes layout (review round 1, P1) ─────────

    /// The sizes constant's field order is MODULE DECLARATION ORDER, not
    /// binding order — a kernel declaring binding 1 before binding 0 must
    /// produce layout `[1, 0]`, or dispatch binds the wrong byte sizes and
    /// arrayLength guards mis-guard.
    #[test]
    fn sizes_bindings_follow_declaration_order_not_binding_order() {
        let wgsl = r#"
@group(0) @binding(1) var<storage, read> second: array<f32>;
@group(0) @binding(0) var<storage, read_write> first: array<f32>;

@compute @workgroup_size(4)
fn k(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&first)) { return; }
    first[gid.x] = second[gid.x];
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        assert_eq!(sizes_buffer_bindings(&module), vec![1, 0]);
    }

    /// Struct-typed storage blocks (last member = dynamic array) qualify
    /// too, and fixed-size arrays do not.
    #[test]
    fn sizes_bindings_cover_struct_blocks_and_skip_fixed_arrays() {
        let wgsl = r#"
struct Block { prefix: u32, tail: array<f32>, };
struct Fixed { data: array<f32, 4>, };

@group(0) @binding(0) var<storage, read_write> block: Block;
@group(0) @binding(1) var<storage, read> fixed: Fixed;
@group(0) @binding(2) var<storage, read> plain: array<f32>;

@compute @workgroup_size(4)
fn k(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&plain)) { return; }
    block.tail[gid.x] = plain[gid.x] + fixed.data[gid.x % 4u];
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        // block (struct with dynamic tail) and plain qualify; fixed does not.
        assert_eq!(sizes_buffer_bindings(&module), vec![0, 2]);
    }

    /// The cached-MSL sizes header round-trips exactly — layout AND the
    /// emitted entry name — and caches without it are treated as misses
    /// (pre-header caches predate the layout).
    #[test]
    fn sizes_header_round_trips() {
        for layout in [Vec::new(), vec![0u32], vec![1, 0], vec![3, 1, 0, 2]] {
            let body = "// language: metal1.0\nkernel void k() {}\n";
            let cached = format!("{}\n{}", make_sizes_header(&layout, "k"), body);
            let (parsed, entry, rest) = split_sizes_header(&cached).unwrap();
            assert_eq!(parsed, layout);
            assert_eq!(entry, Some("k"));
            assert_eq!(rest, body);
        }
        // Pre-entry-field caches (the #77-era format) still parse; the
        // caller falls back to the requested name.
        let legacy = "// borsalino:sizes 1,0\nkernel void k() {}\n";
        let (parsed, entry, rest) = split_sizes_header(legacy).unwrap();
        assert_eq!(parsed, vec![1, 0]);
        assert_eq!(entry, None);
        assert_eq!(rest, "kernel void k() {}\n");
        assert!(split_sizes_header("// language: metal1.0\nno header").is_none());
    }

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
        assert_eq!(line(1), ", device const metal::float2* pairs [[buffer(1)]]");
        assert_eq!(line(2), ", device uint* out [[buffer(2)]]");
        assert_eq!(line(3), ", device const float* xs [[buffer(3)]]");
        assert!(
            !t.msl.contains("type_"),
            "recorded typedef aliases must not survive:\n{}",
            t.msl
        );
    }

    /// naga renames MSL-reserved entry-point names: `main` is forbidden
    /// by the Metal Shading Language Specification (section 1.4.4), so a
    /// WGSL `fn main` emits a differently-named MSL kernel — and the
    /// translation info carries the emitted name. A non-reserved name
    /// passes through unchanged. (The compile path must look up the
    /// emitted name — pinned at runtime by
    /// `main_entry_point_compiles_and_runs`.)
    #[test]
    fn naga_renames_msl_reserved_entry_points() {
        for (entry, expect_rename) in [("main", true), ("add_one", false)] {
            let wgsl = format!(
                "@group(0) @binding(0) var<storage, read> input: array<f32>;\n@group(0) @binding(1) var<storage, read_write> output: array<f32>;\n@compute @workgroup_size(64)\nfn {entry}(@builtin(global_invocation_id) id: vec3<u32>) {{\n    if (id.x >= arrayLength(&input)) {{ return; }}\n    output[id.x] = input[id.x];\n}}"
            );
            let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
            let info = validator.validate(&module).unwrap();
            let mut msl_opts = msl::Options::default();
            msl_opts
                .per_entry_point_map
                .insert(entry.into(), msl::EntryPointResources::default());
            let (source, translation) =
                msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default())
                    .unwrap();
            let Some(Ok(emitted)) = emitted_entry_name(&module, &translation, entry) else {
                panic!("entry point '{entry}' must resolve to an emitted name");
            };
            if expect_rename {
                assert_ne!(emitted, "main", "naga must rename the MSL-reserved 'main'");
                assert!(
                    source.contains(&format!("void {emitted}(")),
                    "emitted name {emitted} must appear in the MSL body"
                );
            } else {
                assert_eq!(emitted, "add_one");
            }
        }
        // Unknown entry points resolve to None — the caller keeps the
        // requested name and the library lookup fails with the
        // established error.
        let wgsl = "@compute @workgroup_size(64)\nfn real(@builtin(global_invocation_id) id: vec3<u32>) {}";
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        let info = validator.validate(&module).unwrap();
        let (.., translation) =
            msl::write_string(&module, &info, &Default::default(), &Default::default()).unwrap();
        assert_eq!(emitted_entry_name(&module, &translation, "nope"), None);

        // r1 P1 regression: a module with BOTH `main` and `main_` entry
        // points. Two sub-cases, both modeled on the reviewer's
        // reproduction:
        //
        // (a) BARE entry points (no bindings): both translate fine and
        // the namer keeps the emitted names UNIQUE — `main` renames to
        // `main_`, so `main_` must rename to something else (`main_1`).
        // Each entry resolves to its OWN emitted name.
        let wgsl = "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {}\n@compute @workgroup_size(64)\nfn main_(@builtin(global_invocation_id) id: vec3<u32>) {}";
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        let info = validator.validate(&module).unwrap();
        let (.., translation) =
            msl::write_string(&module, &info, &Default::default(), &Default::default()).unwrap();
        let Some(Ok(a)) = emitted_entry_name(&module, &translation, "main") else {
            panic!("bare 'main' must resolve");
        };
        let Some(Ok(b)) = emitted_entry_name(&module, &translation, "main_") else {
            panic!("bare 'main_' must resolve");
        };
        assert_ne!(a, b, "emitted names must be unique: {a:?} vs {b:?}");
        assert_eq!(a, "main_", "the rename of 'main' takes 'main_'");
        assert_eq!(b, "main_1", "'main_' is displaced to 'main_1'");

        // (b) BOUND entry points, borsalino's option shape
        // (`fake_missing_bindings: false` — the default is TRUE, which
        // fakes targets for missing bindings and resolves everything):
        // per-entry resources for `main` ONLY, so `main_`'s translation
        // FAILS (its sizes-buffer resolution misses) — the resolver must
        // SURFACE the error, never fall back to the requested name. The
        // fallback would look up `main_`, a name that EXISTS in the
        // library (emitted for `main`) and would silently bind the
        // WRONG kernel.
        let wgsl = "@group(0) @binding(0) var<storage, read_write> buf: array<f32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) { if (id.x >= arrayLength(&buf)) { return; } buf[id.x] = 0.0; }\n@compute @workgroup_size(64)\nfn main_(@builtin(global_invocation_id) id: vec3<u32>) { if (id.x >= arrayLength(&buf)) { return; } buf[id.x] = 1.0; }";
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let info = validator.validate(&module).unwrap();
        let mut msl_opts = msl::Options {
            fake_missing_bindings: false,
            ..Default::default()
        };
        let mut map = msl::BindingMap::new();
        map.insert(
            naga::ResourceBinding {
                group: 0,
                binding: 0,
            },
            msl::BindTarget {
                buffer: Some(0),
                texture: None,
                sampler: None,
                external_texture: None,
                mutable: true,
            },
        );
        msl_opts.per_entry_point_map.insert(
            "main".into(),
            msl::EntryPointResources {
                resources: map,
                push_constant_buffer: None,
                sizes_buffer: Some(30),
            },
        );
        let (.., translation) =
            msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default()).unwrap();
        let resolved = emitted_entry_name(&module, &translation, "main_");
        assert!(
            matches!(resolved, Some(Err(_))),
            "a failed translation must surface its error, not fall back (got {resolved:?})"
        );
        // And the entry whose resources ARE present resolves fine —
        // to the name the rename chose, NOT to `main_`'s own.
        let Some(Ok(a)) = emitted_entry_name(&module, &translation, "main") else {
            panic!("resourced 'main' must resolve");
        };
        assert_eq!(a, "main_", "the rename of 'main' takes 'main_'");
    }

    /// Acquire a device for tests: skip politely on machines without one,
    /// but FAIL hard when `BORSALINO_REQUIRE_METAL` is set — the dedicated
    /// Apple Silicon CI job sets it, so that job can never pass without
    /// executing real kernels (P2 review finding).
    fn test_device() -> Option<MetalBackend> {
        match MetalBackend::init() {
            Ok(b) => Some(b),
            Err(e) => {
                assert!(
                    std::env::var("BORSALINO_REQUIRE_METAL").is_err(),
                    "BORSALINO_REQUIRE_METAL is set but Metal init failed: {e}"
                );
                eprintln!("skipping: no Metal device ({e})");
                None
            }
        }
    }

    #[test]
    #[serial_test::serial]
    fn device_init() {
        let _backend = test_device();
    }

    #[test]
    #[serial_test::serial]
    fn add_one_kernel() {
        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;

            @compute @workgroup_size(256)
            fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                // The pipeline compiles with Unchecked buffer bounds, so
                // the shader itself must bound its accesses (review
                // finding: 256 threads over 4 elements read/wrote OOB).
                if (i >= 4u) { return; }
                output[i] = input[i] + 1.0;
            }
        "#;

        let pipeline = backend.compile("add_one", wgsl).unwrap();
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();

        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, vec![2.0, 3.0, 4.0, 5.0]);

        // Normal destruction: with the ownership fixes (scoped pools, no
        // over-releases) the drop path is part of what this test verifies
        // (P2 review finding — the mem::forgets were the old workaround).
    }

    #[test]
    #[serial_test::serial]
    fn vector_scale_1024() {
        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;

            @compute @workgroup_size(256)
            fn scale(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                output[i] = input[i] * 2.5;
            }
        "#;

        let n: usize = 1024;
        let input_data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let expected: Vec<f32> = input_data.iter().map(|x| x * 2.5).collect();

        let pipeline = backend.compile("scale", wgsl).unwrap();
        let input = backend.create_buffer(&input_data).unwrap();
        let output = backend.create_buffer_uninit::<f32>(n).unwrap();

        backend
            .dispatch(&pipeline, &[&input, &output], (4, 1, 1))
            .unwrap();

        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        for (i, (&r, &e)) in result.iter().zip(expected.iter()).enumerate() {
            assert!(
                (r - e).abs() < 1e-6,
                "mismatch at index {i}: got {r}, expected {e}"
            );
        }

        // Normal destruction — see add_one_kernel.
    }

    /// Regression (Metal verification 2026-12, Finding 1): the MSL fix-up
    /// rewrote every runtime-sized array binding to `float*`, erasing the
    /// element type naga carries in `typedef <T> type_N[1];`. A
    /// `params: array<u32>` buffer was therefore read as `float` and
    /// converted, so small integers — denormal `f32` bit patterns — came
    /// back as `0u`. The values hit every class: denormals, `-0.0`, and a
    /// normal.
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

    /// Kernel and samples of the Finding 3 regression: large positive
    /// inputs (NaN with fast math), the `0.0` zone below it, and signed
    /// tiny inputs.
    const TANH_PROBE_WGSL: &str = r#"
        @group(0) @binding(0) var<storage, read> input: array<f32>;
        @group(0) @binding(1) var<storage, read_write> output: array<f32>;

        @compute @workgroup_size(64)
        fn tanh_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
            let i = gid.x;
            if (i >= 8u) { return; }
            output[i] = tanh(input[i]);
        }
    "#;
    const TANH_PROBE_INPUT: [f32; 8] = [88.0, 44.37, 44.0, 100.0, -88.0, -44.37, 1e-30, -1e-30];

    /// Dispatch `TANH_PROBE_WGSL` through `pipeline` and assert the
    /// finite-input contract: finite, sign-preserving, within 2 bit
    /// distances of the CPU reference.
    fn assert_tanh_contract(backend: &MetalBackend, pipeline: &ComputePipeline) {
        let xs = TANH_PROBE_INPUT;
        let input = backend.create_buffer(&xs).unwrap();
        let output = backend.create_buffer_uninit::<f32>(8).unwrap();
        backend
            .dispatch(pipeline, &[&input, &output], (1, 1, 1))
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

    /// Regression (Metal verification 2026-12, Finding 3): on finite
    /// inputs `tanh` must be finite, saturate to ±1 for large `|x|`, and
    /// keep the sign of tiny inputs. With the default compile options
    /// Metal returned NaN for every tested `x ≥ 44.37`, `0.0` on
    /// `x ∈ {44.0 … 44.36}`, and `+0.0` (sign lost) for `|x| ≤ 2^-25`.
    #[test]
    #[serial_test::serial]
    fn tanh_is_finite_and_sign_preserving() {
        let Some(backend) = test_device() else { return };
        let pipeline = backend.compile("tanh_probe", TANH_PROBE_WGSL).unwrap();
        assert_tanh_contract(&backend, &pipeline);
    }

    /// The cached-MSL path (`compile_msl`) must compile with the same
    /// options as the WGSL path. Round 0 is a cache miss (compiled from
    /// WGSL); round 1 is a hit, served from the file round 0 wrote.
    #[test]
    #[serial_test::serial]
    fn cached_msl_keeps_the_same_compile_options() {
        let Some(backend) = test_device() else { return };

        let tmp = std::env::temp_dir().join("borsalino_compile_options_cache_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        // Round 0: empty cache directory — a miss, compiled from WGSL.
        let fresh = backend
            .compile_cached("tanh_probe", TANH_PROBE_WGSL)
            .unwrap();
        assert_tanh_contract(&backend, &fresh);
        let cached = tmp.join("borsalino").join(format!(
            "tanh_probe_{:016x}.msl",
            msl_cache_key(TANH_PROBE_WGSL)
        ));
        assert!(
            cached.is_file(),
            "round 0 must write the cache file round 1 reads"
        );
        // The written file must be a complete entry: a header-only
        // write leaves a valid header and an empty body, and every
        // result still passed because the reader fell back to a fresh
        // compile (PR #89 r1 P2).
        let text = std::fs::read_to_string(&cached).unwrap();
        let (_sizes, emitted, body) =
            split_sizes_header(&text).expect("round 0 writes a sizes header");
        assert_eq!(emitted, Some("tanh_probe"));
        assert!(
            !body.is_empty(),
            "round 0 must write a BODY, not just a header"
        );

        // Round 1: a hit — the cached text, compiled by `compile_msl`.
        let hit = backend
            .compile_cached("tanh_probe", TANH_PROBE_WGSL)
            .unwrap();
        assert_tanh_contract(&backend, &hit);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// A cache HIT must be observable: `compile_cached` falls back to a
    /// fresh WGSL compile whenever the header is missing, the emitted
    /// entry is absent, or the body is empty, so a hit test that only
    /// checks results and `is_file()` passes even when round 1 never
    /// calls `compile_msl` (PR #88 fresh-round P2 — reproduced there:
    /// with the header omitted, `cached_msl_keeps_the_same_compile_options`
    /// reports `fresh / fresh / assertions passed`). This test seeds a
    /// VALID cache entry whose body implements different semantics than
    /// the WGSL (`+100.0` instead of `+2.0`): serving it proves the hit
    /// compiled the cached text. A silent fallback yields the WGSL's
    /// `+2.0` and fails here.
    #[test]
    #[serial_test::serial]
    fn cached_msl_hit_serves_the_cached_text() {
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
        let tmp = std::env::temp_dir().join("borsalino_cache_hit_observable_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join("borsalino");
        let _ = std::fs::create_dir_all(&dir);
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        let seeded_msl = r#"// language: metal1.0
#include <metal_stdlib>
using metal::uint;
struct _mslBufferSizes { uint size0; uint size1; };
kernel void k(
  uint3 gid [[thread_position_in_grid]]
, device const float* input [[buffer(0)]]
, device float* output [[buffer(1)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    uint i = gid.x;
    if (i >= 4u) { return; }
    output[i] = input[i] + 100.0;
    return;
}
"#;
        let path = dir.join(format!("k_{:016x}.msl", msl_cache_key(wgsl)));
        std::fs::write(
            &path,
            format!("{}\n{}", make_sizes_header(&[0, 1], "k"), seeded_msl),
        )
        .unwrap();

        let pipeline = backend.compile_cached("k", wgsl).unwrap();
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();
        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(
            got,
            vec![101.0, 102.0, 103.0, 104.0],
            "a hit must compile the CACHED text, not fall back to the WGSL (+2.0)"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// The REAL writer-to-reader round trip, made observable (PR #89
    /// r1 P2): `cached_msl_hit_serves_the_cached_text` seeds its own
    /// file, which covers the reader but not the production writer.
    /// Here round 0 is the production writer; its body is then edited
    /// to different semantics (`metal::tanh(` → `(`, the identity), so
    /// round 1 must return the INPUTS, not their tanh — proving the
    /// hit compiled the file the production writer wrote.
    #[test]
    #[serial_test::serial]
    fn cached_msl_round_trip_serves_the_written_body() {
        let Some(backend) = test_device() else { return };
        let tmp = std::env::temp_dir().join("borsalino_cache_round_trip_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        let fresh = backend
            .compile_cached("tanh_probe", TANH_PROBE_WGSL)
            .unwrap();
        assert_tanh_contract(&backend, &fresh);
        let cached = tmp.join("borsalino").join(format!(
            "tanh_probe_{:016x}.msl",
            msl_cache_key(TANH_PROBE_WGSL)
        ));
        let text = std::fs::read_to_string(&cached).expect("round 0 writes the cache");
        let (_sizes, emitted, body) =
            split_sizes_header(&text).expect("the writer emits a sizes header");
        assert_eq!(emitted, Some("tanh_probe"));
        assert!(
            !body.is_empty(),
            "a header-only write is a round-trip failure"
        );

        let edited = text.replace("metal::tanh(", "(");
        assert_ne!(edited, text, "the cached body must contain metal::tanh(");
        std::fs::write(&cached, edited).unwrap();

        let hit = backend
            .compile_cached("tanh_probe", TANH_PROBE_WGSL)
            .unwrap();
        let input = backend.create_buffer(&TANH_PROBE_INPUT).unwrap();
        let output = backend.create_buffer_uninit::<f32>(8).unwrap();
        backend
            .dispatch(&hit, &[&input, &output], (1, 1, 1))
            .unwrap();
        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(
            got,
            TANH_PROBE_INPUT.to_vec(),
            "round 1 must serve the written (edited) body, not a fresh WGSL compile"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ── View-binding runtime tests (T2d-1's deferred Metal
    // verification — written when the self-hosted Apple Silicon runner
    // returned; these run only where a Metal device exists, and the CI
    // mac job sets BORSALINO_REQUIRE_METAL so they can never silently
    // skip there) ─────────────────────────────────────────────────

    /// Guarded copy kernel: each thread copies its index when in range,
    /// so the copy is bounded by the SOURCE VIEW's shader-visible
    /// arrayLength — making the sizes constant load-bearing.
    const VIEW_COPY_KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&src)) { dst[i] = src[i]; }
}
"#;

    /// Restores `XDG_CACHE_HOME` on drop, even if the test panics — a
    /// leaked override would poison every later serial test's cache path
    /// (r2 P3). `var_os`, not `var`: an env var set to non-UTF-8 bytes is
    /// still restorable as OsString.
    struct RestoreEnv(Option<std::ffi::OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            match self.0.take() {
                Some(v) => unsafe { std::env::set_var("XDG_CACHE_HOME", v) },
                None => unsafe { std::env::remove_var("XDG_CACHE_HOME") },
            }
        }
    }

    /// r1 P1 regression: a legacy-format cache (sizes header WITHOUT the
    /// emitted-entry field) must be treated as a MISS. The pre-fix
    /// compile wrote the cache BEFORE the function lookup failed, so a
    /// failed `fn main` compile left exactly such a file — body holding
    /// the renamed `main_` kernel, header unable to name it. Loading it
    /// with the requested name would fail forever ("cache retains the
    /// bug"); a miss recompiles and rewrites the cache in the current
    /// format. This test stages the stale state, then proves
    /// `compile_cached` recovers.
    #[test]
    #[serial_test::serial]
    fn legacy_cache_is_a_miss_not_a_stuck_error() {
        let Some(backend) = test_device() else { return };
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&input)) { return; }
    output[id.x] = input[id.x] + 2.0;
}
"#;
        // Redirect the cache to a temp dir so this test cannot disturb
        // (or be disturbed by) any real cache. Restored before the
        // serial lock is released.
        let tmp = std::env::temp_dir().join("borsalino_legacy_cache_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::create_dir_all(&tmp);
        // A drop guard restores the variable even if an assertion below
        // panics — see `RestoreEnv`.
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        // Stage the pre-fix residue: translate (the rename happens —
        // the body holds `main_`), write the LEGACY header (no entry
        // field) at the exact path compile_cached will look for.
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        let info = validator.validate(&module).unwrap();
        let mut msl_opts = msl::Options::default();
        msl_opts
            .per_entry_point_map
            .insert("main".into(), msl::EntryPointResources::default());
        let (msl_body, _) =
            msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default()).unwrap();
        let hash = msl_cache_key(wgsl);
        let path = tmp.join("borsalino").join(format!("main_{hash:016x}.msl"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // Legacy format: header WITHOUT the ` fn <name>` field.
        std::fs::write(&path, format!("// borsalino:sizes 0,1\n{msl_body}")).unwrap();

        // The recovery: a cache hit on this legacy file must NOT use it
        // — compile fresh (emitted-name lookup) and succeed. Before the
        // fix this call failed with "function 'main' not found".
        let pipeline = backend.compile_cached("main", wgsl);
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        let p = match pipeline {
            Ok(p) => p,
            Err(e) => panic!("legacy cache must be a miss, not a stuck error: {e:?}"),
        };
        backend.dispatch(&p, &[&input, &output], (1, 1, 1)).unwrap();
        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(got, vec![3.0, 4.0, 5.0, 6.0]);

        // And the cache was REWRITTEN in the current format (the
        // fresh compile's write): the header now names the emitted
        // kernel.
        let rewritten = std::fs::read_to_string(&path).unwrap();
        let (_, entry, _) = split_sizes_header(&rewritten).expect("rewritten header");
        let entry = entry.expect("rewritten header carries the emitted entry name");
        assert_ne!(
            entry, "main",
            "emitted name must be naga's rename, not 'main'"
        );

        // The env guard (above) restores XDG_CACHE_HOME on scope exit,
        // panic or not.
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// The cache key includes `MSL_CACHE_FORMAT_VERSION`. MSL cached under
    /// the pre-version key (bare FNV-1a of the WGSL) predates the fix-up
    /// that keeps binding element types; serving it would resurrect
    /// Finding 1 for every `compile_cached` user. A file is staged at the
    /// OLD key with a body that cannot compile: serving it fails, a miss
    /// compiles fresh and writes at the NEW key.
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
            old_key ^= u64::from(b);
            old_key = old_key.wrapping_mul(0x100000001b3);
        }
        let stale = dir.join(format!("k_{old_key:016x}.msl"));
        std::fs::write(
            &stale,
            format!(
                "{}\nkernel void k() {{ this is not metal }}",
                make_sizes_header(&[0, 1], "k")
            ),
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

    // ═══════════════════════════════════════════════════════════════
    // Finding 2 — `arrayLength` of an empty binding
    // ═══════════════════════════════════════════════════════════════

    /// Through real naga output, every runtime-array length is guarded
    /// against an empty binding. naga emits `arrayLength` as
    /// `1 + (_buffer_sizes.sizeN - O - S) / T`, which wraps for a
    /// 0-byte binding (its own comment relies on WebGPU binding
    /// validation, which Borsalino does not perform): an empty input
    /// looked like 2^30 elements for a bare `f32` array (2^28 for
    /// `vec3<f32>`/`vec4<f32>`, 16-byte stride; 2^29 for their `f16`
    /// counterparts) (Metal verification 2026-12, Finding 2).
    /// Translation-only: this fixture is not runtime validation of
    /// struct-tail bindings — a struct with a trailing runtime array
    /// does not currently compile on Metal at all, on develop or here,
    /// because the pre-existing alias removal drops a typedef the
    /// struct still references (PR #89 r1 P3; follow-up, not this PR).
    /// The last assertion makes a naga upgrade that changes the
    /// emission fail loudly instead of silently dropping the guard.
    #[test]
    fn translation_guards_runtime_array_lengths() {
        let wgsl = r#"
struct Block { prefix: u32, tail: array<vec4<f32>>, };
@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read> block: Block;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn probe() {
    let a = arrayLength(&xs);
    let b = arrayLength(&block.tail);
    if (a + b > 0u) { out[0] = a + b; }
}
"#;
        let t = translate_wgsl("probe", wgsl).unwrap();
        let msl = t.msl;
        // Bare `array<f32>`: global 0, offset 0, element 4, stride 4.
        assert!(
            msl.contains(
                "((_buffer_sizes.size0 < (0 + 4)) ? 0u : 1 + (_buffer_sizes.size0 - 0 - 4) / 4)"
            ),
            "unguarded bare-array length:\n{msl}"
        );
        // `Block.tail` (`array<vec4<f32>>` at offset 16): global 1,
        // element 16, stride 16.
        assert!(
            msl.contains(
                "((_buffer_sizes.size1 < (16 + 16)) ? 0u : 1 + (_buffer_sizes.size1 - 16 - 16) / 16)"
            ),
            "unguarded struct-tail length:\n{msl}"
        );
        let unguarded = msl
            .match_indices("1 + (_buffer_sizes.")
            .filter(|(i, _)| !msl[..*i].ends_with("? 0u : "))
            .count();
        assert_eq!(unguarded, 0, "an unguarded length survived:\n{msl}");
    }

    /// The pass rewrites only `1 + ` followed by a well-formed max
    /// index — in either shape naga emits — and leaves the rest of the
    /// line exactly as emitted.
    #[test]
    fn empty_binding_guard_rewrites_only_counts() {
        // `arrayLength`, not `is_scoped`: naga's own parens wrap the guard.
        assert_eq!(
            guard_empty_runtime_arrays("    if (a > (1 + (_buffer_sizes.size3 - 8 - 12) / 16)) {"),
            "    if (a > (((_buffer_sizes.size3 < (8 + 12)) ? 0u : 1 + (_buffer_sizes.size3 - 8 - 12) / 16))) {"
        );
        // `arrayLength`, `is_scoped`: no naga parens — the guard supplies its own.
        assert_eq!(
            guard_empty_runtime_arrays("    foo(1 + (_buffer_sizes.size0 - 0 - 4) / 4, x);"),
            "    foo(((_buffer_sizes.size0 < (0 + 4)) ? 0u : 1 + (_buffer_sizes.size0 - 0 - 4) / 4), x);"
        );
        // Two counts on one line.
        assert_eq!(
            guard_empty_runtime_arrays(
                "(1 + (_buffer_sizes.size1 - 16 - 16) / 16) + (1 + (_buffer_sizes.size2 - 0 - 4) / 4)"
            ),
            "(((_buffer_sizes.size1 < (16 + 16)) ? 0u : 1 + (_buffer_sizes.size1 - 16 - 16) / 16)) + (((_buffer_sizes.size2 < (0 + 4)) ? 0u : 1 + (_buffer_sizes.size2 - 0 - 4) / 4))"
        );
        // A bare max index is not a count.
        let bare = "    b[min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)]";
        assert_eq!(guard_empty_runtime_arrays(bare), bare);
        // Text with no count is returned unchanged.
        assert_eq!(
            guard_empty_runtime_arrays("kernel void k() {}\n"),
            "kernel void k() {}\n"
        );
    }

    /// A remainder that does not parse as naga's max index is left
    /// exactly as emitted — the pass never guesses.
    #[test]
    fn empty_binding_guard_leaves_unknown_shapes_alone() {
        let untouched = [
            "1 + (_buffer_sizes.size0 - x - 4) / 4", // non-literal offset
            "1 + (_buffer_sizes.size - 0 - 4) / 4",  // no member index
            "1 + (_buffer_sizes.size0 - 0 - 4)",     // no division
            "1 + (_buffer_sizes.size0 - 0 - 4) / 4u", // suffixed stride
            "1 + (_buffer_sizes.size0 - 0 - 4) / ",  // no stride
            "1 + (_buffer_sizes.size0x - 0 - 4) / 4", // malformed member
            "1 + _buffer_sizes.size0",
            "1 + (other.size0 - 0 - 4) / 4",
            // Token boundaries (PR #89 r1 P2): the last digit of another
            // token is not the count's `1`, and a decimal point is a
            // numeric continuation, not a token boundary.
            "11 + (_buffer_sizes.size0 - 0 - 4) / 4",
            "v1 + (_buffer_sizes.size0 - 0 - 4) / 4",
            "1 + (_buffer_sizes.size0 - 0 - 4) / 4.0",
            // Numeric continuations on the LEFT (PR #89 r2 P2): the `1`
            // in `4.1`, `.1`, `1e+1`, `1e-1` is part of a float literal,
            // not a count.
            "4.1 + (_buffer_sizes.size0 - 0 - 4) / 4",
            ".1 + (_buffer_sizes.size0 - 0 - 4) / 4",
            "1e+1 + (_buffer_sizes.size0 - 0 - 4) / 4",
            "1e-1 + (_buffer_sizes.size0 - 0 - 4) / 4",
        ];
        for text in untouched {
            assert_eq!(guard_empty_runtime_arrays(text), text, "{text}");
        }
    }

    /// Multi-digit global indices, and a count used as an operand of a
    /// larger expression (PR #89 r1 P2): with ten preceding runtime
    /// arrays naga emits `size10`, and the guard must apply there too —
    /// a mutant rejecting multi-digit indices survived the whole suite
    /// before this fixture, and an empty `array<f32>` at `size10` then
    /// read back `1073741824` instead of `0`. `a10` has a DISTINCT
    /// element layout (`vec4<f32>`, 16-byte size and stride): a mutant
    /// transposing members 9 and 10 left both guarded strings present
    /// while computing the wrong length (PR #89 r2 P3), so each
    /// assertion ties the member to its own layout. The assertions are
    /// the exact guarded MSL, not merely the absence of the old spelling.
    #[test]
    fn translation_guards_multi_digit_global_indices() {
        let mut wgsl = String::new();
        for i in 0..10 {
            wgsl.push_str(&format!(
                "@group(0) @binding({i}) var<storage, read> a{i}: array<f32>;\n"
            ));
        }
        wgsl.push_str("@group(0) @binding(10) var<storage, read> a10: array<vec4<f32>>;\n");
        wgsl.push_str(
            "@group(0) @binding(11) var<storage, read_write> out: array<u32>;\n\
             @compute @workgroup_size(1)\n\
             fn probe() {\n    let n = arrayLength(&a10) * 2u",
        );
        for i in 0..10 {
            wgsl.push_str(&format!(" + arrayLength(&a{i})"));
        }
        wgsl.push_str(";\n    if (n > 0u) { out[0] = n; }\n}\n");

        let t = translate_wgsl("probe", &wgsl).unwrap();
        let msl = t.msl;
        for (member, size) in [("size10", 16), ("size0", 4)] {
            assert!(
                msl.contains(&format!(
                    "((_buffer_sizes.{member} < (0 + {size})) ? 0u : 1 + (_buffer_sizes.{member} - 0 - {size}) / {size})"
                )),
                "unguarded {member} with element size {size}:\n{msl}"
            );
        }
        let unguarded = msl
            .match_indices("1 + (_buffer_sizes.")
            .filter(|(i, _)| !msl[..*i].ends_with("? 0u : "))
            .count();
        assert_eq!(unguarded, 0, "an unguarded length survived:\n{msl}");
    }

    /// The GPU-side contract (Finding 2): `arrayLength` of an empty
    /// binding is `0`, and is unchanged for a non-empty one. The kernel
    /// writes only the length — it never indexes the empty binding — so
    /// an unguarded translation fails on the value instead of hanging.
    /// The output starts at a nonzero SENTINEL: an uninitialized buffer
    /// happened to read `[0]`, so a skipped dispatch or a skipped write
    /// passed the empty assertion vacuously (PR #89 r1 P2). Both
    /// dispatches launch exactly ONE thread: `dispatch` hardcodes 256
    /// threads per group regardless of `@workgroup_size(1)`, which
    /// raced 256 non-atomic stores on the same word.
    #[test]
    #[serial_test::serial]
    fn array_length_of_empty_binding_is_zero() {
        let Some(backend) = test_device() else { return };
        let kernel = r#"
@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn probe() { out[0] = arrayLength(&xs); }
"#;
        let pipeline = backend.compile("probe", kernel).unwrap();
        let out = backend.create_buffer(&[u32::MAX]).unwrap();

        let empty = backend.create_buffer::<f32>(&[]).unwrap();
        backend
            .dispatch_ex(&pipeline, &[&empty, &out], (1, 1, 1), (1, 1, 1))
            .unwrap();
        let got: Vec<u32> = backend.read_buffer(&out).unwrap();
        assert_eq!(got, vec![0], "arrayLength of an empty binding");

        let five = backend.create_buffer(&[0.0f32; 5]).unwrap();
        backend
            .dispatch_ex(&pipeline, &[&five, &out], (1, 1, 1), (1, 1, 1))
            .unwrap();
        let got: Vec<u32> = backend.read_buffer(&out).unwrap();
        assert_eq!(got, vec![5], "arrayLength of five elements");
    }

    /// MSL cached under the version-2 key predates the empty-binding
    /// guard: its `arrayLength` wraps for a 0-byte binding (Finding 2).
    /// A file staged at the OLD key with a body that cannot compile must
    /// be a miss; a hit would serve unguarded MSL to every
    /// `compile_cached` user.
    #[test]
    #[serial_test::serial]
    fn version_2_cache_key_is_a_miss() {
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
        let tmp = std::env::temp_dir().join("borsalino_version_2_cache_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join("borsalino");
        let _ = std::fs::create_dir_all(&dir);
        let _guard = RestoreEnv(std::env::var_os("XDG_CACHE_HOME"));
        unsafe { std::env::set_var("XDG_CACHE_HOME", &tmp) };

        // The version-2 key: FNV-1a over `2u64` (LE) then the WGSL.
        let mut old_key: u64 = 0xcbf29ce484222325;
        for &b in 2u64.to_le_bytes().iter().chain(wgsl.as_bytes()) {
            old_key ^= u64::from(b);
            old_key = old_key.wrapping_mul(0x100000001b3);
        }
        let stale = dir.join(format!("k_{old_key:016x}.msl"));
        std::fs::write(
            &stale,
            format!(
                "{}\nkernel void k() {{ this is not metal }}",
                make_sizes_header(&[0, 1], "k")
            ),
        )
        .unwrap();

        let pipeline = backend.compile_cached("k", wgsl);
        let p = match pipeline {
            Ok(p) => p,
            Err(e) => panic!("a version-2 cache entry must be a miss, never served: {e:?}"),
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

    /// Regression (found by this PR's first mac CI run): a WGSL entry
    /// point named `main` — the most natural name, and one the Vulkan
    /// door accepts — used to fail on Metal with a confusing "function
    /// 'main' not found in compiled library": MSL reserves `main`
    /// (spec section 1.4.4) and naga renames it on emission. The
    /// compile path now looks up the EMITTED name, so `fn main`
    /// kernels compile and run. (All four view tests above use a
    /// `fn main` kernel, so they pin this end-to-end as well.)
    #[test]
    #[serial_test::serial]
    fn main_entry_point_compiles_and_runs() {
        let Some(backend) = test_device() else { return };
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&input)) { return; }
    output[id.x] = input[id.x] + 1.0;
}
"#;
        let pipeline = backend.compile("main", wgsl).unwrap();
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();
        let got: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(got, vec![2.0, 3.0, 4.0, 5.0]);
    }

    /// A view at an element offset reads exactly its own bytes: the
    /// copy kernel through `[view, whole_view]` yields the parent's
    /// elements at the view's offset, and nothing else. On Metal the
    /// offset and the view's length are SEPARATE `setBuffer` args —
    /// a swap of the two reads from the wrong place (this offset is
    /// 32 bytes while the length is 64, so a length-as-offset binding
    /// would copy bytes starting at element 16, not 8).
    #[test]
    #[serial_test::serial]
    fn view_dispatch_reads_offset_bytes() {
        let Some(backend) = test_device() else { return };
        let pipeline = backend.compile("main", VIEW_COPY_KERNEL).unwrap();
        let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let src = backend.create_buffer(&data).unwrap();

        // 8 elements = 32 bytes: a multiple of Metal's 4-byte floor, so
        // the binding is legal; distinct from the view's byte length.
        let offset = 8;
        let len = 16;

        let dst = backend.create_buffer_uninit::<f32>(len).unwrap();
        let views = [src.view(offset, len).unwrap(), dst.whole_view().unwrap()];
        backend.dispatch_v(&pipeline, &views, (1, 1, 1)).unwrap();

        let got: Vec<f32> = backend.read_buffer(&dst).unwrap();
        assert_eq!(got, data[offset..offset + len]);
    }

    /// `whole_view` dispatch is bit-identical to plain `dispatch` — the
    /// view door must not change what the whole-buffer door produced.
    #[test]
    #[serial_test::serial]
    fn whole_view_dispatch_matches_plain_dispatch() {
        let Some(backend) = test_device() else { return };
        let pipeline = backend.compile("main", VIEW_COPY_KERNEL).unwrap();
        let data: Vec<f32> = (0..64).map(|i| i as f32 + 0.5).collect();
        let src = backend.create_buffer(&data).unwrap();

        let dst_plain = backend.create_buffer_uninit::<f32>(64).unwrap();
        backend
            .dispatch(&pipeline, &[&src, &dst_plain], (1, 1, 1))
            .unwrap();

        let dst_view = backend.create_buffer_uninit::<f32>(64).unwrap();
        let views = [src.whole_view().unwrap(), dst_view.whole_view().unwrap()];
        backend.dispatch_v(&pipeline, &views, (1, 1, 1)).unwrap();

        let plain: Vec<f32> = backend.read_buffer(&dst_plain).unwrap();
        let via_view: Vec<f32> = backend.read_buffer(&dst_view).unwrap();
        assert_eq!(plain, via_view);
        assert_eq!(plain, data);
    }

    /// The shader-visible runtime-array length of a view binding is
    /// the VIEW's span, not the parent buffer's allocation: on Metal
    /// the length is reported through naga's `_mslBufferSizes` constant,
    /// which the backend fills with each VIEW's byte length. (The
    /// original r1 P1 bound the view LENGTH as the setBuffer OFFSET —
    /// this pins the length's actual destination.)
    #[test]
    #[serial_test::serial]
    fn view_binding_array_length_reports_view_span() {
        let Some(backend) = test_device() else { return };
        let kernel = r#"
@group(0) @binding(0) var<storage, read_write> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(1)
fn main() { dst[0] = f32(arrayLength(&src)); }
"#;
        let pipeline = backend.compile("main", kernel).unwrap();
        let data: Vec<f32> = vec![0.0; 64];
        let src = backend.create_buffer(&data).unwrap();

        // 4 elements in, 16 long: distinct from the parent's 64.
        let view_len = 16;
        let dst = backend.create_buffer_uninit::<f32>(1).unwrap();
        let views = [src.view(4, view_len).unwrap(), dst.whole_view().unwrap()];
        backend.dispatch_v(&pipeline, &views, (1, 1, 1)).unwrap();

        let got: Vec<f32> = backend.read_buffer(&dst).unwrap();
        assert_eq!(got, vec![view_len as f32]);
    }

    /// A `u8` buffer mints 1-byte-aligned view offsets — element
    /// alignment is NOT device alignment. Metal's storage-buffer
    /// binding offset floor is the documented 4 bytes (there is no
    /// queryable limit), so a 1-byte offset must reject at dispatch,
    /// naming the floor. Element-aligned f32 views are always
    /// 4-byte-aligned and so can never fire this gate — the u8 path is
    /// the only reachable rejection, which is why it gets the test.
    /// (Span validation — zero-length, past-end — lives in the
    /// substrate's `GpuBuffer::view` and is pinned backend-free in
    /// borsalino's lib tests, so it is not re-mirrored here.)
    #[test]
    #[serial_test::serial]
    fn view_u8_offset_alignment_rejects() {
        let Some(backend) = test_device() else { return };
        let pipeline = backend.compile("main", VIEW_COPY_KERNEL).unwrap();

        // u8 source, f32 output for the kernel's second binding.
        let src = backend.create_buffer(&[0u8; 64]).unwrap();
        let dst = backend.create_buffer_uninit::<f32>(1).unwrap();
        let misaligned = src.view(1, 4).unwrap(); // offset 1 byte
        let views = [misaligned, dst.whole_view().unwrap()];
        let err = backend
            .dispatch_v(&pipeline, &views, (1, 1, 1))
            .expect_err("1-byte-aligned u8 view offset must reject");
        let GpuError::InvalidBinding { message } = &err else {
            panic!("expected InvalidBinding, got {err:?}");
        };
        assert!(
            message.contains("alignment"),
            "error must name the alignment floor, got: {message}"
        );
    }

    /// Regression (P2 review finding): an async `Pulse` must survive an
    /// autorelease-pool drain after `dispatch_async`. The command buffer
    /// escapes the pool via its explicit retain; the epoch tracker is a
    /// shared `Arc`, not a borrow of the backend.
    #[test]
    #[serial_test::serial]
    fn async_pulse_survives_pool_drain() {
        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;
            @compute @workgroup_size(256)
            fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                // The pipeline compiles with Unchecked buffer bounds, so
                // the shader itself must bound its accesses (review
                // finding: 256 threads over 4 elements read/wrote OOB).
                if (i >= 4u) { return; }
                output[i] = input[i] + 1.0;
            }
        "#;
        let pipeline = backend.compile("add_one", wgsl).unwrap();
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();

        // dispatch_async INSIDE a pool scope; the Pulse (retained cmd)
        // crosses the drain by design.
        let pulse = objc::rc::autoreleasepool(|| {
            backend
                .dispatch_async(&pipeline, &[&input, &output], (1, 1, 1))
                .unwrap()
        });

        // Pool has drained. Wait, read back, verify — then normal drops.
        pulse.wait();
        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, vec![2.0, 3.0, 4.0, 5.0]);
        drop(pulse);
    }

    /// Phase 3 anchor (mirrors the Vulkan §5.1 contract):
    /// `create_device_buffer` delegates to the substrate — Private
    /// storage + persistent staging per Zunesha's documented contract,
    /// observable as the substrate tag from `contents()` and the
    /// substrate drop function. Round-trips through the substrate's
    /// staging-blit read (a raw `contents()` read would be stale).
    #[test]
    #[serial_test::serial]
    fn create_device_buffer_delegates_to_substrate() {
        let Some(backend) = test_device() else { return };
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let buf = backend.create_device_buffer(&data).unwrap();

        // Substrate tag, not a Borsalino MTLBuffer and not null.
        assert!(
            std::ptr::eq((buf.contents_fn)(buf.raw), SUBSTRATE_BUFFER_TAG),
            "device buffer must be substrate-backed (sentinel tag)"
        );
        // Substrate drop path — the deleted Borsalino-allocated kind's
        // drop function must NOT be in use anymore.
        assert!(
            std::ptr::eq(
                buf.drop_fn as *const (),
                drop_metal_zunesha_buffer as *const ()
            ),
            "device buffer must use the substrate drop function"
        );
        let back: Vec<f32> = backend.read_buffer(&buf).unwrap();
        assert_eq!(back, data.to_vec());
    }

    /// Same delegation for the uninit variant: substrate-backed, correct
    /// length/element_size, readable (contents unspecified until written).
    #[test]
    #[serial_test::serial]
    fn create_device_buffer_uninit_delegates_to_substrate() {
        let Some(backend) = test_device() else { return };
        let buf = backend.create_device_buffer_uninit::<f32>(16).unwrap();
        assert!(
            std::ptr::eq((buf.contents_fn)(buf.raw), SUBSTRATE_BUFFER_TAG),
            "uninit device buffer must be substrate-backed"
        );
        assert_eq!(buf.len, 16);
        assert_eq!(buf.element_size, std::mem::size_of::<f32>());
        let back: Vec<f32> = backend.read_buffer(&buf).unwrap();
        assert_eq!(back.len(), 16);
    }

    /// The delegated contract holds under forced `Unified` (on Metal every
    /// strategy product must still round-trip through the substrate —
    /// `create_device_buffer` forces Private+staging regardless).
    #[test]
    #[serial_test::serial]
    fn device_buffer_roundtrips_under_forced_unified() {
        let backend = match MetalBackend::init_with_strategy(MemoryStrategy::Unified) {
            Ok(b) => Some(b),
            Err(e) => {
                assert!(
                    std::env::var("BORSALINO_REQUIRE_METAL").is_err(),
                    "BORSALINO_REQUIRE_METAL is set but Metal init failed: {e}"
                );
                eprintln!("skipping: no Metal device ({e})");
                None
            }
        };
        let Some(backend) = backend else { return };
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25).collect();
        let buf = backend.create_device_buffer(&data).unwrap();
        let back: Vec<f32> = backend.read_buffer(&buf).unwrap();
        assert_eq!(back, data);
    }

    /// Zunesha R1 improvement, pinned: `MemoryStrategy::DeviceLocal` maps
    /// to Private storage + staging on Metal — Borsalino's pre-Phase-3
    /// Metal silently ignored the strategy (Shared always). The strategy
    /// path must round-trip through the substrate's blit read.
    #[test]
    #[serial_test::serial]
    fn device_local_strategy_buffers_roundtrip() {
        let backend = match MetalBackend::init_with_strategy(MemoryStrategy::DeviceLocal) {
            Ok(b) => Some(b),
            Err(e) => {
                assert!(
                    std::env::var("BORSALINO_REQUIRE_METAL").is_err(),
                    "BORSALINO_REQUIRE_METAL is set but Metal init failed: {e}"
                );
                eprintln!("skipping: no Metal device ({e})");
                None
            }
        };
        let Some(backend) = backend else { return };
        let data: Vec<f32> = (0..256).map(|i| i as f32 - 128.0).collect();
        let buf = backend.create_buffer(&data).unwrap();
        assert!(
            std::ptr::eq((buf.contents_fn)(buf.raw), SUBSTRATE_BUFFER_TAG),
            "strategy-path buffer must be substrate-backed"
        );
        let back: Vec<f32> = backend.read_buffer(&buf).unwrap();
        assert_eq!(back, data);
    }

    /// Review r1 P2: Private buffers (create_device_buffer products)
    /// must read back through a FRESH device→staging blit — a stale-
    /// staging read would return the pre-kernel bytes. Writes via a real
    /// kernel dispatch, so the read path is exercised end-to-end.
    #[test]
    #[serial_test::serial]
    fn private_buffer_kernel_write_reads_back_fresh() {
        let Some(backend) = test_device() else { return };
        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;
            @compute @workgroup_size(256)
            fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if (i >= 8u) { return; }
                output[i] = input[i] + 1.0;
            }
        "#;
        let pipeline = backend.compile("add_one", wgsl).unwrap();
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let input = backend.create_device_buffer(&data).unwrap();
        let output = backend.create_device_buffer_uninit::<f32>(8).unwrap();

        // Negotiated placement is observable at the substrate level only
        // (device-level `buffer_placement`); per-buffer storage mode is
        // the substrate's contract. On unified Apple Silicon the strategy
        // placement is HostVisible — but `create_device_buffer` forces
        // Private regardless (Zunesha R3).
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();

        // The fresh-blit pin: these must be the KERNEL's outputs, not the
        // pre-dispatch staging contents (the original `data`/zeros).
        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        // And a second dispatch must read the SECOND blit (not a cached
        // first): feed output back through the kernel.
        backend
            .dispatch(&pipeline, &[&output, &output], (1, 1, 1))
            .unwrap();
        let result2: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result2, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    }

    /// Review r1 P2: the `DeviceLocal` strategy path (Private +
    /// staging) must also round-trip kernel outputs — distinct from the
    /// forced-Private `create_device_buffer` path above, this exercises
    /// the strategy-negotiated allocation feeding dispatch + blit read.
    #[test]
    #[serial_test::serial]
    fn device_local_strategy_kernel_write_reads_back() {
        let backend = match MetalBackend::init_with_strategy(MemoryStrategy::DeviceLocal) {
            Ok(b) => Some(b),
            Err(e) => {
                assert!(
                    std::env::var("BORSALINO_REQUIRE_METAL").is_err(),
                    "BORSALINO_REQUIRE_METAL is set but Metal init failed: {e}"
                );
                eprintln!("skipping: no Metal device ({e})");
                None
            }
        };
        let Some(backend) = backend else { return };
        // Placement assertion at the observable (substrate) level.
        assert!(matches!(
            backend.z.buffer_placement(),
            zunesha::MemoryPlacement::DeviceLocal
        ));

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;
            @compute @workgroup_size(256)
            fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if (i >= 4u) { return; }
                output[i] = input[i] * 2.0;
            }
        "#;
        let pipeline = backend.compile("add_one", wgsl).unwrap();
        let input = backend.create_buffer(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();
        backend
            .dispatch(&pipeline, &[&input, &output], (1, 1, 1))
            .unwrap();
        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, vec![20.0, 40.0, 60.0, 80.0]);
    }

    /// Review r1 P2, Shared side: the unified strategy's buffers are
    /// Shared storage — placement observable as HostVisible, and kernel
    /// outputs read back directly.
    #[test]
    #[serial_test::serial]
    fn unified_strategy_placement_is_host_visible() {
        let backend = match MetalBackend::init_with_strategy(MemoryStrategy::Unified) {
            Ok(b) => Some(b),
            Err(e) => {
                assert!(
                    std::env::var("BORSALINO_REQUIRE_METAL").is_err(),
                    "BORSALINO_REQUIRE_METAL is set but Metal init failed: {e}"
                );
                eprintln!("skipping: no Metal device ({e})");
                None
            }
        };
        let Some(backend) = backend else { return };
        assert!(matches!(
            backend.z.buffer_placement(),
            zunesha::MemoryPlacement::HostVisible
        ));
    }

    /// Regression (P2 review finding): batch dispatch through
    /// `dispatch_many` — a single command buffer carrying two encodes,
    /// verifying the last kernel's output plus normal destruction.
    #[test]
    #[serial_test::serial]
    fn dispatch_many_executes_batch() {
        use crate::DispatchSpec;

        let Some(backend) = test_device() else { return };

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> input: array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;
            @compute @workgroup_size(256)
            fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                // The pipeline compiles with Unchecked buffer bounds, so
                // the shader itself must bound its accesses (review
                // finding: 256 threads over 4 elements read/wrote OOB).
                if (i >= 4u) { return; }
                output[i] = input[i] + 1.0;
            }
        "#;
        let pipeline = backend.compile("add_one", wgsl).unwrap();
        let input = backend.create_buffer(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let output = backend.create_buffer_uninit::<f32>(4).unwrap();

        let specs = [
            DispatchSpec {
                pipeline: &pipeline,
                buffers: &[&input, &output],
                workgroups: (1, 1, 1),
                threads_per_group: (256, 1, 1),
            },
            DispatchSpec {
                pipeline: &pipeline,
                buffers: &[&output, &output],
                workgroups: (1, 1, 1),
                threads_per_group: (256, 1, 1),
            },
        ];
        backend.dispatch_many(&specs).unwrap();

        // Second spec feeds the first spec's output back through add_one.
        let result: Vec<f32> = backend.read_buffer(&output).unwrap();
        assert_eq!(result, vec![3.0, 4.0, 5.0, 6.0]);
    }
}
