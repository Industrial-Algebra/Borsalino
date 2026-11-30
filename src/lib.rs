// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! # Borsalino — Thin GPU Compute Abstraction
//!
//! > One trait, two backends, zero ceremony.
//!
//! Borsalino provides a minimal synchronous GPU compute interface
//! for the Industrial Algebra ecosystem. Write WGSL compute kernels,
//! dispatch them on Metal or Vulkan hardware, read the results
//! back — no bind groups, no pipeline layouts, no descriptor sets.
//!
//! ## Design
//!
//! - **Synchronous**: `dispatch()` blocks until the GPU finishes.
//!   No async runtime, no callback hell, no completion handlers.
//! - **WGSL-first**: Kernels are authored in WGSL (WebGPU Shading Language).
//!   The Metal backend translates to MSL via naga; the Vulkan backend
//!   translates to SPIR-V via naga.
//! - **Minimal surface area**: Four operations — create buffers, compile
//!   shaders, dispatch, read results. That's it.
//! - **Zero-cost abstraction**: No allocation, no validation, no safety
//!   checks beyond what the GPU driver provides.
//!
//! ## Quick Start
//!
//! ```ignore
//! use borsalino::GpuBackend;
//!
//! // WGSL compute kernel
//! let wgsl = r#"
//!     @group(0) @binding(0) var<storage, read> input: array<f32>;
//!     @group(0) @binding(1) var<storage, read_write> output: array<f32>;
//!
//!     @compute @workgroup_size(256)
//!     fn add_one(@builtin(global_invocation_id) gid: vec3<u32>) {
//!         let i = gid.x;
//!         output[i] = input[i] + 1.0;
//!     }
//! "#;
//!
//! let mut gpu = borsalino::init()?;
//! let pipeline = gpu.compile("add_one", wgsl)?;
//! let input = gpu.create_buffer(&[1.0f32, 2.0, 3.0, 4.0])?;
//! let output = gpu.create_buffer_uninit::<f32>(4)?;
//! gpu.dispatch(&pipeline, &[&input, &output], (1, 1, 1))?;
//! let result = gpu.read_buffer(&output)?;
//! assert_eq!(result, vec![2.0, 3.0, 4.0, 5.0]);
//! # Ok::<(), borsalino::GpuError>(())
//! ```
//!
//! ## Backends
//!
//! | Feature    | Platform       | Status     |
//! |------------|----------------|------------|
//! | `metal`    | macOS          | ✅ Active  |
//! | `vulkan`   | Linux, Windows | ✅ Active  |
//!
//! Both backends build on the [`zunesha`] substrate, which owns the
//! device, queues, and buffers (allocation, placement strategy, staging
//! transfers, teardown); the backends keep the consumer half — shader
//! compilation, dispatch encoding, and dispatch accounting. The Metal
//! backend calls the Metal framework directly via `objc_msgSend` for its
//! consumer-half objects only (pipelines and the naga buffer-sizes
//! constants).
//! The Vulkan backend uses `ash` for raw Vulkan FFI.
//!
//! ## Safety
//!
//! The GPU driver layer uses `unsafe` for FFI. The public API is
//! safe — buffer bounds are checked, shader compilation errors
//! are surfaced as `GpuError`, and dispatch parameters are validated
//! before hitting the driver.

#![warn(missing_docs)]
#![warn(clippy::all)]

mod error;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(feature = "verify")]
pub mod verify;

/// DeepReinforce exact-match numerical correctness protocol for linear kernels.
///
/// See [`numerical_check`] module docs for the protocol description.
#[cfg(feature = "verify")]
pub mod numerical_check;

/// GPU dispatch epoch tracking for GC safety.
///
/// See [`epoch`] module docs for the GC safety protocol.
pub mod epoch;

/// Kani bounded model-checking harnesses for buffer safety invariants.
///
/// These harnesses verify structural properties that hold for all possible
/// inputs: buffer alignment boundaries, workgroup divisibility, and buffer
/// size overflow safety. They are compiled only under `cargo kani`.
///
/// Run with:
/// ```sh
/// cargo kani --features vulkan --harness buffer_alignment_boundary
/// cargo kani --features vulkan --harness workgroup_divisibility
/// cargo kani --features vulkan --harness buffer_size_no_overflow
/// ```
///
/// Requires Kani installed: <https://model-checking.github.io/kani/>
#[cfg(kani)]
mod kani_harnesses;

/// Statistical determinism verification for GPU kernels.
///
/// See [`determinism`] module docs for the determinism protocol.
pub mod determinism;

/// Reusable WGSL kernels for the Industrial Algebra ecosystem.
///
/// These constants provide ready-to-compile WGSL source for common
/// IA operations. Use with [`GpuBackend::compile`]:
///
/// ```ignore
/// let pipeline = gpu.compile("gp", borsalino::kernels::GEOMETRIC_PRODUCT)?;
/// ```
pub mod kernels {
    /// Geometric product of 32-blade multivectors (5D Geometric Algebra).
    ///
    /// Requires a 32×32×32 sign table at binding 0, input multivectors
    /// at bindings 1 and 2, output at binding 3.
    /// Workgroup size: 32 (one thread per output blade).
    pub const GEOMETRIC_PRODUCT: &str = r#"
@group(0) @binding(0) var<storage, read> sign_table: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(32)
fn gp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    var sum = 0.0;
    for (var i = 0u; i < 32u; i++) {
        for (var j = 0u; j < 32u; j++) {
            let sign = sign_table[i * 32u * 32u + j * 32u + k];
            sum += sign * a[i] * b[j];
        }
    }
    out[k] = sum;
}
"#;

    /// Batched geometric product: N multivectors in one dispatch.
    ///
    /// Requires a 32×32×32 sign table at binding 0, flat input arrays
    /// at bindings 1 and 2 (N×32 floats each), output at binding 3.
    /// Workgroup size: 256.
    pub const GEOMETRIC_PRODUCT_BATCHED: &str = r#"
@group(0) @binding(0) var<storage, read> sign_table: array<f32>;
@group(0) @binding(1) var<storage, read> a_batch: array<f32>;
@group(0) @binding(2) var<storage, read> b_batch: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_batch: array<f32>;

@compute @workgroup_size(256)
fn gp_batched(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // Tail guard: a `div_ceil` dispatch over a batch that is not a
    // multiple of 8 (256 threads / 32 blades) leaves tail invocations
    // whose flat index runs past `out_batch` — naga's bounds-check policy
    // is Unchecked for SPIR-V/MSL output, so the store would be silent
    // out-of-bounds corruption (same guard the backend test kernels
    // carry since the Metal review finding).
    if (idx >= arrayLength(&out_batch)) { return; }
    let mv = idx / 32u;
    let blade = idx % 32u;
    let base = mv * 32u;

    var sum = 0.0;
    for (var i = 0u; i < 32u; i++) {
        for (var j = 0u; j < 32u; j++) {
            let sign = sign_table[i * 32u * 32u + j * 32u + blade];
            sum += sign * a_batch[base + i] * b_batch[base + j];
        }
    }
    out_batch[base + blade] = sum;
}
"#;
}
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
mod vulkan;

pub use error::{GpuError, Result};

/// Re-exported so external [`GpuBackend`] implementors can name the
/// `Pod` bound without matching borsalino's bytemuck version.
pub use bytemuck;

// ── Memory strategy ───────────────────────────────────────────────

/// Memory allocation strategy for GPU buffers.
///
/// Controls whether buffer data lives in unified memory (shared with CPU)
/// or dedicated GPU memory (VRAM), with automatic staging transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryStrategy {
    /// Let the backend choose based on hardware capabilities.
    /// Discrete GPUs get device-local memory; integrated/unified get host-visible.
    Auto,
    /// Force host-visible, host-coherent memory (unified memory systems).
    /// Best for Apple Silicon, AMD APUs, and GB10.
    Unified,
    /// Force device-local memory with staging transfers (discrete GPUs).
    /// Best for NVIDIA RTX, AMD RDNA, Intel Arc.
    DeviceLocal,
}

// ── Opaque handle types ───────────────────────────────────────────

use std::ffi::c_void;

/// Handle to a compiled compute pipeline.
///
/// Created by [`GpuBackend::compile`] from WGSL source. Wraps a
/// backend-specific pipeline object (Metal `MTLComputePipelineState`,
/// Vulkan `VkPipeline`). Opaque to callers.
///
/// Pipelines are cheap to clone — the underlying GPU objects
/// are reference-counted by the backend runtime.
///
/// # Drop behaviour
///
/// When dropped, the pipeline releases its GPU resources via
/// the backend-specific drop function stored at construction time.
pub struct ComputePipeline {
    pub(crate) raw: *mut c_void,
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("raw", &self.raw)
            .finish()
    }
}

unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

/// Handle to a GPU buffer.
///
/// Created by [`GpuBackend::create_buffer`] or
/// [`GpuBackend::create_buffer_uninit`]. Wraps a backend-specific
/// buffer object (Metal `MTLBuffer`, Vulkan `VkBuffer`).
///
/// # Drop behaviour
///
/// When dropped, the buffer releases its GPU resources.
pub struct GpuBuffer {
    pub(crate) raw: *mut c_void,
    pub(crate) len: usize,
    pub(crate) element_size: usize,
    pub(crate) drop_fn: fn(*mut c_void),
    #[allow(dead_code)] // Used via dynamic dispatch in backend read_buffer impls
    pub(crate) contents_fn: fn(*mut c_void) -> *const c_void,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("raw", &self.raw)
            .field("len", &self.len)
            .field("element_size", &self.element_size)
            .finish()
    }
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

/// A borrowed, byte-ranged view into an existing [`GpuBuffer`].
///
/// Created with [`GpuBuffer::view`] (element-offset/element-count) or
/// [`GpuBuffer::whole_view`], and bound at dispatch through
/// [`GpuBackend::dispatch_v`]. A view borrows its parent buffer, so the
/// borrow checker guarantees it cannot outlive the memory it points at;
/// it never allocates and is never read back directly — it is an
/// **operand** binding. Outputs stay whole buffers (bound via
/// `whole_view`).
///
/// The byte offset is element-aligned by construction (it is a multiple
/// of the parent buffer's element size). Backends with a device
/// storage-offset alignment limit (Vulkan's
/// `minStorageBufferOffsetAlignment`) reject views whose offset violates
/// that limit at dispatch time, naming the limit — alignment is a device
/// fact only the backend knows.
///
/// Weight sections are the motivating consumer: one buffer holds a
/// whole checkpoint data section, and each manifest entry binds as a
/// view of its byte span — no per-entry buffers, no repacking.
#[derive(Debug, Clone, Copy)]
pub struct GpuBufferView<'a> {
    buffer: &'a GpuBuffer,
    offset_bytes: u64,
    len_bytes: u64,
}

impl GpuBuffer {
    /// A view of `len_elements` elements starting at `offset_elements`.
    ///
    /// The span is validated against this buffer's element count:
    /// `offset_elements + len_elements` must be within the buffer, and
    /// `len_elements` must be non-zero (a zero-length storage binding is
    /// not a valid operand; empty outputs are skipped at dispatch, not
    /// bound).
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidBinding`] on a zero-length view or a span past
    /// the end of the buffer.
    pub fn view(&self, offset_elements: usize, len_elements: usize) -> Result<GpuBufferView<'_>> {
        if len_elements == 0 {
            return Err(GpuError::InvalidBinding {
                message: "zero-length view: a storage binding must cover at least one element"
                    .to_string(),
            });
        }
        if offset_elements > self.len {
            return Err(GpuError::InvalidBinding {
                message: format!(
                    "view offset {offset_elements} elements is past the end of a {}-element buffer",
                    self.len
                ),
            });
        }
        let remaining = self.len - offset_elements;
        if len_elements > remaining {
            // No endpoint arithmetic here: `offset + len` can overflow
            // `usize` (r1 P3-class trap: the error path itself must not
            // panic — `view(1, usize::MAX)`), and the two values are
            // each printed safely.
            return Err(GpuError::InvalidBinding {
                message: format!(
                    "view of {len_elements} elements at offset {offset_elements} exceeds the {remaining}-element remainder of a {}-element buffer",
                    self.len
                ),
            });
        }
        // The byte conversion cannot overflow: the span was validated
        // against `self.len`, and a real allocation of `len *
        // element_size` bytes exists by construction — the products are
        // bounded by that.
        let offset_bytes = (offset_elements * self.element_size) as u64;
        let len_bytes = (len_elements * self.element_size) as u64;
        Ok(GpuBufferView {
            buffer: self,
            offset_bytes,
            len_bytes,
        })
    }

    /// The whole buffer as a view — the view form of a whole-buffer
    /// binding.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidBinding`] if the buffer is empty (a
    /// zero-length binding is invalid; see [`GpuBuffer::view`]).
    pub fn whole_view(&self) -> Result<GpuBufferView<'_>> {
        self.view(0, self.len)
    }
}

impl<'a> GpuBufferView<'a> {
    /// The parent buffer this view points into.
    #[must_use]
    pub fn buffer(&self) -> &'a GpuBuffer {
        self.buffer
    }

    /// The byte offset of the view within its parent buffer.
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// The byte length of the view.
    #[must_use]
    pub const fn len_bytes(&self) -> u64 {
        self.len_bytes
    }
}

/// Handle to an in-flight asynchronous dispatch.
///
/// Created by [`GpuBackend::dispatch_async`]. Call [`Pulse::wait`]
/// to block until the GPU completes the dispatch. Multiple pulses
/// can be in flight simultaneously.
///
/// # Drop behaviour
///
/// When dropped, blocks until the dispatch completes (implicit join).
pub struct Pulse {
    pub(crate) raw: *mut c_void,
    pub(crate) wait_fn: fn(*mut c_void),
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for Pulse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pulse").field("raw", &self.raw).finish()
    }
}

unsafe impl Send for Pulse {}

/// RAII guard proving that host memory backing a zero-copy GPU buffer
/// is pinned and stable.
///
/// Created by [`GpuBackend::create_buffer_pinned`]. The lifetime `'a`
/// is bound to the input data slice — the borrow checker ensures the
/// host data outlives the handle (and thus the GPU buffer).
///
/// On discrete GPUs (device-local memory), this is a no-op — the buffer
/// is copied to VRAM and no host reference survives.
///
/// # Examples
///
/// ```ignore
/// let data = vec![1.0f32; 1024];
/// let (buffer, _pin) = gpu.create_buffer_pinned(&data)?;
/// // _pin borrows `data` — cannot reallocate `data` while _pin is alive.
/// // The borrow checker enforces this at compile time.
/// ```
pub struct BufferPinHandle<'a> {
    _lifetime: std::marker::PhantomData<&'a mut [u8]>,
}

impl<'a> std::fmt::Debug for BufferPinHandle<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPinHandle").finish_non_exhaustive()
    }
}

impl<'a> BufferPinHandle<'a> {
    /// Create a new pin handle bound to the given lifetime.
    ///
    /// This is called by [`GpuBackend::create_buffer_pinned`] — users do
    /// not construct it directly.
    pub fn new() -> Self {
        Self {
            _lifetime: std::marker::PhantomData,
        }
    }
}

impl<'a> Default for BufferPinHandle<'a> {
    fn default() -> Self {
        Self::new()
    }
}

/// Compile-time proof that no GPU operations are outstanding.
///
/// Required by [`GpuBackend::dispatch_verified_gc`] for GC-sensitive
/// contexts. Constructed via [`GpuBackend::prove_quiescent`] when
/// [`GpuBackend::is_quiescent`] returns true.
///
/// This proof certifies that the epoch counter was zero at construction
/// time — no dispatches were in-flight. Combined with the epoch tracking
/// in [`epoch::GpuEpochTracker`], this ensures GC compaction is safe.
#[derive(Clone, Copy, Debug)]
pub struct QuiescenceProof {
    _private: (),
}
unsafe impl Sync for Pulse {}

impl Drop for Pulse {
    fn drop(&mut self) {
        // Implicit join: wait for the dispatch to complete before cleanup
        (self.wait_fn)(self.raw);
        (self.drop_fn)(self.raw);
    }
}

impl Pulse {
    /// Block until the dispatch completes.
    pub fn wait(&self) {
        (self.wait_fn)(self.raw);
    }
}

// ── Trait ─────────────────────────────────────────────────────────

/// Backend-agnostic GPU compute interface.
///
/// Each backend implements this trait. Callers use [`init`] to
/// get the right backend for the current platform.
///
/// # Buffer binding
///
/// Buffers are bound by position in the `dispatch` call's `buffers`
/// slice — `buffers[0]` maps to `@group(0) @binding(0)` in WGSL,
/// `buffers[1]` maps to `@group(0) @binding(1)`, etc.
///
/// # Thread groups
///
/// The `workgroups` parameter is `(groups_x, groups_y, groups_z)`.
/// Each workgroup contains `threads_per_group` threads (default 256).
/// Use [`dispatch_ex`](GpuBackend::dispatch_ex) to specify a custom
/// threadgroup size.
pub trait GpuBackend: Sized {
    /// Initialise the GPU backend.
    ///
    /// On macOS Metal, returns the system default Metal device.
    /// On Vulkan, returns the first available discrete GPU.
    /// Memory strategy is auto-detected from hardware capabilities.
    fn init() -> Result<Self>;

    /// Initialise with an explicit memory strategy.
    ///
    /// Overrides the automatic detection. Use [`MemoryStrategy::DeviceLocal`]
    /// to force VRAM allocation on discrete GPUs, or [`MemoryStrategy::Unified`]
    /// to force host-visible memory even when device-local is available.
    fn init_with_strategy(_strategy: MemoryStrategy) -> Result<Self> {
        Self::init()
    }

    /// Compile WGSL source into a compute pipeline.
    ///
    /// The `entry_point` is the kernel function name in the WGSL source.
    /// Compilation happens at call time — cache the [`ComputePipeline`]
    /// if dispatching repeatedly.
    fn compile(&self, entry_point: &str, wgsl_source: &str) -> Result<ComputePipeline>;

    /// Compile with disk caching.
    ///
    /// On first call, behaves identically to [`compile`](GpuBackend::compile)
    /// and caches the compiled shader to disk. On subsequent calls with the
    /// same WGSL source, skips naga translation and loads the cached binary
    /// (SPIR-V on Vulkan, MSL on Metal).
    ///
    /// Cache location: `~/.cache/borsalino/` (respects `XDG_CACHE_HOME` on Linux).
    ///
    /// The default implementation delegates to [`compile`](GpuBackend::compile)
    /// without caching. Backends may override.
    fn compile_cached(&self, entry_point: &str, wgsl_source: &str) -> Result<ComputePipeline> {
        self.compile(entry_point, wgsl_source)
    }

    /// Allocate a GPU buffer and upload initial data.
    fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer>;

    /// Allocate an uninitialised GPU buffer of `len` elements.
    fn create_buffer_uninit<T: bytemuck::Pod>(&self, len: usize) -> Result<GpuBuffer>;

    /// Allocate a device-local GPU buffer and upload initial data.
    ///
    /// Unlike [`create_buffer`](GpuBackend::create_buffer), this buffer is
    /// allocated in device-local memory (VRAM on discrete GPUs) and persists
    /// across dispatches without CPU readback overhead. Use for model weights,
    /// activations, and other GPU-resident data.
    ///
    /// On unified memory systems (Apple Silicon, AMD APU, GB10), this is
    /// identical to [`create_buffer`](GpuBackend::create_buffer).
    ///
    /// Default implementation delegates to [`create_buffer`](GpuBackend::create_buffer).
    fn create_device_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer> {
        self.create_buffer(data)
    }

    /// Allocate an uninitialised device-local GPU buffer.
    ///
    /// Default implementation delegates to
    /// [`create_buffer_uninit`](GpuBackend::create_buffer_uninit).
    fn create_device_buffer_uninit<T: bytemuck::Pod>(&self, len: usize) -> Result<GpuBuffer> {
        self.create_buffer_uninit::<T>(len)
    }

    /// Create a zero-copy GPU buffer backed by the host slice.
    ///
    /// On unified memory systems (Apple Silicon, GB10), maps the host
    /// memory directly with no copy. The returned [`BufferPinHandle`]
    /// borrows the input data — the borrow checker ensures the host data
    /// outlives the handle (and thus the GPU buffer).
    ///
    /// On discrete GPUs, this falls back to a copy (identical to
    /// [`create_buffer`](GpuBackend::create_buffer)). The pin handle is
    /// a no-op.
    ///
    /// # GC Safety
    ///
    /// For WASM runtimes with a moving GC, combine this with
    /// [`is_quiescent`](GpuBackend::is_quiescent) — the GC checks
    /// quiescence before compacting memory that backs zero-copy buffers.
    fn create_buffer_pinned<'a, T: bytemuck::Pod>(
        &self,
        data: &'a [T],
    ) -> Result<(GpuBuffer, BufferPinHandle<'a>)> {
        let buf = self.create_buffer(data)?;
        Ok((buf, BufferPinHandle::new()))
    }

    /// Dispatch a compute pipeline across `workgroups` thread groups.
    ///
    /// Each workgroup contains 256 threads (1D layout) unless overridden
    /// via [`dispatch_ex`](GpuBackend::dispatch_ex).
    ///
    /// Buffers are bound to the kernel in slice order: `buffers[0]`
    /// → `@group(0) @binding(0)`, `buffers[1]` → `@group(0) @binding(1)`, etc.
    ///
    /// Blocks until the GPU completes the dispatch and the results
    /// are visible to the CPU.
    fn dispatch(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
    ) -> Result<()>;

    /// Dispatch with explicit threadgroup size.
    ///
    /// Like [`dispatch`](GpuBackend::dispatch), but each workgroup contains
    /// `threads_per_group` threads rather than the default 256.
    fn dispatch_ex(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<()>;

    /// Dispatch with buffer **views** (byte-ranged bindings).
    ///
    /// Like [`dispatch`](GpuBackend::dispatch), but each binding is a
    /// [`GpuBufferView`] — an element-aligned sub-range of an existing
    /// buffer — instead of a whole [`GpuBuffer`]. This is the substrate
    /// primitive for manifest-driven weight binding: one buffer holds a
    /// whole data section, and each entry binds as a view of its span.
    /// Whole buffers participate as `whole_view()`.
    ///
    /// Backends that impose a storage-offset alignment limit reject
    /// views whose offset violates it, naming the limit. The default
    /// threadgroup size matches [`dispatch`](GpuBackend::dispatch).
    fn dispatch_v(
        &self,
        pipeline: &ComputePipeline,
        views: &[GpuBufferView<'_>],
        workgroups: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_v_ex(pipeline, views, workgroups, (256, 1, 1))
    }

    /// The backend's storage-buffer offset alignment floor, in bytes.
    ///
    /// View offsets passed to [`dispatch_v`](GpuBackend::dispatch_v)
    /// must be a multiple of this. The default is 4 — the conservative
    /// floor for storage-buffer offsets; backends with a device limit
    /// (Vulkan's `minStorageBufferOffsetAlignment`, e.g. 16 on many
    /// NVIDIA devices) or a stricter documented floor should override.
    /// Backends enforce it at dispatch; consumers that pack section
    /// layouts for zero-copy binding read it here to pre-check.
    fn storage_offset_alignment(&self) -> u64 {
        4
    }

    /// Dispatch with buffer views and an explicit threadgroup size.
    ///
    /// Like [`dispatch_v`](GpuBackend::dispatch_v), but each workgroup
    /// contains `threads_per_group` threads rather than the default 256.
    fn dispatch_v_ex(
        &self,
        pipeline: &ComputePipeline,
        views: &[GpuBufferView<'_>],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<()>;

    /// Read the contents of a GPU buffer back to the CPU.
    fn read_buffer<T: bytemuck::Pod>(&self, buffer: &GpuBuffer) -> Result<Vec<T>>;

    /// Return a GPU-side timestamp in nanoseconds for profiling.
    ///
    /// Call before and after a dispatch to measure GPU execution time
    /// independent of CPU-side dispatch overhead:
    ///
    /// ```ignore
    /// let t0 = gpu.timestamp()?;
    /// gpu.dispatch(&pipeline, &buffers, (wgs, 1, 1))?;
    /// let elapsed_ns = gpu.timestamp()? - t0;
    /// ```
    fn timestamp(&self) -> Result<u64>;

    /// Number of dispatches that have begun but not yet completed.
    ///
    /// Zero means the GPU is idle — safe for a WASM runtime to compact
    /// memory. The default implementation returns `0` (no tracking).
    /// Backends with epoch tracking override this.
    ///
    /// See [`crate::epoch::GpuEpochTracker`] for the full GC safety protocol.
    fn in_flight(&self) -> u64 {
        0
    }

    /// True when no GPU operations are outstanding.
    ///
    /// The WASM runtime (e.g., Baedeker) calls this before GC compaction.
    /// If `false`, compaction must be deferred until the GPU quiesces.
    fn is_quiescent(&self) -> bool {
        self.in_flight() == 0
    }

    /// Construct a [`QuiescenceProof`] if the GPU is currently idle.
    ///
    /// Returns `None` if dispatches are in-flight. The WASM runtime calls
    /// this before GC compaction:
    ///
    /// ```ignore
    /// if let Some(proof) = gpu.prove_quiescent() {
    ///     // Safe to compact — no GPU operations outstanding
    ///     gc_compact();
    /// } else {
    ///     // Defer compaction until next epoch
    /// }
    /// ```
    fn prove_quiescent(&self) -> Option<QuiescenceProof> {
        if self.is_quiescent() {
            Some(QuiescenceProof { _private: () })
        } else {
            None
        }
    }

    /// Dispatch with verified workgroup divisibility AND GC quiescence.
    ///
    /// Like [`dispatch_verified`](GpuBackend::dispatch_verified), but also
    /// requires a [`QuiescenceProof`] certifying that no dispatches were
    /// in-flight at proof construction time. This is the strongest
    /// dispatch guarantee — use for GC-sensitive contexts.
    ///
    /// Note: the quiescence proof is a snapshot, not a lock. Between proof
    /// construction and this dispatch, the epoch counter is incremented
    /// (by this dispatch) and decremented (when it completes). The proof
    /// certifies that the GPU was idle immediately before this dispatch.
    fn dispatch_verified_gc(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
        _workgroup_proof: &WorkgroupProof,
        _quiescence_proof: &QuiescenceProof,
    ) -> Result<()> {
        self.dispatch_ex(pipeline, buffers, workgroups, threads_per_group)
    }

    /// Dispatch multiple kernels in a single command buffer.
    ///
    /// Amortises command-buffer creation and GPU-sync overhead across
    /// multiple dispatches. All dispatches execute before any results
    /// are visible to the CPU.
    ///
    /// The default implementation calls [`dispatch`](GpuBackend::dispatch)
    /// for each spec. Backends may override with a batched implementation.
    fn dispatch_many(&self, dispatches: &[DispatchSpec<'_>]) -> Result<()> {
        for spec in dispatches {
            self.dispatch_ex(
                spec.pipeline,
                spec.buffers,
                spec.workgroups,
                spec.threads_per_group,
            )?;
        }
        Ok(())
    }

    /// Dispatch with verified workgroup divisibility.
    ///
    /// The `proof` parameter confirms that `total_threads` is divisible by
    /// `threads_per_group`. Construct a proof via [`DispatchConfig::verify`].
    ///
    /// This is a safe wrapper around [`dispatch_ex`](GpuBackend::dispatch_ex)
    /// that eliminates the runtime divisibility check. Use in performance-critical
    /// paths where the dispatch configuration is known at compile time.
    fn dispatch_verified(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
        _proof: &WorkgroupProof,
    ) -> Result<()> {
        self.dispatch_ex(pipeline, buffers, workgroups, threads_per_group)
    }

    /// Dispatch a compute pipeline asynchronously.
    ///
    /// Returns a [`Pulse`] handle that can be waited on later.
    /// Unlike [`dispatch`](GpuBackend::dispatch), this does not block
    /// the caller. Multiple async dispatches can be in flight simultaneously.
    ///
    /// The default implementation calls [`dispatch`](GpuBackend::dispatch)
    /// and wraps the result in a no-op pulse. Backends may override with
    /// true async behaviour.
    fn dispatch_async(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        workgroups: (u32, u32, u32),
    ) -> Result<Pulse> {
        self.dispatch(pipeline, buffers, workgroups)?;
        Ok(Pulse {
            raw: std::ptr::null_mut(),
            wait_fn: |_| {},
            drop_fn: |_| {},
        })
    }
}

/// Spec for a single dispatch within [`GpuBackend::dispatch_many`].
#[derive(Clone, Copy)]
pub struct DispatchSpec<'a> {
    /// The compiled compute pipeline.
    pub pipeline: &'a ComputePipeline,
    /// Buffers to bind, in `@group(0) @binding(N)` order.
    pub buffers: &'a [&'a GpuBuffer],
    /// Number of threadgroups in (x, y, z).
    pub workgroups: (u32, u32, u32),
    /// Threads per threadgroup (default: 256, 1, 1).
    pub threads_per_group: (u32, u32, u32),
}

/// Configuration for a verified dispatch.
#[derive(Clone, Copy, Debug)]
pub struct DispatchConfig {
    /// Total thread count (workgroups_x × threads_x).
    pub total_threads: u32,
    /// Threads per workgroup.
    pub threads_per_group: u32,
}

/// Proof that a dispatch configuration has been validated for divisibility.
///
/// Created by [`DispatchConfig::verify`]. Pass to
/// [`GpuBackend::dispatch_verified`] to skip runtime divisibility checking.
#[derive(Clone, Copy)]
pub struct WorkgroupProof {
    _private: (),
}

impl DispatchConfig {
    /// Verify that the dispatch configuration satisfies workgroup divisibility.
    pub fn verify(self) -> Result<WorkgroupProof> {
        if self.total_threads % self.threads_per_group != 0 {
            return Err(GpuError::InvalidBinding {
                message: format!(
                    "total_threads ({}) not divisible by threads_per_group ({})",
                    self.total_threads, self.threads_per_group
                ),
            });
        }
        Ok(WorkgroupProof { _private: () })
    }

    /// Verify with explicit device limits.
    ///
    /// Checks:
    /// - workgroup divisibility (`total_threads % threads_per_group == 0`)
    /// - dispatch within device limits (workgroup count ≤ `max_workgroups`)
    ///
    /// Use this when you know the device's `max_compute_work_group_count`
    /// (queried from the backend at init time).
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidBinding`] if divisibility fails or if the
    /// computed workgroup count exceeds `max_workgroups`.
    pub fn verify_with_limits(self, max_workgroups: u32) -> Result<WorkgroupProof> {
        // Existing divisibility check
        self.verify()?;

        // New: dispatch limit check
        let workgroups = self.total_threads / self.threads_per_group;
        if workgroups > max_workgroups {
            return Err(GpuError::InvalidBinding {
                message: format!("workgroups ({workgroups}) exceeds device max ({max_workgroups})"),
            });
        }

        Ok(WorkgroupProof { _private: () })
    }
}

// ── Stub backend (compile-time sentinel) ──────────────────────────

/// Stub backend — no GPU backend compiled for this target.
#[cfg(not(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "vulkan", not(target_os = "macos"))
)))]
pub struct NoBackendStub;

#[cfg(not(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "vulkan", not(target_os = "macos"))
)))]
impl GpuBackend for NoBackendStub {
    fn init() -> Result<Self> {
        Err(GpuError::NoBackend)
    }
    fn compile(&self, _entry: &str, _wgsl: &str) -> Result<ComputePipeline> {
        Err(GpuError::NoBackend)
    }
    fn create_buffer<T: bytemuck::Pod>(&self, _data: &[T]) -> Result<GpuBuffer> {
        Err(GpuError::NoBackend)
    }
    fn create_buffer_uninit<T: bytemuck::Pod>(&self, _len: usize) -> Result<GpuBuffer> {
        Err(GpuError::NoBackend)
    }
    fn dispatch(
        &self,
        _pipeline: &ComputePipeline,
        _buffers: &[&GpuBuffer],
        _workgroups: (u32, u32, u32),
    ) -> Result<()> {
        Err(GpuError::NoBackend)
    }
    fn dispatch_ex(
        &self,
        _pipeline: &ComputePipeline,
        _buffers: &[&GpuBuffer],
        _workgroups: (u32, u32, u32),
        _threads_per_group: (u32, u32, u32),
    ) -> Result<()> {
        Err(GpuError::NoBackend)
    }
    fn dispatch_v_ex(
        &self,
        _pipeline: &ComputePipeline,
        _views: &[GpuBufferView<'_>],
        _workgroups: (u32, u32, u32),
        _threads_per_group: (u32, u32, u32),
    ) -> Result<()> {
        Err(GpuError::NoBackend)
    }
    fn read_buffer<T: bytemuck::Pod>(&self, _buffer: &GpuBuffer) -> Result<Vec<T>> {
        Err(GpuError::NoBackend)
    }
    fn timestamp(&self) -> Result<u64> {
        Err(GpuError::NoBackend)
    }
}

// ── Top-level initialiser ─────────────────────────────────────────

/// Initialise the best available GPU backend for the current platform.
///
/// - macOS: Metal (requires `metal` feature, enabled by default on macOS)
/// - Linux/Windows: Vulkan (requires `vulkan` feature)
/// - Otherwise: returns [`GpuError::NoBackend`]
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn init() -> Result<metal::MetalBackend> {
    metal::MetalBackend::init()
}

/// Initialise the Vulkan backend (Linux/Windows).
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub fn init() -> Result<vulkan::VulkanBackend> {
    vulkan::VulkanBackend::init()
}

/// Initialise with device-local memory (forces VRAM allocation on discrete GPUs).
///
/// Equivalent to `init_with_strategy(MemoryStrategy::DeviceLocal)`.
/// Use when you know you're on discrete hardware and want maximum throughput.
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub fn init_device_local() -> Result<vulkan::VulkanBackend> {
    vulkan::VulkanBackend::init_with_strategy(MemoryStrategy::DeviceLocal)
}

/// Stub backend — returned by `init()` when no GPU backend is available.
/// Exists solely to give `Result<impl GpuBackend>` a concrete type in
/// the fallback compilation path.
#[cfg(not(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "vulkan", not(target_os = "macos"))
)))]
pub fn init() -> Result<NoBackendStub> {
    Err(GpuError::NoBackend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epoch::GpuEpochTracker;

    /// A bare `GpuBuffer` for view-constructor tests — no backend needed:
    /// `view` is pure span arithmetic over `(len, element_size)`. The
    /// no-op drop fn makes dropping the null-raw handle safe.
    fn fake_buffer(elements: usize, element_size: usize) -> GpuBuffer {
        GpuBuffer {
            raw: std::ptr::null_mut(),
            len: elements,
            element_size,
            drop_fn: |_| {},
            contents_fn: |_| std::ptr::null(),
        }
    }

    /// r1 P1 regression: `view(1, usize::MAX)` must return an
    /// `InvalidBinding` error, not panic computing the error message
    /// (`offset + len` overflowed `usize` inside the `format!`).
    #[test]
    fn view_span_error_never_panics_on_huge_len() {
        let buf = fake_buffer(8, 4);
        // offset within, len saturating usize: the span check must
        // reject without endpoint arithmetic.
        let r = buf.view(1, usize::MAX);
        assert!(matches!(r, Err(GpuError::InvalidBinding { .. })), "{r:?}");
    }

    /// The zero-length and past-the-end rejections (backend-free).
    #[test]
    fn view_constructor_rejects_empty_and_past_end() {
        let buf = fake_buffer(8, 4);
        assert!(matches!(
            buf.view(0, 0),
            Err(GpuError::InvalidBinding { .. })
        ));
        assert!(matches!(
            buf.view(8, 1),
            Err(GpuError::InvalidBinding { .. })
        ));
        assert!(matches!(
            buf.view(9, 1),
            Err(GpuError::InvalidBinding { .. })
        ));
        // The maximal VALID view is fine.
        assert!(buf.view(0, 8).is_ok());
        assert!(buf.view(7, 1).is_ok());
    }

    #[test]
    fn dispatch_config_verify_pass() {
        let config = DispatchConfig {
            total_threads: 1024,
            threads_per_group: 256,
        };
        assert!(config.verify().is_ok());
    }

    #[test]
    fn dispatch_config_verify_fail() {
        let config = DispatchConfig {
            total_threads: 1000,
            threads_per_group: 256,
        };
        assert!(config.verify().is_err());
    }

    #[test]
    fn dispatch_verified_accepts_proof() {
        let config = DispatchConfig {
            total_threads: 1024,
            threads_per_group: 256,
        };
        let proof = config.verify().unwrap();
        // Proof is clone+copy
        let _proof2 = proof;
    }

    #[test]
    fn buffer_pin_handle_default_is_valid() {
        let _handle: BufferPinHandle<'static> = BufferPinHandle::default();
    }

    #[test]
    fn buffer_pin_handle_binds_lifetime() {
        let data = vec![1u32, 2, 3, 4];
        let _handle: BufferPinHandle<'_> = BufferPinHandle::new();
        // The handle's lifetime is bounded by the scope, same as data.
        // This compiles — the handle can coexist with data.
        drop(data);
    }

    #[test]
    fn quiescence_proof_constructed_when_idle() {
        let tracker = GpuEpochTracker::new();
        assert!(tracker.is_quiescent());
        // A quiescent tracker would produce a proof
        assert_eq!(tracker.in_flight(), 0);
    }

    #[test]
    fn quiescence_proof_denied_when_in_flight() {
        let tracker = GpuEpochTracker::new();
        tracker.begin_dispatch();
        assert!(!tracker.is_quiescent());
        assert_eq!(tracker.in_flight(), 1);
        tracker.end_dispatch();
        assert!(tracker.is_quiescent());
    }

    #[test]
    fn verify_with_limits_passes_when_within_bounds() {
        let config = DispatchConfig {
            total_threads: 1024,
            threads_per_group: 256,
        };
        // 4 workgroups, max 65535 — should pass
        assert!(config.verify_with_limits(65535).is_ok());
    }

    #[test]
    fn verify_with_limits_fails_when_exceeds_max() {
        let config = DispatchConfig {
            total_threads: 1_048_576,
            threads_per_group: 1,
        };
        // 1_048_576 workgroups, max 65535 — should fail
        assert!(config.verify_with_limits(65535).is_err());
    }

    #[test]
    fn verify_with_limits_still_checks_divisibility() {
        let config = DispatchConfig {
            total_threads: 1000,
            threads_per_group: 256,
        };
        // Not divisible AND within limits — should fail on divisibility
        assert!(config.verify_with_limits(65535).is_err());
    }

    // ── GPU kernel tests (real hardware; skip gracefully when headless) ──

    /// Sign of the geometric product of basis blades `i`, `j` in Cl(n,0):
    /// `(-1)^s` where `s` counts bit pairs (a, b), a set in `i`, b set in
    /// `j`, a > b. Self-contained twin of `numerical_check::blade_product_sign`
    /// so this test runs without the `verify` feature.
    fn blade_sign(i: usize, j: usize) -> f32 {
        let mut swaps = 0u32;
        let mut remaining = i;
        while remaining != 0 {
            let a = remaining.trailing_zeros();
            remaining &= remaining - 1;
            swaps += (j & ((1usize << a) - 1)).count_ones();
        }
        if swaps % 2 == 0 { 1.0 } else { -1.0 }
    }

    /// CPU reference for `kernels::GEOMETRIC_PRODUCT_BATCHED` on one
    /// multivector pair — scatter form, matching the repo's reference
    /// style in `numerical_check.rs` (contribution of a[i]·b[j] lands on
    /// blade `i ^ j` with the independently-computed sign).
    fn cpu_gp(a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len().min(b.len())];
        for (i, &ai) in a.iter().enumerate() {
            if ai == 0.0 {
                continue;
            }
            for (j, &bj) in b.iter().enumerate() {
                if bj == 0.0 {
                    continue;
                }
                let blade = i ^ j;
                out[blade] += blade_sign(i, j) * ai * bj;
            }
        }
        out
    }

    /// `GEOMETRIC_PRODUCT_BATCHED` with a batch that is NOT a multiple of
    /// 8 (256 threads / 32 blades) — the `div_ceil` dispatch leaves tail
    /// invocations whose flat index runs past `out_batch`. The kernel's
    /// early-out guard must clip exactly those tails: every multivector
    /// still computes the exact geometric product (the guard must not
    /// over-clip), and no out-of-bounds store occurs (the guard must
    /// exist — naga's bounds-check policy is Unchecked for SPIR-V/MSL
    /// output, so the OOB store would be silent memory corruption).
    #[test]
    #[serial_test::serial]
    fn gp_batched_non_multiple_of_8_batch() {
        use crate::kernels::GEOMETRIC_PRODUCT_BATCHED;

        let gpu = match crate::init() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("skipping: no GPU backend ({e})");
                return;
            }
        };

        const BLADES: usize = 32;
        let batch: usize = 13; // 13 multivectors: 416 threads → 2 workgroups
        // → 96 tail threads past the buffer end
        let flat = batch * BLADES;

        // Sign table: table[i][j][k] nonzero only at k = i ^ j.
        let mut sign_table = vec![0.0f32; BLADES * BLADES * BLADES];
        for i in 0..BLADES {
            for j in 0..BLADES {
                sign_table[i * BLADES * BLADES + j * BLADES + (i ^ j)] = blade_sign(i, j);
            }
        }

        // Deterministic binary {0,1} inputs — the exact-match protocol's
        // requirement: with ±1/0 sign terms, every partial sum is an exact
        // integer in f32, so CPU and GPU accumulation orders cannot differ
        // in rounding (FMA contraction included).
        let a_batch: Vec<f32> = (0..flat).map(|i| ((i % 5) < 2) as u32 as f32).collect();
        let b_batch: Vec<f32> = (0..flat).map(|i| ((i % 7) < 3) as u32 as f32).collect();

        let pipeline = gpu
            .compile("gp_batched", GEOMETRIC_PRODUCT_BATCHED)
            .unwrap();
        let buf_sign = gpu.create_buffer(&sign_table).unwrap();
        let buf_a = gpu.create_buffer(&a_batch).unwrap();
        let buf_b = gpu.create_buffer(&b_batch).unwrap();
        let buf_out = gpu.create_buffer_uninit::<f32>(flat).unwrap();

        // The example's dispatch shape: div_ceil(flat / 256) workgroups.
        let wgs = (flat as u32).div_ceil(256);
        gpu.dispatch(
            &pipeline,
            &[&buf_sign, &buf_a, &buf_b, &buf_out],
            (wgs, 1, 1),
        )
        .unwrap();

        let result: Vec<f32> = gpu.read_buffer(&buf_out).unwrap();
        assert_eq!(result.len(), flat);

        for mv in 0..batch {
            let base = mv * BLADES;
            let expected = cpu_gp(&a_batch[base..base + BLADES], &b_batch[base..base + BLADES]);
            for k in 0..BLADES {
                assert_eq!(
                    result[base + k],
                    expected[k],
                    "multivector {mv} blade {k} — guard over-clipped or wrong result"
                );
            }
        }
    }
}
