# T2d — Consumer-facing typed execution API (substrate views + buffer reuse + weight binding)

**Status**: APPROVED (operator chose **C — substrate buffer views** over
per-entry buffers A and offset params B; 2026-11-25)
**Branches**: `feat/gpu-buffer-views` (T2d-1, borsalino core) →
`feat/tensor-t2d-typed-api` (T2d-2, borsalino-tensor), off `develop` @
`b691c00`
**Predecessors**: T2a (#73), T2b (#74), T2c (#75) — all merged. This unit
is the `T2b+` deferral recorded in `borsalino-tensor/src/gpu/mod.rs`
module docs.

## 1. The gap

`TensorGpu`'s `execute_*` entries are a **verification harness**, not an
execution API: every call uploads operands from host slices, allocates a
fresh output buffer, dispatches, and reads the result back. A composed
embedding path (gather → GEMMs → …) pays a host round-trip per step, and
weights re-upload on every use. The kernels, pipelines, gates, and
contracts are all verified — this unit changes only **where buffers live
and who owns them**. No kernel WGSL changes; no new ops.

## 2. T2d-1 — `GpuBufferView` in the borsalino substrate

The substrate binds whole buffers today (`dispatch`/`dispatch_ex` take
`&[&GpuBuffer]` and bind `offset(0).range(WHOLE_SIZE)`). Views are added
without touching the existing surface:

```rust
/// A borrowed, byte-ranged view into an existing GpuBuffer.
pub struct GpuBufferView<'a> {
    buffer: &'a GpuBuffer,
    offset_bytes: u64,
    len_bytes: u64,
}

impl GpuBuffer {
    /// View at (element offset, element count); span-validated against
    /// the buffer's own element count.
    pub fn view(&self, offset_elements: usize, len_elements: usize)
        -> Result<GpuBufferView<'_>>;
    /// The whole buffer as a view.
    pub fn whole_view(&self) -> GpuBufferView<'_>;
}

impl GpuBackend {
    fn dispatch_v(&self, pipeline: &ComputePipeline,
                  views: &[GpuBufferView<'_>], workgroups: (u32, u32, u32))
        -> Result<()>;
    fn dispatch_v_ex(...threads_per_group...) -> Result<()>;
}
```

- **Vulkan**: the bind path changes from `offset(0).range(WHOLE_SIZE)`
  to `offset(view.offset_bytes).range(view.len_bytes)`. The offset must
  satisfy the device's `minStorageBufferOffsetAlignment` — zunesha
  already exposes it in `DeviceLimits` ("affects how consumers bind
  buffer slices"); Borsalino reads it at init and **rejects misaligned
  views at dispatch** with a named error (`offset X, alignment Y`),
  because the limit is a device fact only the backend knows.
- **Metal**: `[encoder setBuffer:offset:atIndex:]` takes the offset
  directly (Metal's storage-buffer offset floor is 4 bytes; f32 views
  are 4-aligned by construction). Compile-verified (`cargo check
  --target aarch64-apple-darwin` — the established cross-target gate);
  runtime-verified when Metal hardware runs it.
- **Stub** backend: errors, as its other methods do.
- `dispatch_v`/`dispatch_v_ex` are **required trait methods** — a
  backend that cannot bind views fails at compile time, not silently.
  This is the one breaking edge for external `GpuBackend` implementors;
  the workspace's own backends and test backends all implement it.
  borsalino versions as 0.9.0 at release time (bump rides the release
  train, not the feature branch).
- **Views are binding-time only**: they borrow the parent and carry a
  byte range; they never allocate, never read back (a view is an input
  operand), and never outlive the parent buffer. Outputs remain
  whole buffers (allocated by the caller, passed as `whole_view()`).

### T2d-1 verification

- A trivial WGSL kernel reading through a view at an element offset:
  bytes at the offset, exactly (offset arithmetic is the risk).
- `whole_view` dispatch is bit-identical to plain `dispatch`.
- Span validation: `offset+len` beyond the buffer rejects; zero-length
  view rejects (a storage range of 0 is not a valid binding).
- Alignment rejection: an offset violating the device's limit rejects
  with the limit named (on the 5080 the limit is expected ≈16; the test
  queries it rather than assuming).
- Views cannot outlive the parent (borrow checker — pinned by a
  compile-fail-style doctest or a doc note; the type system enforces).

## 3. T2d-2 — `GpuTensor`, `WeightStore`, and the shared executor

```rust
// The executor becomes shareable; its pipeline cache moves behind
// RefCell so harness entries take &self (existing &mut callers coerce).
TensorGpu::into_shared(self) -> Arc<TensorGpu<B>>;

/// A typed, device-resident f32 tensor. OWNS its buffer.
pub struct GpuTensor<B: GpuBackend> {
    ctx: Arc<TensorGpu<B>>,
    buffer: GpuBuffer,
    layout: TensorLayout,
}

/// A borrowed operand: a view into a parent buffer (a weight section
/// entry, or a whole activation tensor).
pub struct GpuTensorRef<'a, B: GpuBackend> {
    buffer: GpuBufferView<'a>,
    layout: TensorLayout,
}

impl GpuTensor<B> {
    fn from_host(ctx, &[f32], shape) -> Result<Self>;   // one upload
    fn to_host(&self) -> Result<Vec<f32>>;              // one readback
    fn as_ref(&self) -> GpuTensorRef<'_, B>;            // whole view
    fn relu(&self) -> Result<Self>;                     // &self ops
    fn add(&self, rhs: &GpuTensorRef<'_, B>) -> Result<Self>;
    fn mul / div / matmul / batched_matmul / sum / max /
        rowwise_l2_norm / masked_mean ...               // L0–L2 set
    fn gather(&self, indices: &[u32]) -> Result<Self>;  // runtime u32
}

/// Manifest-driven weight binding over ONE section buffer.
pub struct WeightStore<B: GpuBackend> { /* section GpuBuffer + manifest + bindings */ }
WeightStore::device(ctx, &TensorManifest, data: &[u8]);      // owned section upload
WeightStore::pinned(ctx, &TensorManifest, data: &'a [u8]);   // zero-copy on unified memory
store.get("q_proj.weight") -> Option<GpuTensorRef<'_, B>>;
```

- Every op runs the **same four-layer gate** (entry-arity → dtype →
  contract gate → op policy) over the tensors' layouts, then binds the
  operand views + a freshly allocated output buffer through
  `dispatch_v` — the dispatch core is shared with the harness entries.
- **One section buffer, per-entry views** (the C payoff): `device`
  uploads the whole data section once; each entry is a `GpuTensorRef`
  viewing its byte span. `pinned` maps the host section directly
  (zero-copy on unified memory, copy on discrete), mirroring
  Borsalino's `create_device_buffer`/`create_buffer_pinned` duality;
  the pin handle is held by the store.
- **Alignment surfacing**: a manifest whose entry offsets violate the
  backend's storage-offset limit (4-aligned but not 16-aligned, say)
  rejects at store build with the entry name and the limit. Katakuri's
  manifest can adopt alignment-aware packing in a future co-design —
  this crate reports, it does not silently repack (a repack would not
  be zero-copy).
- `gather`'s indices are runtime-computed `u32`, not f32 checkpoint
  data — they upload per call by design, mirroring the harness entry.

### T2d-2 verification

- Same oracle discipline as T2a–T2c per op, through the typed door.
- **Chained no-round-trip test**: a 3-op chain (matmul → relu → sum)
  through typed tensors equals the same chain through the harness
  entries, bit-for-bit, on the 5080.
- WeightStore: golden manifest → store → op execution equals the CPU
  reference fed the same span; `device` and `pinned` agree bit-for-bit;
  T0's malformed manifests (unaligned, overlapping) still reject.
- CPU-only `ErrBackend` regressions: guard order (gate before backend
  call) for every typed entry; no panics on malformed shapes.
- Mutation check: a broken binding order (output first) must fail the
  chained test. Determinism: repeat-dispatch bit-identical.
- The `mod.rs` deferral note is rewritten (T2b+ has landed).

## 4. Decision record — why C

The operator chose substrate views over per-entry device buffers (A) and
kernel offset params (B). C is the most invasive now (vulkan + metal +
stub + a 0.9.0 minor bump) but the only design where manifest-driven
zero-copy is a substrate capability rather than a tensor-layer
workaround: one section buffer, views bound at dispatch, Metal's offset
binding and Vulkan's descriptor offset/range are the native primitives,
and zunesha already anticipated the query (`DeviceLimits`). A rewrites
nothing but pays N uploads and no view semantics forever; B pollutes
every verified kernel with offset params for a consumer that does not
exist yet (Ijima is CPU-path; Quantizon's win is the T3 fused kernel).

## 5. Non-goals

- L3 composition ops and the fused attention kernel (T3).
- Any WGSL kernel change.
- Katakuri changes (manifest packing co-design is a follow-up surfaced
  by the alignment error, not built here).
- Ijima forward pass; autodiff/training; quantization — handover scope.
