# Changelog

All notable changes to this crate are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com), and the crate
follows [Semantic Versioning](https://semver.org).

## [Unreleased]

### Added — T3a: L3 activations and the transcendental equivalence class

- The tolerance machinery: `EquivalenceClass` (Exact / Transcendental)
  declared per op (default exact — overriding it is a reviewed
  contract decision), per-seam measured bounds, and the `gpu_l3`
  probe that measures this hardware's `exp`/`tanh`/`1/sqrt` distances
  against CPU libm (tanh <= 1 ulp; exp <= 2 ulp normally, 30 ulp at
  the top of the finite range; 1/sqrt <= 2 ulp).
- `tanh` — elementwise, the WGSL intrinsic vs CPU `f32::tanh`.
- `gelu_tanh` — the candle `GeluApproximate` chain (Ijima's pin,
  Katakuri `Activation::GeluTanh`), same literals and order on both
  doors; `gelu_erf` is deferred until a consumer names it.
- `layer_norm` — trailing-axis normalization with affine and runtime
  `eps` (bits in the u32 params buffer): an add-only mean (bit-exact),
  a one-fma-per-term variance (single-rounded both doors), and the
  `1/sqrt` tail seam. Zero trailing axis rejects
  (`EmptyTrailingAxis`); exact-division constant rows are pinned
  bit-exact; the mean-division seam amplified by cancellation is
  measured and bounded on a relative ruler.
- `softmax` — max-subtracted over the trailing axis, one invocation
  per leading row; the max subtraction is the numerics contract
  (mutation-verified). Zero trailing axis rejects.
- `transpose_last2` — `[..., S, D] -> [..., D, S]`, a pure permutation
  (bit-exact); the K^T enabler for T3b's composed attention.
- All five through both doors (harness entries + typed methods), with
  the empty/error contracts, repeat-dispatch determinism, and four
  mutation checks (max-subtraction drop, eps drop, index swap, gelu
  literal corruption — each kills its tests).

### Fixed — T2d-2 review round 1

- The weight-store test fixture hardcoded a 32-byte second-entry
  offset, which would ERROR on any device whose storage-offset
  alignment limit exceeds 32 (e.g. 256 on some iGPUs) — the store's
  pre-check would reject the fixture, not the code under test. The
  fixture now pads the offset up to the backend's reported alignment
  (r1 P2).
- The empty-contract equivalence set was missing two of the claimed
  comparisons: zero-token `masked_mean` (`[1,0,3]+[1,0]` → zeros) and
  zero-`D` `batched_matmul` (`[1,1,2,0]×[1,1,0,2]` → zeros) — both now
  pinned against the harness door's dispatched results, bit-for-bit
  (r1 P2).
- CPU-only guard-order regressions added (r1 P2): the `from_host` span
  check, the store's manifest validation, and the store's alignment
  pre-check each provably fire BEFORE the backend call — ErrBackend
  (with its declared limit overridden to 16) distinguishes gate errors
  from upload failures. The op-level gate order is the same gate
  machinery the harness door's ErrBackend regressions already pin.

### Added — T2d-2: the consumer-facing typed execution API (feature `gpu`)

- `gpu::typed::GpuTensor<B>` — a typed, device-resident f32 tensor
  (owning `GpuBuffer` + row-major layout + `Arc<TensorGpu>`): upload
  once (`from_host`), read back once (`to_host`), op methods borrow
  operands and allocate only the output. `TensorGpu::into_shared` makes
  the executor shareable; its pipeline caches moved behind `RefCell`
  so every entry takes `&self` (the harness entries keep their
  behavior; `&mut` callers coerce).
- `gpu::typed::GpuTensorRef<'a>` — a borrowed operand: a
  `GpuBufferView` + layout, produced by `GpuTensor::as_ref` or the
  weight store. Empty tensors are view-less (zero-length storage
  bindings are invalid); ops settle the empty contracts before
  binding, returning the CONTRACT VALUES the kernels compute (sum of
  empty = `0.0`, zero-inner-dim GEMM = zeros, zero-row norms/means =
  zeros; `max` of empty still rejects) — each pinned against the
  harness door's dispatched result, bit-for-bit.
- `gpu::weights::WeightStore` — a Katakuri checkpoint's whole data
  section as ONE device buffer, entries bound as per-entry views
  (T2d-1's substrate primitive): `device` (one upload; the
  `ValidatedCheckpoint` flow) and `pinned` (unified-memory zero-copy,
  host bytes borrowed through the pin handle), `get(name)` lending a
  `GpuTensorRef`. Entry offsets are checked against
  `GpuBackend::storage_offset_alignment` at build (a new trait method
  — default 4, Vulkan overridden with the device limit; the 5080
  reports 16) and misaligned entries reject with the entry's name and
  the limit: the store reports, it does not silently repack.
- Ops through the typed door: `relu`, `add`/`mul`/`broadcast_div`
  (broadcast included, stride-mapped), `gather` (indices upload per
  call by design), `sum`, `max`, `rowwise_l2_norm`, `masked_mean`,
  `matmul`, `batched_matmul` — every one behind the same four-layer
  gate as the harness entries.
- The flagship equivalence: a chained `matmul → relu → sum` through
  the typed door equals the same chain through the harness door
  bit-for-bit on the same backend instance; mutation-verified
  (output-first binding, a 4-byte store-offset shift, and a lying
  empty-sum contract each kill their test).

### Fixed — T2c review round 1

- Overflow-class shapes panicked before the zero could matter (r1 P1):
  `[MAX,MAX,MAX,0] x [MAX,MAX,0,0]` overflowed u64 computing `B*H*S`
  BEFORE multiplying by the trailing zero — the "widened" product still
  overflowed. `dim_product` now scans for a zero dimension FIRST (any
  zero → empty output, exact), then checked-multiplies; all-nonzero
  products that exceed u64 reject with a named error (the gate rejects
  them as > u32::MAX anyway).
- Public `BatchedMatMul::params` panicked on overflowing u32 stride
  products (r1 P2 — the method is public with no documented
  precondition): stride products are now zero-aware (a zero factor →
  stride 0, unused) and checked — overflow rejects. The entry path
  cannot reach the overflow (span checks bound S*D <= u32::MAX); the
  defense is for direct calls.
- Coverage added: H=0 and S=0 empty-output arms, the two overflow
  regressions (CPU-only, ErrBackend), and a second-call cache+correct
  assertion.

### Added — T2c: GEMM kernels (feature `gpu`)

- `matmul` (`[M,K] x [K,N] -> [M,N]`) and `batched_matmul`
  (`[B,H,S,D] x [B,H,D,T] -> [B,H,S,T]`) as FixedOrderGemm kernels:
  one invocation per output element, K contraction strictly ascending,
  one `fma` request per term — the CPU reference's accumulation order
  and term granularity. The batch/head walk and the output-element
  parallelism add no accumulation. Guards before indexing (the #74 r1
  lesson applied from the start): missing-shape and wrong-rank calls
  reject without panicking (CPU-only `ErrBackend` regressions);
  u64-widened output counts.
- Empty-output contracts: `M`/`N`/`B`/`H`/`S`/`T` zero writes nothing;
  `K`/`D` zero produces an all-zero output (an empty contraction
  accumulates to `0.0`, matching the CPU loop).
- CPU gemm term granularity switched to one `mul_add` request per term
  (the same explicit-fusion request as T2b's reductions; existing T1
  fixtures are exact-product cases — unaffected).
- 11-test `gpu_l2` suite: independent triple-loop oracles, order
  sensitivity (ascending-vs-descending K differs in bits — pinned),
  empty/zero-dimension contracts, mismatch rejections, determinism,
  pipeline cache. Mutation-verified: reversed K order and swapped
  batched slice strides each fail their oracle.
- GEMM has no architecture-precision tail op: outputs compare
  bit-exact (empirically, for tested fixtures, on stacks that pass the
  `fma` semantics probe).

### Fixed — T2b review round 2

- The "same rounding sequence by construction" claim was false (r2 P1,
  reopened with spec evidence): WGSL's `fma` accuracy is "inherited
  from e1*e2+e3" — a backend may LEGALLY evaluate it unfused
  (discriminator: x=1+2⁻²³, y=1-2⁻²³, z=-1 → fused exactly -2⁻⁴⁶,
  unfused exactly 0). The docs now state there is NO spec-level
  accumulator guarantee; instead the `gpu_fma_backend_semantics_probe`
  test compiles the discriminator kernel through the backend and
  REQUIRES the single-rounded answer — a stack with unfused `fma`
  fails the probe. The 5080 passes (single-rounded). The probe checks
  a STANDALONE kernel; the reduction oracle tests compare final
  outputs (ulp-bounded where division/sqrt tails could mask sub-ulp
  accumulator deviations) — accumulator equality is claimed for the
  tested fixtures, not verified as a full rounding sequence.
- bytemuck re-export moved out of the determinism module's doc block
  (r2 P3).

### Fixed — T2b review round 1

- Reduction entries indexed shapes before validating them (r1 P1):
  empty shape lists and short-rank shapes PANICKED at `dims()` before
  the gate could reject. Arity + rank guards now run first, the
  masked-mean `B*D` product is u64-widened (u32 multiply could overflow
  before the gate compared it), and CPU-only `ErrBackend` regression
  tests pin all three reproductions (no GPU needed — the reviewer's
  technique, made permanent).
- Documentation no longer claims WGSL forbids reassociation/fusion (it
  promises nothing of the kind — r1 P1): both sides request the fused
  operation explicitly, and the evidence is empirical — the standalone
  semantics probe plus fixture oracles (r3/r4 scoped the wording
  further).
- Precision docs now include BroadcastDiv's finite results in the
  architecture-precision seam, and mark the ulp bounds as observed on
  this stack rather than portable guarantees (r1 P2).
- `borsalino-tensor` now depends on the workspace `borsalino` by path
  (version+path — publish-compatible): the version-only dep resolved
  ambiguously and could compile against the published crate instead of
  the local tree.
- `borsalino` re-exports `bytemuck` so external `GpuBackend`
  implementors (tests, spies) can name the `Pod` bound.

### Added — T2b: broadcast execution + fixed-order reductions (feature `gpu`)

- Broadcast execution: `Add`/`Mul`/`BroadcastDiv` with unequal shapes
  run stride-mapped kernels (params: `[rank, out_dims, lhs_strides,
  rhs_strides]`; de-linearization from the fastest axis down). Equal
  shapes keep the T2a elementwise pipeline. The r2 "broadcasting not
  yet supported" rejection is gone — incompatible shapes still reject
  at the shape rule. `execute_binary` is now bounded by the new
  `BroadcastKernel` trait (compile-time: only 2-input all-f32
  Broadcast-rule ops fit).
- Reductions, preserving the CPU reference's exact parenthesization
  (one invocation per output element, sequential within): `sum` (empty
  input sums to `0.0`), `max` (strictly-`>` earliest-wins; empty input
  rejects with `EmptyReduction` before dispatch), `rowwise_l2_norm`
  (`[R,C]→[R]`, parallel across rows), `masked_mean`
  (`[B,S,D]+[B,S]→[B,D]`, all-zero mask rows are `0.0`, zero-width
  outputs skip dispatch).
- **Term granularity is now one fused multiply-add** in
  `masked_mean`/`rowwise_l2_norm` accumulations — WGSL `fma`, CPU
  `mul_add`. WGSL guarantees nothing about contraction or `fma`
  rounding (accuracy "inherited from e1*e2+e3"); both sides REQUEST
  the fused operation so a conforming single-rounding backend computes
  the same values, and the backend semantics probe checks that
  property per stack. Accumulator equality is empirical (probe +
  fixture oracles), not a spec guarantee. Order unchanged; CPU T1
  tests unaffected (their fixtures are exact-product cases).
- **New GPU equivalence seam, documented in the `gpu` module docs**:
  f32 division and `sqrt` are architecture-precision on this stack
  (observed ≤1 and ≤2 ulp vs correctly-rounded — observed bounds, not
  portable guarantees; the same oracle tests measure any other stack).
  Affected: `masked_mean`, `rowwise_l2_norm`, and finite `div` results
  whose exact quotient is not representable. Determinism stays
  unconditional. NaN payloads are platform-defined (`0/0` emits
  `0x7FFFFFFF` on GPU vs canonical quiet NaN on CPU) — NaNs compare by
  class.
- 16-test `gpu_l1` suite: independent broadcast oracle (right-aligned
  stride reference), reduction oracles, determinism, pipeline-cache,
  empty/edge cases. Mutation-verified: broadcast order and reversed
  sum order both fail their oracles.

### Added — T2a: GPU execution through Borsalino (feature `gpu`)

- `gpu` feature + `gpu` module: `TensorGpu<B: GpuBackend>` executes
  contracted ops as WGSL kernels (compile-once-per-op cache, operands
  in port order with output last and op-params buffers after it);
  `GpuKernel` binds an op type to its source/entry/params.
- Kernels for the BitExact op class: `relu`, `add`/`mul` (same-shape),
  `gather`, `transpose_2d` (shape carried in a trailing u32 params
  buffer — not recoverable from binding lengths).
- Equivalence gates: every kernel runs against the T1 CPU oracle with
  bit-identical comparison on the normal range, plus repeat-dispatch
  determinism. Mutation-checked (a passthrough relu mutant fails).
- **Subnormal policy (FTZ/DAZ), the GPU equivalence seam:** dispatch
  determinism is unconditional; oracle bit-equality holds on the normal
  range. Subnormals flush to a sign-preserving zero (inputs AND
  results), and comparisons read them as zero — Vulkan/Metal permit
  both, WGSL cannot disable them, and the hardware (RTX 5080)
  exercises both. Pinned as contract by
  `gpu_subnormal_flush_rule_is_sign_preserving_and_daz`. Katakuri's
  TrustPolicy keeps subnormal weights — consumers moving them to GPU
  accept the flush.
- New `TensorError::GpuDispatch` taxonomy variant (op-named backend
  failures).

### Added — issue #71 requirements (from Amari Cohort 8, the first T1 consumer)

- `ops::l3` module with `Relu` — the first activation op, so
  `katakuri::model::Activation::Relu` maps onto a contracted kernel.
  Elementwise, `DeterminismClass::BitExact`, shape-identity. The
  contract pins the comparison form `if x > 0.0 { x } else { 0.0 }`
  (NOT `f32::max`, whose `-0.0` vs `+0.0` result is unspecified):
  positives and subnormals pass through bit-identically, everything
  else maps to `+0.0`.
- `ops::l2::Transpose2D` — `[R, C] -> [C, R]` with the new
  `ShapeRule::Transpose2D` (rank-2 enforced). Removes the per-consumer
  weight-permute step: Katakuri's canonical `[out, in]` weights
  transpose once onto `matmul`'s `[K, N]` right operand. Pure
  permutation, `BitExact` by construction. Index arithmetic widened to
  `u64` before multiplying (valid `[65536, 65537]` overflowed `u32` at
  `c = 65536`); empty shapes early-return after the full gate
  (proportional-to-rows work on `[n, 0]` eliminated).
- `Shape::squeeze` / `Shape::flatten` — pure layout reinterpretations
  for head-code rank juggling (`[rows, 1]` -> `[rows]`; any rank -> one
  axis). No data moves. `flatten` is fallible: a count above `u32::MAX`
  has no rank-1 representation and rejects as `FlattenOverflow` rather
  than silently changing the element count.
- `BroadcastDiv` naming note: broadcasting is symmetric NumPy-style;
  the prefix is a usage convention (divisor is the broadcast operand at
  every real call site), not a direction claim.

### Deferred (with reasoning)

- `tanh` / `gelu_erf` / `gelu_tanh`: transcendental tolerance classes
  need the tolerance machinery (handover §5) — next slice, with `Relu`
  mapping first.
- SmallVec / const-generic shapes: breaking to the public API and
  perf-motivated; measure before changing.
- Katakuri-side companion (`MlpSpec::from_parts` validated constructor):
  filed as Katakuri #21.
