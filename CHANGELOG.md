# Changelog

All notable changes to Borsalino are documented in this file.

## [0.9.1] — 2026-12-21

### Fixed — the publish workflow's pin guard (the v0.9.0 tag's failure)

- The root 0.9.0 published on the v0.9.0 tag, but the pin guard then
  failed on its own string comparison: `cargo metadata` normalizes
  the tensor crate's `borsalino = "0.9"` requirement to `"^0.9"`, so
  the guard compared `"^0.9"` against `"0.9.0"` and refused. The
  guard now strips the caret before comparing. This patch release
  carries the corrected guard and publishes the root 0.9.1 and
  borsalino-tensor 0.1.0 (pinned to `borsalino 0.9.1`) together.

## [0.9.0] — 2026-12-18

The tensor compute layer ships for real: **borsalino-tensor 0.1.0**
publishes alongside the root — the typed op-set contract (T0), the CPU
reference, the GPU door (Vulkan + Metal), the fused attention, and the
golden-verified embedding path. The release was held one cycle by the
Metal tensor gate (PR #85) while the substrate's Metal path was
remediated (PRs #86–#91) — the hold cleared with every finding fixed
and measured.

### Changed — the two-crate release train

- The release workflow now publishes **borsalino-tensor** after the
  root, with a version-pin guard (the tensor crate's `borsalino` dep
  must match the root's publishing version) and a namespaced
  `borsalino-tensor-v*` tag. The tensor crate versions independently
  (0.1.0 here); its `borsalino` dep tracks the root at 0.9.

### Fixed — Metal tensor gate remediation (PRs #86–#91, Hantaro)

- The tensor GPU suite on Metal: **59/37 → 97/1** at `d19dca5`
  (the one remaining failure is the recorded `gelu_tanh` residual,
  below). `exp` (1 ulp / 32), `tanh` (2 ulp / 2), `1/sqrt` (1 ulp / 2),
  `softmax` (2 ulp / 64), `layer_norm` (2.52e-7), composed and fused
  attention (~7e-7), and the golden path (5.36e-7) all sit within
  bounds. Fused-vs-composed bit-exactness is **verified, no longer
  vacuous** — the Finding-1 miscompile had zeroed `params` buffers so
  both doors produced all-zero outputs and any bit-comparison passed.
- **Finding 1 (#86)**: the MSL fix-up keeps each storage binding's
  element type (was: every array rewritten to `float*`; `array<u32>`
  params read as float→uint conversions → `0u`). The on-disk MSL cache
  is format-versioned.
- **Finding 2 (#89)**: `arrayLength` of an empty binding is 0 (naga's
  count underflowed to 2^30 on a 0-byte buffer → a ~78s GPU hang and
  `NaN` on sum-of-empty). Every count naga emits is guarded.
- **Finding 3 (#87/#88)**: every Metal library compiles with
  `fastMathEnabled = NO` — the default's `tanh` returned `NaN` at
  x ≥ 44.37 and flushed small inputs to `+0.0`; `gelu_tanh` inherited
  the `NaN` at x ≥ 10.1. Metal results may differ in the last bits
  from earlier releases; transcendentals may be slower.
- **CI (#90)**: the macOS job now gates the tensor GPU suites
  (previously it ran the root package only — the whole tensor Metal
  gap). One named exclusion: the `gelu_tanh` residual.
- **The open `gelu_tanh` seam** (recorded, not fixed, operator's
  decision): 29/515 probe samples on negative x ∈ [-5.145, -3.432]
  exceed the 1e-4 ruler (worst 2.98e-1; nine violators return `-0.0`).
  Metal's precise `tanh` differs from macOS libm by 1–2 spacings near
  saturation; the kernel's `1 + tanh` cancellation amplifies it past
  the bound. The candidate fix for the tensor owners: a per-backend
  ruler for negative inputs with |arg| ≳ 4.1, or the cancellation-free
  `x / (1 + exp(-2·arg))` form. The real Metal crossover table
  (min-of-5, 13 shapes) is recorded in the remediation doc — fused
  wins only at the smallest shapes there, composed from S ≈ 64.


### Added (borsalino-tensor) — T4a: the golden embedding path

- `path::SentenceEncoder` — the composed sentence-embedding path
  (handover §5) over ONE real BERT encoder layer + attention-masked
  mean pooling + L2 normalization: two twins running the SAME op
  sequence (the CPU twin through the `Executable` references — the
  oracle; the GPU twin through the typed door with the fused
  attention and the real `reshape` view transitions).
- The golden fixtures (`tests/fixtures/golden_minilm_path/`): the
  verbatim published MiniLM-L6-H384 layer-0 weights (word table
  pruned to the corpus vocabulary — verbatim rows, 142 of 30522),
  the corpus SHARED with Katakuri's tokenizer golden vectors (26
  singles + 3 padded batch rows — both halves of the
  sentence-embedding story prove against the same corpus), and
  expected outputs from a numpy f32 reference implementing the
  contract semantics (select-MIN masking, q-pre-scale, tanh gelu,
  biased-variance LayerNorm eps 1e-12). The erf-vs-tanh gelu
  deviation vs the published model's exact forward pass is measured
  and recorded (max_abs 7.25e-5) for a future gelu_erf op.
- The head split: `[S, H] -> [heads, S, D]` as `transpose ->
  reshape -> transpose_last2` — a REAL permutation, discovered the
  hard way (a flat `[S, H]` re-viewed as `[1, heads, S, D]`
  scrambles tokens and heads; the bug measured 4.4e-1 before the
  fix and is the golden suite's headline catch).
- Measured (5080/Vulkan, 29 cases): CPU twin vs numpy fixture
  5.3e-7 vector-rel (bound 1e-5); GPU twin vs fixture 5.155e-7
  (bound 1e-5); GPU twin vs CPU twin 3.106e-7 (bound 1e-5); GPU
  determinism bit-identical across repeat runs.
- 5 path mutations killed with observed failures: the split and
  merge permutations dropped (0.696/0.594 — the scrambling
  signature), the FFN residual dropped, gelu replaced by identity,
  and the L2 normalization removed.
- r1 #83 fixes (1 P1, 3 P2): the encoder's public fields are
  validated BEFORE any dimension arithmetic on both doors
  (SentenceEncoder::validate — a zero row count, an empty table, an
  indivisible width, a malformed pair now fail through
  InvalidPathConfig, never a division panic; width/pos_rows are
  crate-private, valid only post-validate; the reviewer's three
  reproducers pinned as malformed-config tests). The golden
  comparison helpers reject corrupt outputs loudly (unequal/empty
  lengths, non-finite components, an all-zero reference — NaN
  metrics previously vanished through f64::max; helper regressions
  pinned for NaN, truncated, and empty). The reshape rule's
  inference now REFUSES with ReshapeOutputIsData instead of
  fabricating a placeholder shape (the generic check had rejected a
  valid [2,3] -> [3,2] via the fabricated inference; check is now
  count-based for the rule, check_inputs is a custom port-forms +
  rank gate, and the refusal + count-check are pinned). The fixture
  inputs are pinned: model revision + SHA-256 digests of both source
  files in the index provenance and the README, with fail-closed
  regeneration (mismatch refuses; --allow-drift for deliberate
  changes that update PINNED in the same commit) and the stack
  identity recorded (numpy 2.5.5 — byte-identical regeneration is
  stack-verified; other BLAS may shift within rounding).
- r2 #83 fixes (1 P1, 1 P2): the reshape rule's count-based check
  now validates ARITY and the dims port's rank BEFORE comparing
  counts (it bypassed `infer` — which refuses for this rule — so it
  also bypassed the arity check: empty inputs panicked at
  `inputs[0]`, and a rank-2 dims port silently passed the count
  comparison; both pinned). max_abs asserts component finiteness
  BEFORE the fold — `f64::max(0.0, NaN) == 0.0`, so a NaN difference
  folded away and the metric returned a passing 0.0 (the r1 fix's
  assert-after-the-fold could never fire; the regression is pinned).
- r2 #83, the INTERMITTENT the repeated suite runs exposed (a real
  kernel fix): the fused attention's pass-3 j=0 peel — `fma(p0, v,
  0.0)` with a LITERAL zero addend — intermittently compiled to a
  bare multiply (observed: per-process-stable, ~30-40% of
  full-suite runs, reproducible only after prior tests; identical
  SPIR-V byte-for-byte across processes — the fold happens in the
  driver's SPIR-V-to-SASS compilation, an illegal rewrite per
  SPIR-V signed-zero semantics whose only visible damage is the
  -0.0 product corner, invisible to positive values). The kernel now
  ZERO-INITIALIZES the row and accumulates from j = 0 through the
  read-modify-write form — the first term's addend is the STORED
  0.0, a runtime load no compiler can fold, matching the composed
  path's `acc = 0.0` bit-for-bit. Verified: 20/20 clean full-suite
  runs post-fix (pre-fix ~35% failing); the pass-3 order-reversal
  and mask-drop mutations still kill; the zero-init drop is an
  observed non-kill on this stack (fresh device pages read as zero —
  the buffer's content is non-contractual; the zero-init is
  correctness by construction, documented in the kernel).
- T4b — the perf gates (always-on, `tests/gpu_perf.rs`) + the
  measured crossover: the fused attention carries a regression gate
  (fused <= composed x 1.5, Duration-integer arithmetic — fused*2
  <= composed*3) pinned in its measured WIN region (small S: the
  composed path's six per-op dispatches, each a submit plus a
  vkQueueWaitIdle queue-drain, are a ~3ms floor; small D: the
  narrow per-row working set), plus >10x absolute clamps at every
  gate shape and a clamps-only case at the large-S shape where
  fused loses BY DESIGN (0.36x measured — the crossover sits near
  S=48-64 at D=64 and past S=128 at D<=16). Bit-exactness asserted
  at every gate shape before any timing. The timing harness warms
  up OUTSIDE the measurement (r1 #84: warm-up samples entering the
  minimum could win it outright); the sweep's 13 shapes run
  printed-not-asserted, visible under --nocapture/--show-output.
  Both gates mutation-verified:
  kernel x16 slowdown trips the ratio gate (observed 5.6x rise);
  a below-measurement clamp trips the clamp assert. The crossover
  doc (docs/perf/2026-12-13-fused-attention-crossover.md) records
  the table, the two floors (six-dispatch overhead vs the D-wide
  per-row working set — an INFERENCE from flat-in-B/H wall-clock
  and D-scaling, not a disassembly verdict), the r2 zero-init
  fix's measured perf-neutrality (A/B), the min-of-N methodology
  note (the T3c-era 2.1x was single-shot inflation of composed),
  the gates' true sensitivity (trips at 3.65-5.40x slowdown; a 3x
  slowdown passes by design), and the two future fixes (dd-tiled
  fused kernel; fence-per-dispatch composed waits).


### Added — the fused 4-D attention kernel (borsalino-tensor T3c)

- `GpuTensor::attention_fused` + the harness `execute_attention`:
  ONE kernel, one invocation per `(b,h,i)` row, serial within the
  row — no `[B,H,S,S]` score or probability intermediate is ever
  materialized (the Quantizon win: a B=1,H=12,S=512 forward's two
  ~12.6 MB intermediates become nothing; the K^T transpose becomes
  swapped indexing). The typed and composed paths share one
  validation prologue (one copy of the contract gate).
- **Bit-exact with the composed path on one door**: the kernel
  replicates the composed arithmetic step-for-step (the
  `1/sqrt(D)` scale rides the params buffer as bits from the same
  host expression; the score chain is the T2c fma-per-term form
  with the per-element pre-scaled `q · scale` as the first fma
  argument; the mask select replaces masked scores with exactly
  `f32::MIN` in-kernel; the softmax keeps the composed max/sum/
  divide order; the output contraction keeps the j-ascending
  fma-per-term form) — pinned bit-for-bit at three shapes
  including the reviewer fixtures, plus determinism.
- Pass 3 accumulates j-outer with read-modify-write on the row's
  private output slice (only that invocation touches it; the j=0
  term peels out as the initialization, written as an explicit
  `fma(p0, v, 0.0)` — the composed first term's exact form — so
  no zero-init pass): one `exp` per `(i,j)`,
  the composed path's own exp count. A first d-outer draft paid
  D× the exps and ran 4× SLOWER than composed; the j-outer form
  measures 2.1x faster at B=2,H=4,S=128,D=64 and 1.1x at
  B=1,H=12,S=512,D=64 (the latter's intermediates are L2-resident
  on this hardware, so the traffic win is modest there — the real
  crossover analysis is T4's).
- Cross-door: the same seam set as composed (the softmax `exp`
  only), 1.28e-6 relative worst measured vs the CPU reference on
  the shared fixture (bound 1e-5). Mutations killed (asserted
  replacements, observed failures): scale drop (via the
  CPU-reference comparison — the bit-exact pin cannot see it,
  since the shared scale mutates BOTH doors identically), mask
  select drop, mask inversion, and a pass-3 accumulation-order
  reversal (the bit-exact pin catches it). One OBSERVED non-kill,
  stated with its evidence and its limits (r1 #82 P2): an
  fma->mul+add mutation on the score chain survives — the
  fixtures are host-verifiably discriminating (a f64 emulation of
  the two chains diverges on 18 terms of the [2,2,5,4] fixture
  and 315 of the [2,3,16,8] one), so equal GPU outputs under the
  mutated source are evidence that this stack's compile chain
  (naga or the NVIDIA driver) re-fuses the trailing multiply-add
  into a single-rounding FMA — the T2a fusion-freedom doctrine
  in reverse. It is an inference from observed equality, not a
  disassembly-verified fact, and it is stack-specific: another
  naga/driver pair may compile the unfused form with separate
  roundings, where the bit-exact pin WOULD kill it.
- r1 #82 P1 fixes: the pass-3 j=0 peel is an explicit
  `fma(p0, v, 0.0)`, not a bare multiply — fma rounds the SUM,
  and opposite-signed zeros sum to +0.0 under round-to-nearest,
  so the reviewer's Q=K=0, V=-0.0 fixture would have produced
  -0.0 where the composed path produces +0.0 (pinned now, with
  the +0.0 bit asserted). The harness entry validates the mask
  through the shared validator BEFORE its empty return (a
  `[1,1,2,0]` shape with mask `[1,0.5]` now rejects; the typed
  prologue and the harness entry share ONE copy of the {0,1}
  check).

### Added — composed scaled dot-product attention (borsalino-tensor T3b)

- `Attention` (L3, composed): Q/K/V `[B,H,S,D]` + the fleet-native
  `[B,S]` 0/1 mask (the tokenizer's form) -> `[B,H,S,D]`. The typed
  door's `GpuTensor::attention` composes the kernels —
  host-computed `1/sqrt(D)` scale applied once to Q as a
  `[1]`-broadcast multiply, `transpose_last2` + `batched_matmul`
  scores, the mask step, `softmax`, and `probs · V`. The CPU
  reference mirrors the composition's arithmetic exactly (the oracle
  for T3c's fused kernel); the only cross-door seam is the softmax
  intrinsics, measuring 7.1e-7 relative worst on the composed chain
  (bound 1e-5). Two `[B,H,S,S]` intermediates live on device — the
  fused T3c kernel removes them.
- `AttentionMask` (L3, exact, broadcast): the mask step —
  `select(f32::MIN, score, mask != 0.0)`. REPLACE, not the
  candle/HF additive `score + (1-m)·MIN`: addition only reaches MIN
  when `|score|` is far below the half-ulp at MIN (~1e31); a
  `1e38` score stays above MIN and a `-1e38` one overflows the sum
  to `-inf` (NaN through softmax). Selection makes the masked value
  exactly MIN for every input. The `{0.0, 1.0}` restriction is
  `Attention`'s contract; the select itself is truthy.
- The mask contract, stated precisely (review r1 sharpened it):
  a fully masked row softmaxes to uniform `1/S` UNCONDITIONALLY
  (every score replaced by MIN — pinned on both doors with
  huge-magnitude K fixtures); a padded key column's weight is
  exactly zero whenever the row's max unmasked score exceeds
  `f32::MIN` (every practical input; `exp` underflow — pinned by
  poison-the-V tests); the one corner no finite floor can close: a
  row whose every unmasked score is itself exactly `f32::MIN`
  softmaxes to uniform (softmax of indistinguishable values; only
  `-inf` is below every finite score, and the shared finiteness
  gate excludes it). Mask values outside `{0.0, 1.0}` reject
  (`InvalidMask`), validated BEFORE the empty short-circuit and
  before any allocation or dispatch.
- Empty contracts: zero `B`/`H`/`S`/`D` all produce the empty
  output, allocated nothing (the reference validates then returns —
  a `[0,1,u32::MAX,0]` shape no longer overflows the S^2 scratch).
  Determinism: every kernel in the composition is fixed-order.
  Equivalence class: Transcendental.

### Fixed — WGSL entry points named `main` failed on Metal

- The Metal compile path looked up the pipeline function by the
  REQUESTED entry-point name, but naga renames entry points that
  collide with MSL reserved words — `main` is forbidden by the Metal
  Shading Language Specification (section 1.4.4), so `fn main`
  (accepted by the Vulkan door, and the most natural WGSL name)
  emitted as `main_` and the lookup failed with a confusing
  "function 'main' not found in compiled library". The compile path
  now resolves the EMITTED name from naga's translation info and
  looks that up (un-renamed names are unaffected: emitted ==
  requested). An entry point whose translation failed surfaces its
  error instead of falling back to the requested name — a module can
  contain entries named `main` AND `main_`, where the rename of
  `main` emits `main_`, and the fallback would look up a kernel
  belonging to the other entry point. The MSL disk-cache header
  carries the emitted name, and legacy headers (pre-entry-field)
  are treated as cache MISSES: the pre-fix compile wrote the cache
  before the failing lookup, so failed `fn main` compiles left
  legacy-header residue whose body holds the renamed kernel —
  loading it with the requested name would keep failing forever.
  Found by the first mac CI run of the view tests below, which use
  a `fn main` kernel.

### Added — Metal view-binding runtime tests (T2d-1's deferred
verification)

- Four device-gated tests in the Metal backend mirroring the Vulkan
  view suite, written now that the self-hosted Apple Silicon runner is
  back: a view at an element offset reads exactly its own bytes
  (offset and length are separate `setBuffer` args — a swap reads from
  the wrong place), `whole_view` dispatch is bit-identical to plain
  `dispatch`, `arrayLength` reports the VIEW's span through the
  `_mslBufferSizes` constant (not the parent allocation), and a
  1-byte-aligned `u8` view offset rejects at dispatch naming Metal's
  4-byte floor. These run on the CI mac job (which sets
  `BORSALINO_REQUIRE_METAL`, so they can never silently skip there);
  span validation stays pinned backend-free in the lib tests, where it
  already covers both backends.

### Added — `GpuBackend::storage_offset_alignment` (additive, T2d-2)

- The backend's storage-buffer offset alignment floor as a trait
  method (default 4 — the conservative documented floor; Vulkan
  overrides with the device's `minStorageBufferOffsetAlignment`).
  Backends enforce it at view dispatch; consumers that pack section
  layouts for zero-copy binding (borsalino-tensor's `WeightStore`)
  read it to pre-check at build.

### Fixed — T2d-1 review round 1

- Metal view dispatch bound the view's byte **length** as the
  `setBuffer` **offset** (r1 P1): `view(4, 8)` encoded a 32-byte offset
  instead of 16. Offset and length are now separate values at the
  binding loop; `bind_buffer_sizes` takes plain byte lengths (its only
  use of the former pairs).
- Metal now rejects view offsets below the 4-byte storage-buffer
  alignment floor before any GPU work (r1 P1): element alignment does
  NOT imply device alignment — a `u8` buffer mints 1-byte-aligned
  offsets. There is no queryable Metal limit, so the gate is the
  conservative documented floor (compile-verified; runtime with
  hardware).
- `GpuBuffer::view(1, usize::MAX)` panicked computing the error
  message — `offset + len` overflowed `usize` inside `format!` (r1
  P1). The span message now prints the values it has without endpoint
  arithmetic; pinned by a backend-free regression.
- Regression: a `u8`-buffer view at a 1-byte offset rejects on the
  Vulkan path too (pinned on the 5080).

### Added — `GpuBufferView`: byte-ranged view bindings (T2d-1, substrate)

- `GpuBuffer::view(offset_elements, len_elements)` and
  `whole_view()` — a borrowed, element-aligned view into an existing
  buffer, span-validated at creation (zero-length and past-the-end
  spans reject before any backend call).
- `GpuBackend::dispatch_v` / `dispatch_v_ex` — dispatch with views
  bound at byte offsets instead of whole buffers. This is the substrate
  primitive for manifest-driven weight binding: one buffer holds a
  whole data section, each manifest entry binds as a view of its span.
  **Required trait methods** — a backend that cannot bind views fails
  at compile time, not silently (the one breaking edge for external
  `GpuBackend` implementors; borsalino versions as 0.9.0 at release).
- Vulkan: view bindings carry `offset(bytes).range(len)` — the exact
  range also fixes the shader-visible runtime-array length to the
  view's element count (`arrayLength` reports the view, not the parent
  allocation). Offsets violating the device's
  `minStorageBufferOffsetAlignment` reject at dispatch with the limit
  named (the 5080 reports 16); the limit is exposed via
  `VulkanBackend::storage_offset_alignment()` so section layouts can
  be packed to bind zero-copy.
- Metal: `setBuffer` at the view offset with naga's `_mslBufferSizes`
  reporting the view's byte length (Metal bindings carry no range, so
  the sizes constant is the only shader-visible length). The
  `bind_buffer_sizes` signature is now plain byte lengths
  (`&[u64]`) — behavior-preserving for whole-buffer callers.
  Compile-verified for `aarch64-apple-darwin`; runtime verification
  waits for Metal hardware.
- Views are **operand** bindings: they borrow the parent (cannot
  outlive it), never allocate, and are never read back directly.
  Outputs stay whole buffers. Existing `dispatch`/`dispatch_ex` are
  untouched.

### Added — borsalino-tensor T1: CPU reference for L0–L2 (2026-10-26)

- `borsalino-tensor::cpu` — the CPU reference implementation of the whole
  T0 inventory (copy, cast, add, mul, broadcast_div, gather; sum,
  masked_mean, rowwise_l2_norm, max; matmul, batched_matmul). First-class,
  not a fallback (handover §4.2): it is Ijima's GPU-less execution path and
  the equivalence oracle T2's kernels are measured against.
- `borsalino-tensor::exec` — the execution surface: `Executable` (one trait,
  every implementation), borrowed `View`s, and the documented gate order
  (contract → spans → output → finiteness → compute).
- `borsalino-tensor::oracle` — the equivalence harness:
  `check_bit_identical` / `check_expected`, bit-pattern comparison with no
  tolerance, generic over the output element type (so a cast kernel's `u16`
  output is covered).
- **Determinism policy**: every reduction sums strictly left-to-right over
  the row-major element order in a single thread; matmul's `k`-chain is
  ascending. No threads, no atomics, no order-dependent fast paths.
- **Accumulation precision**: f32 throughout, including reduction
  intermediates. f64 accumulation was rejected because the oracle must live
  in the arithmetic domain of the kernels it judges (WGSL has no f64), and
  f64 exactness is Amari's layer.
- **Non-finite policy**: NaN/±inf *inputs* are rejected with the new typed
  `TensorError::NonFiniteInput` before any element is read, so a NaN can
  never decide an ordering or poison a reduction. Outputs stay unpoliced:
  cast overflow to infinity and division by zero keep their contracted
  IEEE-754 results.
- New typed errors `IndexOutOfRange` (gather) and `EmptyReduction` (`max`
  over an empty tensor — `sum` and `rowwise_l2_norm` return their
  identities instead).
- f16/bf16 conversions implemented in-crate (round-to-nearest-even, contract
  midpoints, subnormal ramps) — **no new dependency**; every threshold in
  `CastContract` is now an executable test, plus a full 65,536-pattern
  roundtrip per narrow dtype.
- Adversarial property tests: boundary buffer offsets, non-power-of-2 dims,
  zero-sized and single-element tensors, empty batch/head dims, subnormal
  magnitude spreads, huge-but-valid declared shapes, and order-sensitive
  fixtures that fail under any other summation order.

### Fixed (borsalino) — Metal: storage bindings keep their element types

- The MSL fix-up rewrote every runtime-sized storage array to `float*`,
  dropping the element type naga emits in `typedef <T> type_N[1];`. An
  `array<u32>` binding (`params`, gather `indices`) was therefore read
  through a float→uint conversion and written back through uint→float:
  small integers (denormal `f32` bit patterns) came back as `0u`. The
  fix-up now carries naga's element-type name and leaves an alias with
  no recorded typedef untouched. Found by the `borsalino-tensor` Metal
  gate (Finding 1, PR #85).
- The on-disk MSL cache key now includes a format version
  (`MSL_CACHE_FORMAT_VERSION`), so MSL cached before this fix is a miss
  instead of being served to `compile_cached`.

### Changed (borsalino) — Metal: pipelines compile with fast math disabled

- Every Metal library is now compiled with `MTLCompileOptions`
  `fastMathEnabled = NO` — on both the WGSL path and the cached-MSL
  path, through one shared helper. With Metal's default (fast math on),
  `tanh(x)` returned `NaN` for every tested `x ≥ 44.37` and `+0.0` (sign
  lost) for `|x| ≤ 2^-25`, `gelu_tanh(x)` returned `NaN` for `x ≥ 10.1`,
  and a `12.0 / 6.0` mean left a residue after subtraction. Results on
  Metal may differ in the last bits from earlier releases, and
  transcendentals may be slower. Found by the `borsalino-tensor` Metal
  gate (Finding 3, PR #85).

### Fixed (borsalino) — Metal: `arrayLength` of an empty binding is 0

- naga writes `arrayLength` as `1 + (_buffer_sizes.sizeN - O - S) / T`,
  which wraps for a 0-byte binding: the count came back huge — `2^30`
  elements for a bare `f32` array (`2^28` for `vec3<f32>`/`vec4<f32>`,
  16-byte stride; `2^29` for their `f16` counterparts) — so reductions over empty inputs hung and the
  kernels' `i >= arrayLength(&output)` guards never returned. Every count naga
  emits is now guarded — `((_buffer_sizes.sizeN < (O + S)) ? 0u : …)` —
  and is identical to naga's value whenever an element fits.
  `borsalino-tensor` on Metal: `gpu_sum_of_empty_input_is_zero` and
  `typed_empty_contracts_match_harness_dispatched_results` pass (Finding
  2, PR #85). The MSL cache format version is bumped again (2 → 3), so
  MSL cached before this fix is a miss.

## [0.8.0] — 2026-10-23

### Changed — Zunesha 0.2.0 (published)

- Flip the temporary Phase-3 git dep to `zunesha = { version = "0.2" }` —
  the published crate carries the Metal backend + ADR-0005 dispatch-scope
  guard; resolves identically to the git dep the phases were built on.

### Changed — Phase 3: Metal delegation to the Zunesha substrate (2026-10-18)

- `MetalBackend` now builds on `zunesha::metal::MetalDevice` (git dep on
  `develop` until Zunesha 0.2.0 publishes): the substrate owns the
  MTLDevice, MTLCommandQueue, and every MTLBuffer — Borsalino's
  device/queue ownership structs and buffer-allocation paths are deleted.
- All buffer constructors delegate; `read_buffer` delegates to the
  substrate (Private storage needs the staging-blit read — a raw
  `contents()` read would return stale staging bytes).
- `MemoryStrategy::DeviceLocal` is no longer silently ignored on Metal:
  it maps to Private storage + staging (Zunesha R1), pinned by
  `device_local_strategy_buffers_roundtrip`.
- Delegation anchors: `create_device_buffer(_uninit)_delegates_to_substrate`,
  `device_buffer_roundtrips_under_forced_unified` (mirror the Phase-2
  Vulkan anchors; macOS CI).
- Review r1 coverage: Private buffers pin the FRESH device→staging blit
  (kernel-write/readback, double-dispatch against cached-blit staleness),
  the DeviceLocal strategy path round-trips kernel outputs with a
  substrate-level placement assertion, and unified strategy asserts
  HostVisible placement.
- Metal-path lints now held to the standard gates
  (`unsafe_op_in_unsafe_fn` in `nsstring_read`, an unnecessary nested
  `unsafe`, an MSL-options initializer, a redundant cast).

### Changed — Phase 2: buffer delegation to the substrate (2026-10-10)

- Bump `zunesha` to `0.1.2` — picks up the substrate's seven-round
  submission-protocol soundness pass (allocation-failure cleanup,
  quiesce-or-leak teardown, per-protocol reentrancy incl. the fix for
  the pre-existing nested-entry deadlock), which Phase 2's delegated
  paths now exercise directly.

- `create_device_buffer(_uninit)` now delegates to Zunesha's documented
  contract: **forced device-local + persistent staging**, including under
  forced `Unified` on discrete hardware (Borsalino's previous
  host-visible divergence and temp-staging profile are gone). Every
  device-local buffer holds a persistent host-visible staging twin;
  readback runs through the substrate's locked transfer path.
- `read_buffer` is a pure delegation; Borsalino's own Vulkan allocation
  code is deleted (`find_memory_type_index`, `align_up`, both allocate
  paths, `one_shot_transfer`, the transfer command pool).
- `contents()` on `create_device_buffer` buffers now returns the
  substrate sentinel tag instead of null — reads go through `read_buffer`
  either way (unchanged since Phase 1 for `create_buffer` buffers).
- **Mixed-size reads are byte-based** (review r1): `read_buffer::<u8>` on a
  buffer created from two `u32`s returns 8 elements (was 2 — the old path
  returned the creation-time element count). `GpuBuffer.len` remains the
  creation-time element count; the read length derives from the substrate's
  byte length.
- Error surface reclassified (review r1): buffer-creation failures surface
  as `BufferCreationFailed` wrapping the substrate's message
  (`zunesha create_device_buffer: …`), and device-buffer read failures as
  `BufferReadFailed` from the substrate's locked read path — the
  Borsalino-specific staging error messages are gone with the staging code.

### Changed — dependency flip (2026-10-10)

- `zunesha` dependency flipped from the temporary git dep on the
  `feat/device-buffer-override` branch to `version = "0.1.1"` from
  crates.io (published today). The staged git-dep exception is closed.

### Fixed — review round 2 (2026-10-10)

- Allocation-failure leaks on every error path: `create_device_buffer`
  frees the device allocation when the staging allocation itself fails;
  `allocate_buffer`/`allocate_device_local_buffer` destroy partial
  state (buffer, then memory) when memory-type lookup, `vkAllocateMemory`,
  `vkBindBufferMemory`, or `vkMapMemory` fails; `build` releases all
  dispatch resources (layouts, pools, timestamp pool) via an armed RAII
  guard when any construction step fails.

### Fixed — review round 1 (2026-10-09)

- **P1 (soundness):** every queue submission now joins the substrate's
  protocol — `zunesha::vulkan::VulkanDevice::with_compute_queue` — because
  the compute queue is an externally synchronized Vulkan object shared
  with the substrate's staging transfers (two `from_zunesha` backends, or
  a backend plus a substrate buffer creation, could previously race
  `vkQueueSubmit` from safe code). Applies to dispatch, dispatch_many,
  dispatch_async (submit only — fence waits need no lock), timestamps,
  and both one-shot transfer paths. The `queue` field is gone; the
  handle lives in the substrate.
- Readback/upload staging allocations are freed before propagating
  transfer errors (`create_device_buffer` upload frees staging AND the
  device allocation; `read_buffer` frees its temp staging) — previously
  inherited-from-develop leaks on the error paths.

### Changed — Zunesha device substrate, Vulkan backend (Phase 1 of the
### staged migration)

- The Vulkan backend now owns its device through
  `Arc<zunesha::vulkan::VulkanDevice>` instead of building its own
  instance/physical/logical device: instance creation, physical-device
  selection and scoring, queue-family selection, API-version negotiation,
  memory-strategy detection, and strategy-respecting buffer
  allocation/readback all delegate to the substrate (ADR 0001/0003).
  The former `SharedDevice`/`SharedInstance` wrappers collapse onto the
  `Arc` — buffers, pipelines, and pulses still outlive the backend (P1
  review contract preserved; the device dies with the last holder).
- New: `VulkanBackend::from_zunesha(Arc<VulkanDevice>)` and
  `VulkanBackend::into_zunesha()` — share one substrate device between
  Borsalino compute and e.g. Goldenweek rendering (ADR 0001 interop).
- `create_buffer`/`create_buffer_uninit`/`read_buffer` delegate to the
  substrate (`zunesha::Device`); the returned `GpuBuffer` wraps a
  `zunesha::Buffer`.
- `create_device_buffer(_uninit)` keeps Borsalino's own temp-staging
  allocation profile (migration plan §5.1 — delegation is an explicit
  Phase-2 decision, not a silent swap).
- Epoch tracking stays on Borsalino's side until Zunesha wires consumer
  dispatch accounting (ADR 0003 end state; honest intermediate).
- Net −214 lines; WGSL→SPIR-V compilation, dispatch, dispatch_many,
  dispatch_async, timestamps, and the verification layer are unchanged.

### Dependencies

- `zunesha` (Vulkan substrate; requires ≥0.1.1 for `VulkanDevice:
  Send + Sync` — temporarily a git dep on the Zunesha PR branch until
  0.1.1 publishes). `borsalino/vulkan` now forwards to `zunesha/vulkan`.

## [0.7.0] — 2026-10-03

### Fixed — review findings (2026-10-01)

- Quick-start kernel (book, README, and `examples/hello_compute.rs`)
  now guards `if (i >= 4u) { return; }` — 256-thread group over
  4-element buffers with Unchecked bounds policies needs the guard in
  the copied code, not just a warning below it.
- `docs/critique.md` (repo source and book copy) corrected to release
  reality: the stale AGPL-obligation sentence removed (Apache-2.0
  since v0.4.0), bounds-checking claim inverted (Unchecked — the
  kernel's job), async-dispatch statements updated
  (`dispatch_async`/`Pulse` exist), maturity/testing/benchmark rows
  refreshed, resolved recommendations struck through.
- Book introduction and architecture pages state the Zunesha migration
  as planned upcoming work, not shipped in v0.7.

### Added
- mdBook documentation (IA Navy theme) — `book/` with Introduction,
  Getting Started, Concepts (trait/handles/epoch/memory), Guide
  (installation, WGSL authoring incl. index-bounding, batched/async
  dispatch, verification incl. the five-silences lesson), API overview,
  Design pages, and example walkthroughs. Netlify deploy config and a
  `v*`-tag docs workflow; README badge.


### Fixed — the numerical verification driver could not verify (2026-09-29 research dive)

The v0.6.0 "Comprehensive GPU Verification" release shipped a
`verify_numerical` that was structurally unable to verify anything:

- **No output buffer was ever allocated.** The driver uploaded one buffer
  per input, dispatched, then read back `gpu_buffers.last()` — the last
  *input*. Kernels writing output to a later binding (all of them —
  `add_one` writes binding 1, the geometric product writes binding 3)
  wrote into stale/null descriptors under the Vulkan backend's universal
  layout.
- **Binary inputs were uploaded as raw u8 bytes** while kernels read
  `array<f32>` — a `0x01` byte is a denormal, not `1.0`.
- **The geometric product's sign table was never supplied** — the kernel's
  binding 0 got an operand multivector instead.
- **Three stacked silence mechanisms** meant none of this could fail CI:
  `|| true` on the verification steps, no `exit(1)` on FAIL in the
  examples, and exit-0 early-returns when no GPU was present.

Fixes:

- **`NumericalReference` redesign (breaking)** — the reference is now the
  kernel's metadata: `generate_inputs` returns every input binding in
  order (sign table included) as `Vec<f32>` storage, `output_len` gives
  the f32 element count, `workgroups` sizes the dispatch. The redundant
  `input_sizes` half-tuple is gone.
- **Driver wiring** — allocates the output via `create_buffer_uninit`,
  chains inputs + output, dispatches with the reference's workgroups,
  reads back the **output** buffer.
- **Recording-fake backend** (`#[cfg(test)]`) — the driver's wiring is now
  testable without hardware: dispatch bindings, workgroups, and the
  read-back identity are all asserted. Pattern borrowed from Baedeker's
  `baedeker_core::runtime::verify`.
- **First `#[ignore]`d GPU tests in the repo** — the CI GPU job's
  `-- --ignored` step previously selected nothing. Now:
  `gp_kernel_verifies_on_hardware` (verified end-to-end on an RTX 5080 —
  the first recorded PASS of this protocol anywhere) and
  `gp_mutation_fails_on_hardware` (a sign-flipped kernel must FAIL).
- **Examples gate on exit codes** — 0 = verified, 1 = FAILED or could not
  run. A verification tool that cannot fail is not a verification tool.
- **CI gates for real** — both `|| true`s deleted from the self-hosted GPU
  job.

### Changed
- `serial_test` added as a dev-dependency (GPU tests must not race the
  Vulkan loader, matching Zunesha's discipline).

### Fixed — review findings (2026-09-30 code review, round 2)

- **Shader bounds in tests (P1)**: compute tests dispatched 256-thread
  groups against 4-element buffers with no shader-side guard, while
  pipelines compile with `Unchecked` bounds policies — invocations
  4–255 read/wrote outside the buffers. All undersized dispatches
  (Metal and Vulkan tests alike) now guard `if (i >= N) { return; }`.
- **Compilation paths pooled (P2)**: `compile()` and `compile_msl()`
  now run inside scoped autorelease pools (autoreleased source strings
  and NSError out-params no longer depend on the caller's pool), and
  the pipeline-creation failure path releases the retained
  `MTLComputePipelineDescriptor` it used to leak.
- **Vulkan pulse device lifetime (P1)**: sharing the epoch tracker did
  not make backend-before-pulse drop safe — the pulse held a cloned
  `ash::Device` handle while the backend's drop destroyed the device.
  The device and instance are now behind shared ownership
  (`SharedDevice`/`SharedInstance`), destroyed only when the last
  holder drops; the chain also keeps the loader (`Entry`) alive past
  destruction. New regression: `pulse_outlives_backend`. The backend's
  drop defensively idles the device when dispatches are in flight
  (destroying pools a pending submission references is UB).
- **GPU tests serialized**: `serial_test` was a declared dev-dependency
  but no test carried `#[serial]` — parallel GPU tests on real hardware
  deadlocked the driver's internal locks (reproduced 3-in-5 on the RTX
  5080). All GPU-touching tests in both backends now run serialized.

### Fixed — review findings (2026-09-30 code review)

- **Scoped autorelease pools** (Metal): `dispatch_ex`, `dispatch_many`,
  and `dispatch_async` now run inside `objc::rc::autoreleasepool(...)`,
  so autoreleased command buffers/encoders are reclaimed per dispatch
  even on plain Rust worker threads with no Cocoa pool of their own.
  The async `Pulse`'s command buffer deliberately escapes its pool via
  the explicit retain.
- **`Pulse` could outlive its epoch tracker (P1, both backends)**: the
  pulse inner structs stored `*const GpuEpochTracker` with no lifetime
  tie — dropping the backend before waiting on a pulse was a dangling
  dereference. Both `MetalBackend` and `VulkanBackend` now hold
  `Arc<GpuEpochTracker>` and share it with their pulses.
- **Metal tests hardened**: the `mem::forget` teardown workaround is
  gone (normal destruction is now part of what the tests verify); the
  dedicated Apple Silicon CI job sets `BORSALINO_REQUIRE_METAL=1` so
  device-init failures fail the job instead of silently skipping; new
  regressions: `async_pulse_survives_pool_drain` and
  `dispatch_many_executes_batch`.

## [0.6.0] — 2026-08-04

### Added — GC Safety (Pin-and-Track)
- **`GpuEpochTracker`** — `AtomicU64` counter tracking in-flight GPU dispatches. Incremented on dispatch, decremented on completion. The WASM runtime (Baedeker) checks `is_quiescent()` before GC compaction — if false, compaction is deferred until the GPU quiesces.
  - Wired into both Vulkan and Metal backends (all dispatch paths including async)
  - `AtomicBool` guard prevents double-decrement when `wait()` + `drop()` both fire
  - Fixed pre-existing bug: `drop_vulkan_pulse` now waits for fence before destroying (Vulkan spec requires signaled fence)
- **`BufferPinHandle<'a>`** — RAII guard with `PhantomData` lifetime binding. The borrow checker prevents host memory reallocation while a zero-copy buffer is alive.
- **`create_buffer_pinned()`** — zero-copy buffer creation API (defaults to copy on discrete GPUs)
- **`QuiescenceProof`** — phantom type certifying the GPU was idle at proof construction time
- **`prove_quiescent()` → `Option<QuiescenceProof>`** — constructs proof when `is_quiescent()` is true
- **`dispatch_verified_gc()`** — strongest dispatch guarantee, requiring both `WorkgroupProof` and `QuiescenceProof`

### Added — Structural Verification
- **`DispatchConfig::verify_with_limits(max_workgroups)`** — checks workgroup divisibility AND device dispatch limits

### Added — Determinism Verification
- **`determinism` module** — empirical determinism check: dispatches the same inputs N times, compares outputs bit-for-bit
  - `DeterminismResult` with `is_deterministic()` and `disagreement_fraction`
  - `compare_determinism()` — pure comparison logic (testable without GPU)
  - `verify_deterministic()` — GPU-dependent dispatch driver

### Added — Numerical Verification
- **`GeometricProductReference`** — independent CPU reference for the IA geometric product kernel (5D GA). Sign table computed from the algebraic structure of Cl(n,0), catching sign-table bugs in the WGSL kernel.
  - `blade_product_output(i, j) = i XOR j` (symmetric difference of basis vectors)
  - `blade_product_sign(i, j) = (-1)^swaps`

### Added — Kani Harnesses
- **`epoch_balanced_never_negative`** — proves `AtomicU64` counter cannot underflow
- **`epoch_interleaved_tracks_correctly`** — proves interleaved begin/end sequences track correctly
- Wired the previously-dead `kani_harnesses` module (was missing `mod` declaration)

### Added — GPU CI
- Numerical verification and determinism check wired into `run-gpu`-gated CI jobs

## [0.5.1] — 2026-07-20

### Fixed
- **Vulkan init SIGSEGV under Mesa ICD setups (#34)** — `init()` no longer hard-codes `API_VERSION_1_3` in `VkApplicationInfo`. It now queries `vkEnumerateInstanceVersion` first and requests only the available version, capped at 1.3. This avoids a driver crash in Mesa lavapipe (and multi-ICD headless VMs) where requesting an unsupported API version triggers a SIGSEGV inside the ICD instead of returning `VK_ERROR_INCOMPATIBLE_DRIVER`.

  Workaround for broken ICDs in headless VMs: set `VK_ICD_FILENAMES` to filter to a known-good ICD (e.g. `lvp_icd.json` for lavapipe software rendering).

### Added
- `negotiate_api_version()` helper (5 TDD tests) — pure function for version negotiation logic, testable without GPU hardware.

## [0.5.0] — 2026-06-29

### Added
- **Numerical correctness verification** — `numerical_check` module implementing the DeepReinforce exact-match protocol for linear GPU kernels. Binary `{0,1}` inputs guarantee floating-point associativity holds exactly in the FP16 integer range `[0, 2048]`. Runtime comparison against FP32 CPU reference with bit-exact equality.
  - `ExactMatchConfig` — configurable threshold (default 2048), trials (default 16), zero-bias probability (default 0.7)
  - `NumericalReference` trait — implement per kernel for CPU reference computation
  - `AddOneReference`, `ScaleReference`, `SaxpyReference`, `MatmulReference` — built-in reference implementations
  - `verify_numerical()` — runs the full protocol against a GPU kernel
  - `compare_outputs()` — pure comparison logic with threshold gating (testable without GPU)
  - Behind the `verify` feature gate
- **`IsNumericallyCorrect` property** in obligation bundles (re-exported from karpal-verify 0.6.0)

### Changed
- **karpal-verify dependency** bumped 0.5 → 0.6 (adds `IsNumericallyCorrect` property, `with_numerical_correctness()` builder)
- **`verify.rs` docs** — now distinguishes structural safety (compile-time) from numerical correctness (runtime) in a two-tier table
- **Obligation bundles** — `add_one`, `scale`, `saxpy` bundles now include `.with_numerical_correctness()`

### Reference
- [DeepReinforce — Towards a Reliable Kernel Correctness Check](https://deep-reinforce.com/correctness_check.html)

## [0.2.0] — 2026-06-11

### Added
- **Async dispatch** — `dispatch_async()` returns `Pulse` handle for non-blocking GPU execution. VkFence (Vulkan), MTLCommandBuffer (Metal). Implicit join on drop.
- **Persistent buffers** — `create_device_buffer()` / `create_device_buffer_uninit()` for GPU-resident data. VRAM on discrete GPUs, zero-copy on unified memory.
- **GPU timestamps** — `gpu.timestamp()` for profiling. Vulkan: vkCmdWriteTimestamp query pool. Metal: CPU epoch fallback.
- **2D/3D tiled dispatch** — matmul example with WGSL shared memory and workgroup barriers. RTX 5080: 1,120 GFLOPS; GB10: 1,097 GFLOPS.
- **Benchmark matrix** — SAXPY, batched SAXPY, tiled matmul, timestamp resolution across M3 Pro, GB10, RTX 5080, AMD iGPU.
- **ROADMAP.md** — current and future development plans.

### Changed
- **CI** — clippy enforces `--all-features -- -D warnings` (zero warnings required).
- **README** — badges (crates.io, docs.rs, CI, license), async dispatch section, profiling section.
- **BENCHMARKS.md** — updated with v0.2.0 numbers including tiled matmul.

### Removed
- HANDOFF.md and docs/metal-debug-handoff.md (internal agent scaffolding).

## [0.4.0] — 2026-06-29

### Changed
- **Relicensed from AGPL-3.0 to Apache-2.0** — removes network-use clause
  adoption barrier. All source headers, Cargo.toml, README, and CI updated.
- LICENSE-COMMERCIAL deleted (Apache-2.0 permits commercial use directly).
- Added CONTRIBUTING.md with CLA reference.

### Migration
Published versions 0.1.0–0.3.0 remain AGPL-3.0 on crates.io (immutable).
Version 0.4.0+ carries Apache-2.0.

## [0.3.0] — 2026-06-12

### Added
- **Shader caching** — `compile_cached()` skips naga translation on repeat calls. SPIR-V/MSL cached to `~/.cache/borsalino/`.
- **IA kernel benchmark** — geometric product of 32-blade multivectors (5D GA). Batched 4096× dispatch: 23× speedup over CPU.
- **`dispatch_verified()`** — `DispatchConfig` + `WorkgroupProof` safety gate for workgroup divisibility.
- **Miri + Kani verification** — buffer lifecycle safety under Miri; alignment, divisibility, and overflow proofs under Kani. CI label-gated.

### Changed
- ROADMAP.md: v0.3.0 items marked complete, future items reorganised.
- README: shader caching, verified dispatch, Miri/Kani sections added.

## [0.2.1] — 2026-06-11

### Removed
- `candle_tropical_mask` example (pending pre-print publication).

## [0.1.0] — 2026-06-03

### Added
- **Vulkan backend** — full `GpuBackend` trait implementation via `ash` raw FFI. WGSL→SPIR-V translation via `naga`, synchronous dispatch, pre-allocated descriptor sets and command pool. Tested on AMD Radeon, NVIDIA RTX 5080, and NVIDIA GB10.
- **WGSL shader language** — kernels authored in WGSL with `@group(0) @binding(N)` buffer declarations. Naga translates to MSL (Metal) and SPIR-V (Vulkan).
- **Device-local memory strategy** — automatic detection of discrete vs. unified memory GPUs. VRAM allocation with staging transfers for discrete GPUs (RTX 5080: 15× throughput improvement). Explicit `MemoryStrategy` enum for power users.
- **Batched dispatch (`dispatch_many`)** — multi-kernel command buffers amortise alloc/submit/wait overhead. RTX 5080: per-dispatch latency drops from 37 µs to 0.5 µs (75×). Peak throughput: 577 GFLOPS SAXPY on RTX 5080, 408 GFLOPS on GB10.
- **`verify` feature** — karpal-verify 0.5.0 GPU obligation bundles for `add_one`, `scale`, and `saxpy` kernels. Export to SMT-LIB2, Lean 4, and Kani backends.
- **Benchmarks** — cross-platform GPU benchmark example (`examples/bench.rs`) measuring pipeline compilation, dispatch latency, throughput scaling, batched SAXPY, and buffer I/O. Tested on AMD integrated, NVIDIA RTX 5080, NVIDIA GB10, and Apple M3 Pro.
- **Dispatch profiler** — per-component cost profiling example (`examples/dispatch_profile.rs`) isolating command buffer alloc, bind, dispatch, and sync costs.
- **Examples** — `hello_compute` (simplest add_one kernel), `saxpy` (fused multiply-add on 1024 elements).
- **Dual licensing** — AGPL-3.0 + commercial license (Schubert model).
- **CI workflow** — GitHub Actions: format check, clippy, multi-feature test matrix, documentation build, and crates.io publish on tag.

### Changed
- **Shader language: MSL → WGSL** — `GpuBackend::compile()` now accepts WGSL source instead of MSL. Metal backend translates WGSL→MSL via naga; Vulkan backend translates WGSL→SPIR-V via naga.
- **FFI: raw objc_msgSend → objc crate** — Metal backend now uses the `objc` 0.2 crate for correct ARM64 calling convention on Apple Silicon.
- **Dispatch: fence → queue_wait_idle** — Vulkan dispatch now uses `queue_wait_idle()` instead of per-dispatch fence creation, reducing syscall overhead.
- **Buffer memory: added HOST_CACHED** — Vulkan buffers prefer cached host-visible memory when available, reducing PCIe round-trip latency on discrete GPUs.

### Fixed
- **Metal backend on Apple Silicon M3** — seven root causes resolved: Rust 2024 edition compliance, framework linking, naga MSL resource binding, sizes buffer for runtime arrays, objc ARM64 ABI, MTLComputePipelineDescriptor for pipeline creation, and test-thread cleanup.
- **Naga MSL compatibility** — added `naga_msl_fixup()` post-processor for Metal 3 compatibility on M3.
- **Dependency resolution** — removed path dependencies; all deps resolve from crates.io.

### Dependencies
- Added: `ash` 0.38 (Vulkan FFI), `naga` 27 (shader translation), `objc` 0.2 (macOS), `karpal-verify` 0.5 (optional)
- Removed: `vulkano`, `vulkano-shaders`
