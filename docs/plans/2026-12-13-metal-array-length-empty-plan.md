# PR C — Finding 2: `arrayLength` of an empty binding (implementation plan)

Program: `docs/plans/2026-12-13-metal-tensor-remediation-design.md` §6.
Branch: `fix/metal-array-length-empty`. Stacked locally on PR #88's
branch (which carries PR #87 onto `develop`) because both touch
`src/metal.rs`; it is moved onto `develop` before its PR is opened.

## 1. Root cause, verified against naga 27.0.3

`naga::back::msl::writer` emits the length of a runtime-sized array as
two pieces. The helper `put_dynamic_array_max_index`
(`src/back/msl/writer.rs:1485`) writes the **max index** (count minus
one):

```metal
(_buffer_sizes.sizeN - O - S) / T
```

- `N` is the module-global index (`ArraySizeMember`, `size` prefix);
- `O` is the byte offset of the array inside its binding (0 for a bare
  `array<T>` binding; the trailing member's offset for a struct);
- `S` is the element type's byte size, `T` the array stride.

Its own comment (`writer.rs:1521-1531`) says the form "will fail if there
are zero elements in the array, but the WebGPU `validating shader
binding` rules … prevent that". Borsalino performs no WebGPU binding
validation.

Three call sites use the helper:

| Site | Line | Emits | Reachable here? |
|---|---|---|---|
| `Expression::ArrayLength` | 2776 | `(1 + MAXIDX)` (`1 + MAXIDX` when `is_scoped`) | yes |
| pre-access bounds comparison | 3016 | `1 + MAXIDX` | inert (`Unchecked` index policy) |
| `Restrict` clamp | 3172 | bare `MAXIDX` | never (`Unchecked`) |

A real cached kernel (`add_6de99c90b58bdc59.msl`):
`if (i >= (1 + (_buffer_sizes.size2 - 0 - 4) / 4)) {`.

`_buffer_sizes.sizeN` is `uint`; the literals are `int` and are promoted,
so the arithmetic is unsigned. For a binding of `B` bytes the count is
right whenever at least one element fits (`B ≥ O + S`). For an **empty**
binding Borsalino binds `sizeN = 0` (every dispatch path fills the sizes
buffer from the bound buffers' byte lengths — `dispatch_ex` and
`dispatch_v_ex` both call `bind_buffer_sizes`), so `0 - O - S` wraps and
the count comes back huge — `2^30` for a bare `f32` array, `2^28` for `vec3<f32>`/`vec4<f32>` (16-byte stride), `2^29` for their `f16` counterparts. The tensor kernels then loop over them
(`SUM`: `for (var i = 0u; i < arrayLength(&input); …)`), which is the
~78 s hang in `gpu_sum_of_empty_input_is_zero` and
`typed_empty_contracts_match_harness_dispatched_results`.

## 2. Change

A pure text pass, `guard_empty_runtime_arrays`, applied inside
[`naga_msl_fixup`] so that fresh translation and the cache both carry it:

- every occurrence of `1 + ` immediately followed by a well-formed
  `(_buffer_sizes.sizeN - O - S) / T` becomes

  ```metal
  ((_buffer_sizes.sizeN < (O + S)) ? 0u : 1 + (_buffer_sizes.sizeN - O - S) / T)
  ```

  — for `n ≥ 1` elements this is exactly naga's value; below `O + S`
  bytes no element fits and it yields `0`. The comparison happens
  before any subtraction, so nothing wraps.
- a bare `MAXIDX` (no `1 + ` prefix) is left exactly as emitted: it is
  not a count.
- a `1 + (` whose remainder does not parse as the helper's output is
  left as emitted — the pass never guesses. The golden test below is
  what fails loudly if a naga upgrade changes the emission.

`MSL_CACHE_FORMAT_VERSION` goes `2 → 3`: the cache stores post-fixup MSL,
so cached, unguarded MSL must be invalidated.

**Not chosen.** Rejecting zero-length bindings at dispatch would make the
tensor layer's empty-input contracts fail on Metal only. Passing lengths
as kernel parameters is a rewrite of every kernel. An upstream change is
out of scope.

## 3. Tests (each watched red before the fix)

1. `translation_guards_runtime_array_lengths` — pure, real naga. WGSL
   with `arrayLength` on a bare `array<f32>` and on a struct's trailing
   `array<vec4<f32>>`. Asserts the guarded form with the right `N`, `O`,
   `S`, `T` is present for both, and that **no** `1 + (_buffer_sizes.`
   occurs outside a `? 0u : ` branch.
2. `array_length_of_empty_binding_is_zero` — GPU, root Metal suite. The
   kernel writes only the length (it never indexes the empty binding, so
   the red run fails fast instead of hanging): a zero-length `f32` buffer
   expects `0`; five elements expect `5`.
3. `version_2_cache_key_is_a_miss` — GPU. A file staged at the
   version-2 key with a body that cannot compile must be a miss.
4. With the fix: unit tests of the pass on synthetic text — naga's
   parenthesised and `is_scoped` shapes, a bare `MAXIDX` left alone, a
   malformed remainder left alone.

## 4. Verification

Root Metal suite (`BORSALINO_REQUIRE_METAL=1 cargo test --features
metal`), CPU door (`cargo test -p borsalino-tensor`), then the tensor
GPU suites one process at a time on Hantaro:
`gpu_l0`…`gpu_l3`, `gpu_typed`, `gpu_golden`. Expected after the fix:
`gpu_l1` and `gpu_typed` green; the only remaining Metal failure is the
recorded `gelu_tanh` residual (`gpu_l3`, PR #87).

## 5. Correction to the design record

Design §6 proposed "a zero-length *view* case" for `dispatch_v_ex`. A
zero-length view is rejected by the substrate by design
(`GpuBuffer::view`, `src/lib.rs`: "a storage binding must cover at least
one element"), so no such case exists; the empty-input path is a
zero-length whole buffer, and `dispatch_ex` and `dispatch_v_ex` share
`bind_buffer_sizes`. The GPU regression binds a zero-length whole buffer.

[`naga_msl_fixup`]: ../../src/metal.rs

## 6. Outcome (2026-12-14, fix at `cc70f67`)

- **Red, for the predicted reasons:** GPU `left: [1073741824]`,
  `right: [0]`; the golden test found the bare-array length unguarded;
  the version-2 cache entry was served.
- **Green:** root Metal suite 54 → 59 (five new tests). Tensor GPU
  matrix on Metal 93/3 → **95/1**: `gpu_l0` 11/0, `gpu_l1` 18/0,
  `gpu_l2` 12/0, `gpu_l3` 12/1, `gpu_typed` 39/0, `gpu_golden` 3/0.
- Each suite now finishes in 1–6 s; the two Finding 2 tests used to
  hang ~78 s each.
- The one remaining failure is the recorded `gelu_tanh` residual
  (`gpu_l3`), unchanged by this PR.
- Correction while implementing: naga's helper is named
  `put_dynamic_array_max_index` (not `write_runtime_size`), and a bare
  max index is emitted only under the `Restrict` policy.

## 7. Carried remediation from PR #88's fresh review round (2026-12-16)

PR #88's fresh loop (round 1, `gpt-6.3-astra` / `medium` — the model
override could not raise the stale agent file's pinned level; the file
has since been re-synced to `high`) reported NOT CONVERGED with two
findings the earlier `gpt-6.1-sol` / `medium` round had missed. #88 was
already merged, so both land here, on this PR, which touches the same
file:

- **P2 — a cache hit was not observable.** `compile_cached` silently
  falls back to a fresh WGSL compile when the header is missing, the
  emitted entry is absent, or the body is empty, so
  `cached_msl_keeps_the_same_compile_options` passed even when round 1
  never called `compile_msl`. Reproduced by the reviewer (valid header:
  `fresh / hit / assertions passed`; header omitted: `fresh / fresh /
  assertions passed`) and replayed byte-identically in triage.
  Remediated by `cached_msl_hit_serves_the_cached_text`: a valid cache
  entry seeded with DIFFERENT semantics (`+100.0` vs the WGSL's `+2.0`)
  must be served; a silent fallback fails by construction. Mutation
  evidence: with the cached branch forced off, the old test still
  passes and the new one fails.
- **P3 — `8.8e2` for `8.8e1`** in the precise-math plan's expected
  red-test diagnostic (`2026-12-13-metal-precise-math-plan.md:100`).
  Reproduced: the format string prints `tanh(8.8e1) = NaN: not finite`.
  Corrected.
- Branch history: after #88 merged, this branch was rebased onto
  `develop` @ `075bbaf`; the pre-rebase fix commit `cc70f67` is
  `f1e7972` after the rebase, with identical tree content.

## 8. Review round 1 triage (`0d27b05`, reviewer `gpt-6.3-astra` / `high`)

Six P2s and one P3, all verified; fixes on this branch:

| Finding | Disposition |
|---|---|
| Empty case passed if the dispatch/write was skipped | Sentinel `u32::MAX` output; mutant `skip-on-empty` now fails with `left: [4294967295]` |
| 256 threads wrote the same output word | Both dispatches use `dispatch_ex(..., (1,1,1), (1,1,1))` |
| Hand-seeded hit masked the real miss → hit path | The production writer's parsed header and NON-EMPTY body are asserted, and `cached_msl_round_trip_serves_the_written_body` edits the written body to the identity so round 1 must return the inputs; the header-only writer mutant fails both cache tests |
| No multi-digit global / expression-operand fixture | `translation_guards_multi_digit_global_indices` (real `size10`, exact guarded MSL); the one-digit-N mutant fails with `unguarded size10` |
| Matcher corrupted lookalikes (`11 +`, `v1 +`, `/ 4.0`) | Token boundaries on both ends (preceding char not alphanumeric/`_`; stride not followed by alphanumeric/`_`/`.`); negatives pinned byte-for-byte, red → green |
| Universal `2^30` claim | Scoped: `2^30` for bare `f32`, `2^28` for `vec3<f32>`/`vec4<f32>` (16-byte stride), `2^29` for their `f16` counterparts; also restored the missing `0` in "0-byte binding" |
| P3: struct-tail golden fixture is text-only; that shader does not compile on Metal (base and HEAD) | Pre-existing alias-removal defect, not introduced here. The fixture's doc comment now says it is translation-only; recorded as a follow-up in the design doc §9 |

## 9. Review round 2 triage (`c424666`, reviewer `gpt-6.3-astra` / `high`)

Two P2s and two P3s, all verified; fixes on this branch:

| Finding | Disposition |
|---|---|
| Left boundary accepted the last digit of a float (`4.1`, `.1`, `1e+1`, `1e-1`) | Negatives added red, then the left reject set gained `.`, `+`, `-` (decimal point and exponent signs are numeric continuations). Real naga emission rejects no count: binary operators are space-separated, unary operands parenthesised. Red → green |
| `2^28` vector example needed a component type | `vec3<f32>`/`vec4<f32>` named, 16-byte stride stated; `2^29` for their `f16` counterparts recorded. Corrected in the CHANGELOG, both doc comments, and this plan |
| Multi-digit fixture missed a 9↔10 transposition | `a10` now has a distinct element layout (`vec4<f32>`, 16); the transposition mutant fails with `unguarded size10 with element size 16`. Restored tree re-verified |
| Follow-up landed under §10, not the cited §9 | Moved into §9 (Risks and open decisions), before the §10 heading |

## 10. Review round 3 — CONVERGED (`46edd1e`, reviewer `gpt-6.3-astra` / `high`)

0 P1 / 0 P2 / 1 P3. All four round-2 dispositions verified fixed by the
reviewer; 19 real naga counts guarded, 84 synthetic boundary cases
passed; the 9↔10 and 3↔4 transposition mutants failed. The surviving
same-layout swap (8↔9) is an oracle limitation, not a production
numbering error.

- **P3 — `f16` vector widths:** `vec2<f16>` (size 4, stride 4) wraps to
  `2^30` like the 4-byte scalar case; `2^29` applies only to
  `vec3<f16>`/`vec4<f16>`. Verified arithmetically
  (`1 + ((0 - O - S) mod 2^32) / T`) against the reviewer's recorded
  layouts. The example now says "their `f16` counterparts", tying the
  `2^29` figure to the vec3/vec4 widths.
