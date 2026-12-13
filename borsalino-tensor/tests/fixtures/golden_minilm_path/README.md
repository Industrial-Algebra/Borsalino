# The golden embedding-path fixtures (T4a)

The end-to-end golden vectors for the composed sentence-embedding
path: real published weights, the corpus shared with Katakuri's
tokenizer golden vectors, and expected outputs computed by a trusted
reference stack implementing **our contract semantics**.

## `weights.bin` + `index.json`

- `weights.bin` — the pruned weight tensors, f32 little-endian,
  concatenated in the canonical order the index names. 7.2 MB.
- `index.json` — `{schema, provenance, tensors {name: {offset,
  count, shape}}, singles [26], batch {rows [3]},
  gelu_deviation_erf_vs_tanh}`. Offsets and counts are in f32
  ELEMENTS. Expected outputs are hex bit patterns (`u32::from_bits`
  decode) — no float-representation ambiguity.

## Provenance

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0),
  `model.safetensors` from
  `https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2`.
  Layer-0 + the embedding subset, values VERBATIM: the word table is
  pruned to the corpus vocabulary (142 of 30522 rows — verbatim rows,
  gathered; the remap is in each entry's `ids`), positions are the
  verbatim rows `0..128` (the corpus max length), everything else is
  the full tensor.
- **Corpus:** Katakuri's `tests/fixtures/golden_minilm.json` — the 26
  singles and the 3-entry batch (BatchLongest-padded, masks with
  zeros). Both halves of the sentence-embedding story prove against
  the same corpus: Katakuri's tokenizer goldens pin text→ids, these
  pin ids→embedding.
- **Reference stack:** numpy 2.5.5 f32 (BLAS matmuls), the generation
  script `generate.py` beside this README. It implements the
  CONTRACT's semantics step-for-step: select-MIN masking (not the
  HF additive -10000), q-pre-scale (`1/sqrt(D)` applied to Q, the
  `attention_scale` host expression), the tanh gelu (the contract's
  order and literals), biased-variance LayerNorm with eps 1e-12,
  the f32-weighted masked mean, rowwise L2 + broadcast division.

## The deviations from the published model's exact forward pass

Two deliberate ones, both the CONTRACT's choice:

1. **gelu_tanh, not the published erf gelu.** MiniLM's config says
   `hidden_act: "gelu"` = erf gelu; the T3a contract ships gelu_tanh
   only (gelu_erf deferred). The measured deviation on the first
   corpus case is in `index.json` (`gelu_deviation_erf_vs_tanh`):
   max_abs 7.25e-5, max_rel 9.2e-2 (the relative spikes on
   near-zero components of the unit vector — abs is the meaningful
   number). The golden pins OUR tanh path; the deviation is recorded
   so a future gelu_erf op has its acceptance number.
2. **Select-MIN masking, not the HF additive -10000.** The T3b
   attention contract REPLACES masked scores with f32::MIN — additive
   masking only reaches MIN when |score| ≪ half-ulp(MIN); see the
   T3b review history for why. Identical for every unmasked position.

## Regeneration (only if the corpus or the path contract changes —
committed outputs are the contract)

```sh
/path/to/venv/bin/python generate.py <model.safetensors> \
    <Katakuri>/tests/fixtures/golden_minilm.json .
```

numpy is the only dependency. The script is deterministic (no RNG);
the model file is downloaded, never committed.

## The measured seam table (the golden tests' bounds)

| comparison | measured worst | pinned bound |
|---|---|---|
| CPU twin vs fixture (numpy) | 5.3e-7 vector-rel | 1e-5 |
| GPU twin vs fixture (5080, Vulkan) | 5.155e-7 vector-rel | 1e-5 |
| GPU twin vs CPU twin | 3.106e-7 vector-rel | 1e-5 |
| GPU determinism (two runs) | bit-identical | bit-equality |

All three are 29-case worst (26 singles + 3 padded batch rows). The
pre-head-split bug (a flat `[S, H]` re-viewed as `[1, heads, S, D]`)
measured 4.4e-1 — three orders above the bounds, which is the point
of pinning them.
