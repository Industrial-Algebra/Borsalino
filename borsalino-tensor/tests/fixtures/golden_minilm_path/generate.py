#!/usr/bin/env python3
"""Generate the T4a golden embedding-path fixtures.

The trusted reference stack: numpy f32 (BLAS matmuls), implementing the
BORSALINO-TENSOR CONTRACT semantics step-for-step over the real published
weights of sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0), on the
tokenization corpus shared with Katakuri's golden vectors.

The fixture is the contract — regenerate only if the corpus or the path
contract changes, deliberately.

Usage:
    /path/to/venv/python generate.py <model.safetensors> <golden_minilm.json> <out-dir>

What it writes:
    weights.bin  — the pruned verbatim weight tensors, f32 LE, concatenated
    index.json   — tensor offsets/shapes, the corpus (ids, masks, remap),
                   expected outputs as hex bit patterns, provenance
    (README.md is hand-written beside this script.)
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

F32 = np.float32
MIN_F32 = np.float32(-3.4028234663852886e38)

# The immutable inputs this fixture was generated from (T4a r1 P2:
# regeneration verifies against these by default and fails closed;
# a deliberate input change updates this table IN THE SAME COMMIT as
# the regenerated outputs, via --allow-drift).
PINNED = {
    "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "model_sha256": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "corpus_sha256": "4e29ebcf21cbba9319a391d2f986abe815bd4acf1efc8b0fbe17d8de7303625f",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path):
    data = Path(path).read_bytes()
    hlen = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + hlen])
    out = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if spec["dtype"] != "F32":
            # position_ids is an I64 constant buffer, not a weight —
            # skip rather than assert; the F32 gate below still guards
            # everything the path reads.
            continue
        begin, end = spec["data_offsets"]
        out[name] = (
            np.frombuffer(data, dtype="<f4", count=spec["shape"][0]
                          if len(spec["shape"]) == 1
                          else int(np.prod(spec["shape"])),
                          offset=8 + hlen + begin)
            .reshape(spec["shape"])
            .astype(F32)
        )
    return out


def layer_norm(x, w, b, eps):
    # Contract semantics: biased variance, eps inside the sqrt,
    # (x - mean) * s * w + b in exactly that association.
    mean = x.sum(axis=-1, dtype=F32) / F32(x.shape[-1])
    dev = x - mean[..., None]
    var = (dev * dev).sum(axis=-1, dtype=F32) / F32(x.shape[-1])
    s = F32(1.0) / np.sqrt(var + F32(eps))
    return (x - mean[..., None]) * s[..., None] * w + b


def gelu_tanh(x):
    # Contract order and literals: c = x*x*x; inner = x + 0.044715*c;
    # arg = 0.7978846*inner; t = tanh(arg); 0.5*x*(1+t).
    c = x * x * x
    inner = x + F32(0.044715) * c
    arg = F32(0.7978846) * inner
    t = np.tanh(arg)
    return F32(0.5) * x * (F32(1.0) + t)


def gelu_erf(x):
    # The published model's activation ("hidden_act": "gelu" in HF =
    # erf gelu). Measured for the deviation record, not pinned.
    from math import sqrt

    return F32(0.5) * x * (F32(1.0) + np.vectorize(
        lambda v: _erf_f32(v), otypes=[F32])(x / F32(sqrt(2.0))))


def _erf_f32(v):
    # numpy has no f32 erf; compute in f64 (the libm reference) and
    # round once — the trusted-stack form.
    import math

    return F32(math.erf(float(v)))


def attention(q, k, v, mask, heads):
    # Contract semantics (T3b/T3c): scale applied to Q first
    # (attention_scale: 1/sqrt(D) as the f32 host expression); scores =
    # q_scaled @ K^T; the mask REPLACES masked scores with exactly
    # f32::MIN (select, not additive); softmax with max-subtraction;
    # probs @ V. No additive bias, no K scaling.
    b, s, width = q.shape
    d = width // heads
    scale = F32(1.0) / np.sqrt(F32(d))
    qs = q * scale

    def head_view(t):
        return t.reshape(b, s, heads, d).transpose(0, 2, 1, 3)

    qh, kh, vh = head_view(qs), head_view(k), head_view(v)
    scores = qh @ kh.transpose(0, 1, 3, 2)  # [B, H, S, S]

    # The select: mask [B, S] -> [B, 1, 1, S]; masked -> exactly MIN.
    m = mask[:, None, None, :] == 0.0
    scores = np.where(m, MIN_F32, scores)

    # Softmax with max-subtraction (the row max; masked rows are all
    # MIN -> uniform, our unconditional contract).
    row_max = scores.max(axis=-1, keepdims=True)
    e = np.exp(scores - row_max)
    denom = e.sum(axis=-1, keepdims=True, dtype=F32)
    probs = e / denom

    ctx = probs @ vh  # [B, H, S, D]
    return ctx.transpose(0, 2, 1, 3).reshape(b, s, width)


def masked_mean(x, mask):
    # [B, S, D] + [B, S] -> [B, D]: the f32-weighted mean; an all-zero
    # mask row is zero by contract.
    weight = mask.sum(axis=1, dtype=F32)  # [B]
    out = np.zeros((x.shape[0], x.shape[2]), dtype=F32)
    for b in range(x.shape[0]):
        if weight[b] == 0.0:
            continue
        out[b] = (x[b] * mask[b][:, None]).sum(axis=0, dtype=F32) / weight[b]
    return out


def l2_normalize(x):
    # rowwise_l2_norm (the norm value) then broadcast_div: [R, D] /
    # [R, 1].
    norms = np.sqrt((x * x).sum(axis=-1, dtype=F32))
    return x / norms[..., None]


def reference_path(w, ids, mask, gelu):
    """The composed embedding path: embeddings -> layer 0 -> pooling.

    gather word/pos/type -> add -> LayerNorm(1e-12) -> QKV GEMMs ->
    12-head attention (mask select) -> out-proj GEMM + residual -> LN ->
    FFN1 GEMM -> gelu -> FFN2 GEMM + residual -> LN -> masked_mean ->
    l2 normalize.
    """
    s = len(ids)
    ids = np.array(ids, dtype=np.int64)
    mask = np.array(mask, dtype=F32)

    x = (
        w["word"][ids]
        + w["pos"][:s]
        + w["type"][0]
    ).astype(F32)
    x = layer_norm(x, w["e_ln_w"], w["e_ln_b"], 1e-12)

    q = x @ w["wq"].T + w["bq"]
    k = x @ w["wk"].T + w["bk"]
    v = x @ w["wv"].T + w["bv"]
    # The typed door's attention is 4-D [B, heads, S, D]; the path
    # reshapes [S, W] -> [1, S, W] (and the attention reshapes to
    # [1, heads, S, D] internally). The reference mirrors the shapes.
    a = attention(q[None, :, :], k[None, :, :], v[None, :, :], mask[None, :], heads=12)[0]
    o = a @ w["wo"].T + w["bo"]
    x = layer_norm(x + o, w["a_ln_w"], w["a_ln_b"], 1e-12)

    h = gelu(x @ w["w1"].T + w["b1"])
    x = layer_norm(x + (h @ w["w2"].T + w["b2"]), w["o_ln_w"], w["o_ln_b"], 1e-12)

    pooled = masked_mean(x[None, :, :], mask[None, :])[0]
    return l2_normalize(pooled[None, :])[0]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    model_path, golden_path, out_dir = args[0], args[1], Path(args[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fail-closed regeneration: the inputs are verified against the
    # pinned digests unless --allow-drift is passed for a deliberate
    # change (which must update PINNED in the same commit).
    model_sha = sha256_file(model_path)
    corpus_sha = sha256_file(golden_path)
    drift = {
        "model_sha256": (model_sha, PINNED["model_sha256"]),
        "corpus_sha256": (corpus_sha, PINNED["corpus_sha256"]),
    }
    mismatches = [k for k, (got, want) in drift.items() if got != want]
    if mismatches and "--allow-drift" not in flags:
        for k in mismatches:
            got, want = drift[k]
            print(f"input {k}: {got}\n  pinned: {want}", file=sys.stderr)
        print(
            "refusing: the inputs differ from the pinned digests; pass"
            " --allow-drift for a deliberate change (update PINNED in the"
            " same commit)",
            file=sys.stderr,
        )
        sys.exit(1)

    tensors = read_safetensors(model_path)
    golden = json.loads(Path(golden_path).read_text())

    L0 = "encoder.layer.0."
    raw = {
        "word": tensors["embeddings.word_embeddings.weight"],
        "pos": tensors["embeddings.position_embeddings.weight"],
        "type": tensors["embeddings.token_type_embeddings.weight"],
        "e_ln_w": tensors["embeddings.LayerNorm.weight"],
        "e_ln_b": tensors["embeddings.LayerNorm.bias"],
        "wq": tensors[L0 + "attention.self.query.weight"],
        "bq": tensors[L0 + "attention.self.query.bias"],
        "wk": tensors[L0 + "attention.self.key.weight"],
        "bk": tensors[L0 + "attention.self.key.bias"],
        "wv": tensors[L0 + "attention.self.value.weight"],
        "bv": tensors[L0 + "attention.self.value.bias"],
        "wo": tensors[L0 + "attention.output.dense.weight"],
        "bo": tensors[L0 + "attention.output.dense.bias"],
        "a_ln_w": tensors[L0 + "attention.output.LayerNorm.weight"],
        "a_ln_b": tensors[L0 + "attention.output.LayerNorm.bias"],
        "w1": tensors[L0 + "intermediate.dense.weight"],
        "b1": tensors[L0 + "intermediate.dense.bias"],
        "w2": tensors[L0 + "output.dense.weight"],
        "b2": tensors[L0 + "output.dense.bias"],
        "o_ln_w": tensors[L0 + "output.LayerNorm.weight"],
        "o_ln_b": tensors[L0 + "output.LayerNorm.bias"],
    }

    # The corpus: Katakuri's 26 singles + the 3-batch (BatchLongest).
    corpus = [(e["text"], e["ids"], e["attention_mask"]) for e in golden["singles"]]
    batch = [(e["text"], e["ids"], e["attention_mask"]) for e in golden["batch"]]

    # Prune the word table to the union of corpus ids — verbatim rows,
    # gathered; the remap (orig id -> row) is part of the fixture.
    used = sorted({i for _, ids, _ in corpus + batch for i in ids})
    remap = {orig: row for row, orig in enumerate(used)}
    w = dict(raw)
    w["word"] = raw["word"][np.array(used, dtype=np.int64)]
    max_s = max(len(ids) for _, ids, _ in corpus + batch)
    w["pos"] = raw["pos"][:max_s]

    # Expected outputs: the tanh-gelu path (our contract) per single,
    # and the batch case; plus the erf-gelu deviation measurement.
    expected = []
    for text, ids, mask in corpus:
        remapped = [remap[i] for i in ids]
        out = reference_path(w, remapped, mask, gelu_tanh)
        expected.append({
            "text": text,
            "ids": [remap[i] for i in ids],
            "orig_ids": ids,
            "mask": mask,
            "expected": [f"{v:08x}" for v in out.view(np.uint32)],
        })
    # The batch case: the batch's own BatchLongest padding is already in
    # each entry's ids/mask. Stored as ROWS (one ids/mask/expected per
    # row): a [B=3, S] batch must reproduce the per-row computations
    # row-for-row, and the padded rows are what exercise the mask path
    # (the singles are all-unmasked).
    batch_entry = {
        "texts": [t for t, _, _ in batch],
        "rows": [
            {
                "ids": [remap[i] for i in ids],
                "mask": mask,
                "expected": [
                    f"{v:08x}"
                    for v in reference_path(w, [remap[i] for i in ids], mask, gelu_tanh)
                    .view(np.uint32)
                ],
            }
            for _, ids, mask in batch
        ],
    }

    # The erf-gelu deviation (documented, not pinned): same path with
    # the published model's erf activation.
    dev_case = corpus[0]
    dev_ids = [remap[i] for i in dev_case[1]]
    tanh_out = reference_path(w, dev_ids, dev_case[2], gelu_tanh)
    erf_out = reference_path(w, dev_ids, dev_case[2], gelu_erf)
    rel = np.abs(erf_out - tanh_out) / np.maximum(np.abs(tanh_out), F32(1e-30))
    deviation = {
        "case": dev_case[0],
        "max_abs": float(np.abs(erf_out - tanh_out).max()),
        "max_rel": float(rel.max()),
    }

    # weights.bin: canonical order, f32 LE.
    ORDER = [
        "word", "pos", "type",
        "e_ln_w", "e_ln_b",
        "wq", "bq", "wk", "bk", "wv", "bv",
        "wo", "bo", "a_ln_w", "a_ln_b",
        "w1", "b1", "w2", "b2", "o_ln_w", "o_ln_b",
    ]
    tensor_index = {}
    blob = bytearray()
    for name in ORDER:
        t = np.ascontiguousarray(w[name], dtype="<f4")
        tensor_index[name] = {
            "offset": len(blob) // 4,
            "count": int(t.size),
            "shape": list(t.shape),
        }
        blob += t.tobytes()
    (out_dir / "weights.bin").write_bytes(bytes(blob))

    index = {
        "schema": "borsalino-tensor/golden-minilm-path/1",
        "provenance": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "source": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors",
            "source_revision": PINNED["model_revision"],
            "source_immutable": f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{PINNED['model_revision']}/model.safetensors",
            "model_sha256": model_sha,
            "corpus_path": "Katakuri/tests/fixtures/golden_minilm.json (sibling checkout)",
            "corpus_sha256": corpus_sha,
            "numpy_version": np.__version__,
            "license": "Apache-2.0",
            "weights": "layer-0 + embeddings subset, verbatim values; the word table pruned to the corpus vocabulary (verbatim rows, gathered); positions 0..max-S (verbatim rows)",
            "corpus": "Katakuri tests/fixtures/golden_minilm.json (singles + batch) — the shared tokenizer golden vectors",
            "reference": f"numpy {np.__version__} f32, the contract semantics (select-MIN masking, q-pre-scale, tanh gelu, biased-variance LayerNorm eps 1e-12)",
        },
        "tensors": tensor_index,
        "singles": expected,
        "batch": batch_entry,
        "gelu_deviation_erf_vs_tanh": deviation,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")

    print(f"wrote {out_dir}/weights.bin ({len(blob)} bytes), index.json")
    print(f"corpus: {len(expected)} singles + 1 batch of {len(batch)}")
    print(f"word table pruned: {len(used)} of 30522 rows; max S = {max_s}")
    print(f"gelu erf-vs-tanh deviation on '{deviation['case']}': "
          f"max_abs {deviation['max_abs']:.3e}, max_rel {deviation['max_rel']:.3e}")


if __name__ == "__main__":
    main()
