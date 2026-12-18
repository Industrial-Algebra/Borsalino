// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! The composed sentence-embedding path (T4, handover §5).
//!
//! `gather → GEMMs → layer_norm → gelu → attention → masked_mean → l2`
//! over ONE real BERT encoder layer: the MiniLM-L6-H384 shape family
//! (`H = 384`, `12` heads, `D = 32`, `I = 1536`, LayerNorm epsilon
//! `1e-12`), which is the shape the golden vectors pin
//! (`tests/fixtures/golden_minilm_path/`, weights verbatim from
//! `sentence-transformers/all-MiniLM-L6-v2` — see the fixture README).
//!
//! Two twins run the SAME op sequence:
//!
//! - **The CPU twin** ([`SentenceEncoder::forward`]) — the
//!   [`Executable`](crate::exec::Executable) implementations, op by op,
//!   with the same operand shapes and orders the GPU door composes. This
//!   is the oracle: every step is the T1/T3 reference arithmetic, so a
//!   cross-door difference is a GPU seam, never a CPU question.
//! - **The GPU twin** ([`SentenceEncoder::forward_gpu`], feature `gpu`)
//!   — the typed door's methods, the identical sequence, including the
//!   `[S, H] ↔ [B, heads, S, D]` [`Reshape`](crate::ops::l0::Reshape)
//!   view transitions between the GEMMs and attention.
//!
//! ## The op sequence
//!
//! ```text
//! w = gather(word, ids)        p = gather(pos, 0..S)        t = gather(type, 0s)
//! x = layer_norm(w + p + t, e_ln, eps)
//! q,k,v = add(matmul(x, w{q,k,v}ᵀ), b{q,k,v})           // 3 GEMMs + broadcast biases
//! qh,kh,vh = split_heads(q, k, v)  // t2 -> reshape -> t2: [S,H] -> [heads,S,D]
//! a = attention([1,heads,S,D] views, mask)               // the fused door
//! a2 = merge_heads(a)            // the inverse chain -> [S, H]
//! x = layer_norm(x + add(matmul(a, woᵀ), bo), a_ln)      // out-proj + residual
//! h = gelu_tanh(add(matmul(x, w1ᵀ), b1))                 // FFN up
//! x = layer_norm(x + add(matmul(h, w2ᵀ), b2), o_ln)      // FFN down + residual
//! pooled = masked_mean(reshape(x, [1,S,H]), mask)
//! out = broadcast_div(pooled, reshape(rowwise_l2_norm(pooled), [1,1]))
//! ```
//!
//! The mask is the tokenizer's 0/1 form and masks KEYS (padding
//! positions); pad query rows compute values that
//! [`masked_mean`](crate::ops::l1::MaskedMean) drops. Attention runs
//! through the FUSED kernel (`attention_fused`) — bit-exact with the
//! composed door on the recorded stacks — and the GPU twin's golden
//! comparison against the CPU oracle is the end-to-end seam
//! measurement.

use crate::error::TensorError;
use crate::exec::{Executable, View};
use crate::layout::{Shape, TensorLayout};

#[cfg(feature = "gpu")]
use crate::gpu::TensorGpu;
#[cfg(feature = "gpu")]
use crate::gpu::typed::GpuTensor;
#[cfg(feature = "gpu")]
use borsalino::GpuBackend;

/// A row-major f32 layout.
fn layout(dims: &[u32]) -> Result<TensorLayout, TensorError> {
    TensorLayout::row_major(crate::dtype::Dtype::F32, Shape::new(dims)?)
}

/// The output length for a call, pre-validated as the op's own gate
/// will check it (the helpers allocate, the op gates, and a
/// disagreement is a bug in the helper, not the path).
fn out_len(dims: &[u32]) -> Result<usize, TensorError> {
    Ok(usize::try_from(Shape::new(dims)?.element_count()).unwrap_or(usize::MAX))
}

/// `add` with both operand shapes and the (broadcast) output shape.
fn add(
    a: &[f32],
    a_dims: &[u32],
    b: &[f32],
    b_dims: &[u32],
    out_dims: &[u32],
) -> Result<Vec<f32>, TensorError> {
    let (la, lb) = (layout(a_dims)?, layout(b_dims)?);
    let mut out = vec![0.0_f32; out_len(out_dims)?];
    crate::ops::l0::Add::execute((View::new(&la, a), View::new(&lb, b)), &mut out)?;
    Ok(out)
}

/// `gather` — `table [rows, w]` by `ids [s]` -> `[s, w]`.
fn gather(table: &[f32], rows: u32, w: u32, ids: &[u32]) -> Result<Vec<f32>, TensorError> {
    let s = ids.len() as u32;
    let lt = layout(&[rows, w])?;
    let li = TensorLayout::row_major(crate::dtype::Dtype::U32, Shape::new(&[s])?)?;
    let mut out = vec![0.0_f32; out_len(&[s, w])?];
    crate::ops::l0::Gather::execute((View::new(&lt, table), View::new(&li, ids)), &mut out)?;
    Ok(out)
}

/// `layer_norm` — values `[s, h]` + the affine pair + eps.
fn layer_norm(
    x: &[f32],
    s: u32,
    h: u32,
    (lw, lb): &(Vec<f32>, Vec<f32>),
    eps: f32,
) -> Result<Vec<f32>, TensorError> {
    let (lx, lwn, lbn) = (layout(&[s, h])?, layout(&[h])?, layout(&[h])?);
    let mut out = vec![0.0_f32; out_len(&[s, h])?];
    crate::ops::l3::LayerNorm::execute(
        (
            View::new(&lx, x),
            View::new(&lwn, lw),
            View::new(&lbn, lb),
            eps,
        ),
        &mut out,
    )?;
    Ok(out)
}

/// `matmul` — `[s, k] @ [k, w]` -> `[s, w]`.
fn matmul(a: &[f32], s: u32, k: u32, b: &[f32], w: u32) -> Result<Vec<f32>, TensorError> {
    let (la, lb) = (layout(&[s, k])?, layout(&[k, w])?);
    let mut out = vec![0.0_f32; out_len(&[s, w])?];
    crate::ops::l2::MatMul::execute((View::new(&la, a), View::new(&lb, b)), &mut out)?;
    Ok(out)
}

/// `gelu_tanh` — `[s, w]` in place.
fn gelu(x: &[f32], s: u32, w: u32) -> Result<Vec<f32>, TensorError> {
    let lx = layout(&[s, w])?;
    let mut out = vec![0.0_f32; x.len()];
    crate::ops::l3::GeluTanh::execute(View::new(&lx, x), &mut out)?;
    Ok(out)
}

/// `attention` — Q, K, V `[1, heads, s, d]` + mask `[1, s]`.
fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: u32,
    s: u32,
    d: u32,
    mask: &[f32],
) -> Result<Vec<f32>, TensorError> {
    let qkd = layout(&[1, heads, s, d])?;
    let lm = layout(&[1, s])?;
    let mut out = vec![0.0_f32; out_len(&[1, heads, s, d])?];
    crate::ops::l3::Attention::execute(
        (
            View::new(&qkd, q),
            View::new(&qkd, k),
            View::new(&qkd, v),
            View::new(&lm, mask),
        ),
        &mut out,
    )?;
    Ok(out)
}

/// `masked_mean` — values `[1, s, h]` + mask `[1, s]` -> `[1, h]`.
fn masked_mean(x: &[f32], s: u32, h: u32, mask: &[f32]) -> Result<Vec<f32>, TensorError> {
    let (lx, lm) = (layout(&[1, s, h])?, layout(&[1, s])?);
    let mut out = vec![0.0_f32; out_len(&[1, h])?];
    crate::ops::l1::MaskedMean::execute((View::new(&lx, x), View::new(&lm, mask)), &mut out)?;
    Ok(out)
}

/// `rowwise_l2_norm` — `[1, h]` -> `[1]`.
fn l2_norm(x: &[f32], h: u32) -> Result<Vec<f32>, TensorError> {
    let lx = layout(&[1, h])?;
    let mut out = vec![0.0_f32; 1];
    crate::ops::l1::RowwiseL2Norm::execute(View::new(&lx, x), &mut out)?;
    Ok(out)
}

/// `broadcast_div` — `pooled [1, h] / norms [1, 1]` -> `[1, h]`.
fn div(a: &[f32], h: u32, b: &[f32]) -> Result<Vec<f32>, TensorError> {
    let (la, lb) = (layout(&[1, h])?, layout(&[1, 1])?);
    let mut out = vec![0.0_f32; out_len(&[1, h])?];
    crate::ops::l0::BroadcastDiv::execute((View::new(&la, a), View::new(&lb, b)), &mut out)?;
    Ok(out)
}

/// The trailing-two-axes transpose of a rank-2 `[r, c]` matrix.
fn transpose2(data: &[f32], r: u32, c: u32) -> Result<Vec<f32>, TensorError> {
    let l = layout(&[r, c])?;
    let mut out = vec![0.0_f32; data.len()];
    crate::ops::l3::TransposeLast2::execute(View::new(&l, data), &mut out)?;
    Ok(out)
}

/// The head split: `[S, H]` token-major -> `[heads, S, D]`
/// head-major — a REAL permutation, not a re-view (a flat `[S, H]`
/// read directly as `[1, heads, S, D]` scrambles tokens and heads).
/// Expressed through the op set as `transpose2 -> re-view
/// [heads, D, S] -> transpose_last2`, an exact permutation.
fn split_heads(data: &[f32], s: u32, heads: u32, d: u32) -> Result<Vec<f32>, TensorError> {
    let t = transpose2(data, s, heads * d)?; // [H, S]
    let lt = layout(&[heads, d, s])?;
    let mut out = vec![0.0_f32; data.len()];
    crate::ops::l3::TransposeLast2::execute(View::new(&lt, &t), &mut out)?;
    Ok(out)
}

/// The head merge — the split's inverse: `[heads, S, D]` ->
/// `transpose_last2 -> re-view [H, S] -> transpose2` -> `[S, H]`.
fn merge_heads(data: &[f32], heads: u32, s: u32, d: u32) -> Result<Vec<f32>, TensorError> {
    let lt = layout(&[heads, s, d])?;
    let mut t = vec![0.0_f32; data.len()];
    crate::ops::l3::TransposeLast2::execute(View::new(&lt, data), &mut t)?;
    transpose2(&t, heads * d, s)
}

/// The composed sentence encoder: one BERT encoder layer plus
/// attention-masked mean pooling and L2 normalization.
///
/// The fields are the verbatim published weights (the golden tests
/// construct this from the committed fixture; see
/// `tests/fixtures/golden_minilm_path/`). Weight matrices are in the
/// publisher's `[out, in]` layout — both twins transpose at use, which
/// is exactly what the typed door's `transpose_last2` does.
#[derive(Clone, Debug)]
pub struct SentenceEncoder {
    /// The embedding table `[V, H]` (pruned to the corpus vocabulary —
    /// verbatim rows).
    pub word: Vec<f32>,
    /// The word table's row count (`V`).
    pub word_rows: u32,
    /// The position table `[pos_rows, H]` (verbatim rows `0..max S`).
    pub pos: Vec<f32>,
    /// The token-type table `[2, H]`.
    pub token_type: Vec<f32>,
    /// The embedding LayerNorm's affine pair `(weight, bias)`.
    pub embed_ln: (Vec<f32>, Vec<f32>),
    /// Query projection `[H, H]` + bias.
    pub query: (Vec<f32>, Vec<f32>),
    /// Key projection `[H, H]` + bias.
    pub key: (Vec<f32>, Vec<f32>),
    /// Value projection `[H, H]` + bias.
    pub value: (Vec<f32>, Vec<f32>),
    /// Attention output projection `[H, H]` + bias.
    pub attn_out: (Vec<f32>, Vec<f32>),
    /// The post-attention LayerNorm's affine pair.
    pub attn_ln: (Vec<f32>, Vec<f32>),
    /// FFN up-projection `[I, H]` + bias.
    pub ffn_up: (Vec<f32>, Vec<f32>),
    /// FFN down-projection `[H, I]` + bias.
    pub ffn_down: (Vec<f32>, Vec<f32>),
    /// The post-FFN LayerNorm's affine pair.
    pub out_ln: (Vec<f32>, Vec<f32>),
    /// The attention head count.
    pub heads: u32,
    /// The LayerNorm epsilon (a model property, not a buffer).
    pub eps: f32,
}

impl SentenceEncoder {
    /// Whether the configuration is dimensionally consistent — the
    /// check both doors run BEFORE any dimension arithmetic (T4a r1
    /// P1: the public fields are legal to mutate, so a zero row
    /// count, an empty table, or an indivisible width must fail
    /// through this typed door, never a division panic).
    ///
    /// The exactness claims: the word table is `[word_rows, H]`; the
    /// position table is `[pos_rows, H]`; the token-type table is
    /// `[2, H]` (the forward pass's fixed two-type vocabulary); `H`
    /// is divisible by `heads`; every affine pair is `[H]`; the
    /// square projections are `[H, H]`; the FFN pair is
    /// `[I, H]`/`[H, I]` with matching `I` and biases.
    ///
    /// # Errors
    ///
    /// [`TensorError::InvalidPathConfig`] naming the inconsistent
    /// field, one violation per call (first found).
    pub fn validate(&self) -> Result<(), TensorError> {
        let bad = |message: &str| {
            Err::<(), TensorError>(TensorError::InvalidPathConfig {
                op: "sentence_encoder",
                message: message.to_string(),
            })
        };
        let n = |v: &Vec<f32>| v.len() as u64;
        if self.word_rows == 0 {
            return bad("word_rows is zero");
        }
        if self.word.is_empty() {
            return bad("word table is empty (width would be zero)");
        }
        if n(&self.word) % self.word_rows as u64 != 0 {
            return bad("word.len() is not a multiple of word_rows");
        }
        let h = n(&self.word) / self.word_rows as u64;
        if self.heads == 0 {
            return bad("heads is zero");
        }
        if h % self.heads as u64 != 0 {
            return bad("width is not divisible by heads");
        }
        if self.pos.is_empty() || n(&self.pos) % h != 0 {
            return bad("pos is empty or not a multiple of the width");
        }
        if n(&self.token_type) != 2 * h {
            return bad("token_type is not [2, width]");
        }
        for (field, pair) in [
            ("embed_ln", &self.embed_ln),
            ("attn_ln", &self.attn_ln),
            ("out_ln", &self.out_ln),
        ] {
            if n(&pair.0) != h || n(&pair.1) != h {
                return bad(&format!("{field} is not [width] x 2"));
            }
        }
        for (field, pair) in [
            ("query", &self.query),
            ("key", &self.key),
            ("value", &self.value),
            ("attn_out", &self.attn_out),
        ] {
            if n(&pair.0) != h * h || n(&pair.1) != h {
                return bad(&format!("{field} is not [width, width] + [width]"));
            }
        }
        let i = n(&self.ffn_up.0) / h;
        if i == 0 || n(&self.ffn_up.0) % h != 0 || n(&self.ffn_up.1) != i {
            return bad("ffn_up is not [I, width] + [I]");
        }
        if n(&self.ffn_down.0) != i * h || n(&self.ffn_down.1) != h {
            return bad("ffn_down is not [width, I] + [width]");
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return bad("eps is not a finite non-negative");
        }
        Ok(())
    }

    /// The hidden width `H` (crate-private: valid only after
    /// [`validate`](Self::validate) — the doors call it first, so the
    /// infallible arithmetic cannot divide by zero).
    fn width(&self) -> u32 {
        (self.word.len() as u64 / self.word_rows as u64) as u32
    }

    /// The position table's row count (crate-private, as `width`).
    fn pos_rows(&self) -> u32 {
        (self.pos.len() as u64 / self.width() as u64) as u32
    }

    /// Run the path on the CPU door — the oracle. `ids` are row
    /// indices into [`Self::word`] (the fixture's remapped ids);
    /// `mask` is the tokenizer's 0/1 form, one entry per token,
    /// masking KEYS. The result is `H` values (the `[1, H]` row).
    ///
    /// # Errors
    ///
    /// Whatever the composed ops reject — a mask value outside {0, 1},
    /// an id past the table, or a non-finite intermediate (the gate
    /// that makes a NaN visible at the op boundary rather than
    /// silently poisoning the embedding).
    pub fn forward(&self, ids: &[u32], mask: &[f32]) -> Result<Vec<f32>, TensorError> {
        self.validate()?;
        let h = self.width();
        let s = ids.len() as u32;
        let d = h / self.heads;

        // Embeddings: three gathers, two adds.
        let w = gather(&self.word, self.word_rows, h, ids)?;
        let pos_ids: Vec<u32> = (0..s).collect();
        let p = gather(&self.pos, self.pos_rows(), h, &pos_ids)?;
        let type_ids = vec![0_u32; s as usize];
        let t = gather(&self.token_type, 2, h, &type_ids)?;
        let x = add(
            &add(&w, &[s, h], &p, &[s, h], &[s, h])?,
            &[s, h],
            &t,
            &[s, h],
            &[s, h],
        )?;

        // Embedding LayerNorm.
        let mut x = layer_norm(&x, s, h, &self.embed_ln, self.eps)?;

        // QKV: three GEMMs with broadcast biases.
        let q = self.project(&x, s, h, &self.query)?;
        let k = self.project(&x, s, h, &self.key)?;
        let v = self.project(&x, s, h, &self.value)?;

        // The head split (a real permutation), then attention over the
        // [1, heads, S, D] views.
        let q = split_heads(&q, s, self.heads, d)?;
        let k = split_heads(&k, s, self.heads, d)?;
        let v = split_heads(&v, s, self.heads, d)?;
        let a = attention(&q, &k, &v, self.heads, s, d, mask)?;
        let a = merge_heads(&a, self.heads, s, d)?;

        // Output projection + residual + LayerNorm.
        let a2 = self.project(&a, s, h, &self.attn_out)?;
        x = layer_norm(
            &add(&x, &[s, h], &a2, &[s, h], &[s, h])?,
            s,
            h,
            &self.attn_ln,
            self.eps,
        )?;

        // FFN: up-projection + bias + gelu, down-projection + bias.
        let (w1, b1) = &self.ffn_up;
        let i = (w1.len() / h as usize) as u32;
        let w1t = transpose2(w1, i, h)?;
        let up = add(&matmul(&x, s, h, &w1t, i)?, &[s, i], b1, &[i], &[s, i])?;
        let act = gelu(&up, s, i)?;

        let (w2, b2) = &self.ffn_down;
        let w2t = transpose2(w2, h, i)?;
        let down = add(&matmul(&act, s, i, &w2t, h)?, &[s, h], b2, &[h], &[s, h])?;

        x = layer_norm(
            &add(&x, &[s, h], &down, &[s, h], &[s, h])?,
            s,
            h,
            &self.out_ln,
            self.eps,
        )?;

        // Pooling: the masked mean over the token axis, then L2
        // normalize through broadcast_div.
        let pooled = masked_mean(&x, s, h, mask)?;
        let norms = l2_norm(&pooled, h)?;
        div(&pooled, h, &norms)
    }

    /// One projection: `matmul(x, wᵀ) + b` with the broadcast bias
    /// (the CPU door).
    fn project(
        &self,
        x: &[f32],
        s: u32,
        h: u32,
        (w, b): &(Vec<f32>, Vec<f32>),
    ) -> Result<Vec<f32>, TensorError> {
        let wt = transpose2(w, h, h)?;
        add(&matmul(x, s, h, &wt, h)?, &[s, h], b, &[h], &[s, h])
    }

    /// Run the path on the GPU typed door — the same op sequence, the
    /// fused attention, and the real `reshape` view transitions.
    /// `ids` and `mask` are as for [`Self::forward`]; the result is
    /// `H` values read back to host.
    ///
    /// # Errors
    ///
    /// Whatever the typed door rejects, plus dispatch failures.
    #[cfg(feature = "gpu")]
    pub fn forward_gpu<B: GpuBackend>(
        &self,
        ctx: &std::sync::Arc<TensorGpu<B>>,
        ids: &[u32],
        mask: &[f32],
    ) -> Result<Vec<f32>, TensorError> {
        self.validate()?;
        let h = self.width();
        let s = ids.len() as u32;
        let heads = self.heads;
        let d = h / heads;
        let up = |data: &[f32], dims: &[u32]| -> Result<GpuTensor<B>, TensorError> {
            GpuTensor::from_host(ctx, data, &Shape::new(dims)?)
        };

        // Embeddings: three gathers, two adds.
        let word_t = up(&self.word, &[self.word_rows, h])?;
        let w_t = word_t.gather(ids)?;
        let pos_ids: Vec<u32> = (0..s).collect();
        let p_t = up(&self.pos, &[self.pos_rows(), h])?.gather(&pos_ids)?;
        let type_ids = vec![0_u32; s as usize];
        let t_t = up(&self.token_type, &[2, h])?.gather(&type_ids)?;
        let x_t = w_t.add(&p_t.as_ref())?.add(&t_t.as_ref())?;

        // Embedding LayerNorm.
        let (lw, lb) = &self.embed_ln;
        let x_t = x_t.layer_norm(&up(lw, &[h])?.as_ref(), &up(lb, &[h])?.as_ref(), self.eps)?;

        // QKV GEMMs + biases.
        let q_t = self.project_gpu(&x_t, h, &self.query, ctx)?;
        let k_t = self.project_gpu(&x_t, h, &self.key, ctx)?;
        let v_t = self.project_gpu(&x_t, h, &self.value, ctx)?;

        // The head split through typed ops — transpose_last2, the
        // reshape view, transpose_last2 (a REAL permutation; a bare
        // [S, H] -> [1, heads, S, D] re-view would scramble tokens and
        // heads) — then the fused attention, then the inverse merge.
        let split = |t: GpuTensor<B>| -> Result<GpuTensor<B>, TensorError> {
            t.transpose_last2()?
                .reshape(&[heads, d, s])?
                .transpose_last2()?
                .reshape(&[1, heads, s, d])
        };
        let q4 = split(q_t)?;
        let k4 = split(k_t)?;
        let v4 = split(v_t)?;
        let a_t = q4.attention_fused(&k4, &v4, mask)?;
        let a_t = a_t
            .reshape(&[heads, s, d])?
            .transpose_last2()?
            .reshape(&[h, s])?
            .transpose_last2()?;

        // Output projection + residual + LayerNorm.
        let a2_t = self.project_gpu(&a_t, h, &self.attn_out, ctx)?;
        let (lw, lb) = &self.attn_ln;
        let x_t = x_t.add(&a2_t.as_ref())?.layer_norm(
            &up(lw, &[h])?.as_ref(),
            &up(lb, &[h])?.as_ref(),
            self.eps,
        )?;

        // FFN up + bias + gelu.
        let (w1, b1) = &self.ffn_up;
        let i = (w1.len() / h as usize) as u32;
        let w1_t = up(w1, &[i, h])?.transpose_last2()?;
        let b1_t = up(b1, &[i])?;
        let act_t = x_t
            .matmul(&w1_t.as_ref())?
            .add(&b1_t.as_ref())?
            .gelu_tanh()?;

        // FFN down + bias + residual + LayerNorm.
        let (w2, b2) = &self.ffn_down;
        let w2_t = up(w2, &[h, i])?.transpose_last2()?;
        let b2_t = up(b2, &[h])?;
        let down_t = act_t.matmul(&w2_t.as_ref())?.add(&b2_t.as_ref())?;
        let (lw, lb) = &self.out_ln;
        let x_t = x_t.add(&down_t.as_ref())?.layer_norm(
            &up(lw, &[h])?.as_ref(),
            &up(lb, &[h])?.as_ref(),
            self.eps,
        )?;

        // Pooling + normalize.
        let x3 = x_t.reshape(&[1, s, h])?;
        let mask_t = up(mask, &[1, s])?;
        let pooled = x3.masked_mean(&mask_t.as_ref())?;
        let norms = pooled.rowwise_l2_norm()?;
        let n2 = norms.reshape(&[1, 1])?;
        pooled.broadcast_div(&n2.as_ref())?.to_host()
    }

    /// The GPU projection twin: `matmul(x, wᵀ) + b`.
    #[cfg(feature = "gpu")]
    fn project_gpu<B: GpuBackend>(
        &self,
        x: &GpuTensor<B>,
        h: u32,
        (w, b): &(Vec<f32>, Vec<f32>),
        ctx: &std::sync::Arc<TensorGpu<B>>,
    ) -> Result<GpuTensor<B>, TensorError> {
        let w_t = GpuTensor::from_host(
            ctx,
            w,
            &Shape::new(&[h, h]).map_err(|e| TensorError::GpuDispatch {
                op: "reshape",
                message: e.to_string(),
            })?,
        )?;
        let wt = w_t.transpose_last2()?;
        let bias = GpuTensor::from_host(ctx, b, &Shape::new(&[h])?)?;
        x.matmul(&wt.as_ref())?.add(&bias.as_ref())
    }
}
