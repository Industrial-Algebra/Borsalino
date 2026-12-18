// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! The consumer-facing typed execution API (T2d-2).
//!
//! [`GpuTensor`] owns a device buffer and a row-major f32 layout, and
//! holds an [`Arc<TensorGpu>`](std::sync::Arc) so every tensor produced
//! from an executor dispatches through the same pipeline cache. Op
//! methods borrow operands ([`GpuTensorRef`] for weight-section views
//! and other borrowed tensors), allocate only the output, and return a
//! new owning tensor — data flows device-to-device between steps with
//! no host round-trip.
//!
//! Every op runs the same four-layer gate as the harness entries
//! (entry-arity → dtype → contract gate → op policy) over the tensors'
//! layouts, then dispatches through [`GpuBackend::dispatch_v`] with the
//! operands as views, the output as a whole buffer, and the op-params
//! buffer trailing. The harness entries (`execute_*`) remain the
//! host-slice door with its read-back per call; the binding machinery
//! is the substrate's two doors — whole buffers vs views — not a
//! duplicated contract.
//!
//! # Empty operands
//!
//! A zero-length storage binding is invalid, so empty tensors carry no
//! view ([`GpuTensorRef`] holds `None`). Where the contract makes an
//! empty operand produce a nonempty output, the typed path returns the
//! **contract value** directly instead of dispatching:
//!
//! - `sum` of an empty tensor is the scalar `0.0` (an empty
//!   left-to-right accumulation — what the kernel computes for zero
//!   terms);
//! - `matmul`/`batched_matmul` with a zero inner dimension produce the
//!   all-zero output (an empty contraction accumulates to `0.0`);
//! - `rowwise_l2_norm` on `[R, 0]` and `masked_mean` on `[B, 0, D]`
//!   produce zero rows (zero terms, and an all-masked row, both `0.0`);
//! - `max` of an empty tensor REJECTS with
//!   [`TensorError::EmptyReduction`] — the CPU gate, not a value.
//!
//! The equivalence tests pin each short-circuit against the harness
//! entry's dispatched result, bit-for-bit.

use std::sync::Arc;

use borsalino::{GpuBackend, GpuBuffer, GpuBufferView};

use crate::dtype::{Dtype, require_contract};
use crate::error::TensorError;
use crate::layout::{Shape, TensorLayout};
use crate::op::TensorOp;

use super::{
    BroadcastKernel, GpuKernel, TensorGpu, broadcast_params, gate, gpu_err, require_elementwise,
    require_f32_ports, workgroup_count,
};

// ── GpuTensorRef — a borrowed operand ─────────────────────────────────

/// A borrowed typed operand: a byte-ranged view into a parent buffer
/// plus the row-major f32 layout the kernel reads it as.
///
/// Created by [`GpuTensor::as_ref`] (a whole-tensor view) or
/// [`WeightStore::get`](crate::gpu::weights::WeightStore::get) (a
/// manifest entry's span inside the section buffer). An **empty**
/// tensor has no view — a zero-length storage binding is invalid — and
/// carries only its layout; ops whose contract makes an empty operand
/// meaningful handle that case before binding (see the module docs).
#[derive(Clone, Debug)]
pub struct GpuTensorRef<'a> {
    view: Option<GpuBufferView<'a>>,
    layout: TensorLayout,
}

impl<'a> GpuTensorRef<'a> {
    /// The operand's shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// The element count.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.layout.shape().element_count()).unwrap_or(usize::MAX)
    }

    /// Whether the operand holds zero elements (no view — see the
    /// type docs).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.view.is_none()
    }

    /// The view, when the operand is nonempty.
    pub(crate) fn view(&self) -> Option<&GpuBufferView<'a>> {
        self.view.as_ref()
    }

    /// A view-less ref (empty operand) — ops check `is_empty` before
    /// binding; the empty contracts handle the rest.
    pub(crate) fn viewless(layout: TensorLayout) -> Self {
        Self { view: None, layout }
    }

    /// A ref over a validated view (the weight store's constructor).
    pub(crate) fn from_parts(view: GpuBufferView<'a>, layout: TensorLayout) -> Self {
        Self {
            view: Some(view),
            layout,
        }
    }
}

// ── GpuTensor — an owning device tensor ───────────────────────────────

/// A typed, device-resident f32 tensor: an owning [`GpuBuffer`], a
/// row-major f32 [`TensorLayout`], and the shared executor that
/// produced it.
///
/// Op methods are `&self` — operands are borrowed, the output is a
/// freshly allocated buffer wrapped in a new `GpuTensor`. Intermediate
/// values in a composed pipeline stay on the device;
/// [`to_host`](GpuTensor::to_host) is the single read-back.
pub struct GpuTensor<B: GpuBackend> {
    ctx: Arc<TensorGpu<B>>,
    buffer: GpuBuffer,
    layout: TensorLayout,
}

impl<B: GpuBackend> std::fmt::Debug for GpuTensor<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTensor")
            .field("shape", self.layout.shape())
            .finish_non_exhaustive()
    }
}

impl<B: GpuBackend> GpuTensor<B> {
    /// Upload host data as a device tensor, one buffer, one copy.
    ///
    /// The shape's element count must equal the data length — the same
    /// span check the contract gate performs, applied at construction.
    ///
    /// # Errors
    ///
    /// [`TensorError::ByteLenMismatch`] on a span mismatch,
    /// [`TensorError::GpuDispatch`] on a failed upload.
    pub fn from_host(
        ctx: &Arc<TensorGpu<B>>,
        data: &[f32],
        shape: &Shape,
    ) -> Result<Self, TensorError> {
        let layout = TensorLayout::row_major(Dtype::F32, shape.clone())?;
        if u64::try_from(data.len()).unwrap_or(u64::MAX) != layout.shape().element_count() {
            return Err(TensorError::ByteLenMismatch {
                name: "GpuTensor::from_host".to_string(),
                shape: shape.dims().to_vec(),
                dtype: Dtype::F32,
                expected: layout.shape().element_count(),
                got: data.len() as u64,
            });
        }
        require_contract(Dtype::F32)?;
        let buffer = ctx
            .backend()
            .create_buffer(data)
            .map_err(|e| TensorError::GpuDispatch {
                op: "GpuTensor::from_host",
                message: format!("upload: {e}"),
            })?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            layout,
        })
    }

    /// An empty tensor of the given shape (zero elements; nothing ever
    /// binds it).
    pub(crate) fn empty(ctx: &Arc<TensorGpu<B>>, shape: Shape) -> Result<Self, TensorError> {
        let layout = TensorLayout::row_major(Dtype::F32, shape)?;
        let buffer =
            ctx.backend()
                .create_buffer_uninit::<f32>(0)
                .map_err(|e| TensorError::GpuDispatch {
                    op: "GpuTensor::empty",
                    message: format!("empty allocation: {e}"),
                })?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            layout,
        })
    }

    /// Re-view the tensor: the same buffer, a caller-declared shape
    /// (T4a's view op — the contract's [`Reshape`]).
    ///
    /// Zero dispatches, zero data movement: the tensor's shape is
    /// metadata beside the buffer, so this builds the new row-major
    /// layout and rebinds it to the same storage. The element count
    /// is preserved exactly — a view, not a resize. The composed
    /// embedding path's `[S, H] <-> [B, heads, S, D]` transitions run
    /// through here.
    ///
    /// Consumes the source: the tensor's buffer is an owning GPU
    /// resource with a destructor, and a view with shared ownership
    /// would need an `Arc` through every op. The composed path
    /// reshapes freshly produced tensors, so move semantics are the
    /// natural form.
    ///
    /// # Errors
    ///
    /// [`TensorError::ReshapeCountMismatch`] when the declared dims'
    /// product is not this tensor's element count (the source is
    /// dropped — the mismatch is a caller bug, not a recoverable
    /// state).
    pub fn reshape(self, dims: &[u32]) -> Result<GpuTensor<B>, TensorError> {
        let declared = Shape::new(dims)?;
        let expected = self.layout.shape().element_count();
        if declared.element_count() != expected {
            return Err(TensorError::ReshapeCountMismatch {
                op: "reshape",
                expected,
                got: declared.dims().to_vec(),
            });
        }
        let GpuTensor { ctx, buffer, .. } = self;
        let layout = TensorLayout::row_major(Dtype::F32, declared)?;
        Ok(GpuTensor {
            ctx,
            buffer,
            layout,
        })
    }

    /// A tensor of contract zeros — the empty-contraction and
    /// zero-term results (see module docs).
    pub(crate) fn zeros(
        ctx: &Arc<TensorGpu<B>>,
        shape: &Shape,
        count: usize,
    ) -> Result<Self, TensorError> {
        let data = vec![0.0f32; count];
        Self::from_host(ctx, &data, shape)
    }

    /// Read the whole tensor back to host, one copy.
    ///
    /// # Errors
    ///
    /// [`TensorError::GpuDispatch`] on a failed read.
    pub fn to_host(&self) -> Result<Vec<f32>, TensorError> {
        self.ctx
            .backend()
            .read_buffer(&self.buffer)
            .map_err(|e| TensorError::GpuDispatch {
                op: "GpuTensor::to_host",
                message: format!("readback: {e}"),
            })
    }

    /// The tensor's shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// The element count.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.layout.shape().element_count()).unwrap_or(usize::MAX)
    }

    /// Whether the tensor holds zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The whole tensor as a borrowed operand.
    ///
    /// Empty tensors produce a view-less ref (see
    /// [`GpuTensorRef`]); ops handle the empty contract before binding.
    #[must_use]
    pub fn as_ref(&self) -> GpuTensorRef<'_> {
        GpuTensorRef {
            view: if self.is_empty() {
                None
            } else {
                self.buffer.whole_view().ok()
            },
            layout: self.layout.clone(),
        }
    }

    /// The shared executor this tensor dispatches through.
    #[must_use]
    pub fn context(&self) -> &Arc<TensorGpu<B>> {
        &self.ctx
    }

    /// Operand views in port order; callers guarantee nonempty operands
    /// (the empty contracts run before binding), so a `None` view here
    /// is a bug in this module and is reported loudly.
    fn operand_views<'v>(
        operands: &[&GpuTensorRef<'v>],
        op_name: &'static str,
    ) -> Result<Vec<GpuBufferView<'v>>, TensorError> {
        operands
            .iter()
            .map(|operand| {
                operand.view().copied().ok_or_else(|| TensorError::GpuDispatch {
                    op: op_name,
                    message: format!(
                        "empty operand reached binding for shape {:?} — the empty contract should have short-circuited",
                        operand.shape().dims()
                    ),
                })
            })
            .collect()
    }

    fn wrap_output(
        ctx: &Arc<TensorGpu<B>>,
        buffer: GpuBuffer,
        out_shape: Shape,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            layout: TensorLayout::row_major(Dtype::F32, out_shape)?,
        })
    }

    // ── Unary elementwise ──────────────────────────────────────────

    /// `relu` — comparison-form positive part (see the op's contract).
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn relu(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::Relu;
        require_f32_ports::<K>()?;
        let in_shape = self.layout.shape();
        let out_shape = gate::<K>(&[in_shape], &[self.len()], self.len())?;
        require_elementwise::<K>(&[in_shape], &out_shape)?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[],
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `tanh` — elementwise activation, transcendental equivalence
    /// class (measured ulp bound vs the CPU reference).
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn tanh(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::Tanh;
        require_f32_ports::<K>()?;
        let in_shape = self.layout.shape();
        let out_shape = gate::<K>(&[in_shape], &[self.len()], self.len())?;
        require_elementwise::<K>(&[in_shape], &out_shape)?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[],
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `gelu_tanh` — the candle `GeluApproximate` chain, transcendental
    /// equivalence class.
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn gelu_tanh(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::GeluTanh;
        require_f32_ports::<K>()?;
        let in_shape = self.layout.shape();
        let out_shape = gate::<K>(&[in_shape], &[self.len()], self.len())?;
        require_elementwise::<K>(&[in_shape], &out_shape)?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[],
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `softmax` — max-subtracted over the trailing axis, one
    /// invocation per leading row (serial within the row). A zero
    /// trailing axis rejects.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for rank-0 inputs,
    /// [`TensorError::EmptyTrailingAxis`], the contract gate's errors,
    /// or a dispatch failure.
    pub fn softmax(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::Softmax;
        require_f32_ports::<K>()?;
        if self.shape().rank() < 1 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 1 or more",
                got: self.shape().rank(),
            });
        }
        let in_shape = self.layout.shape();
        let out_shape = gate::<K>(&[in_shape], &[self.len()], self.len())?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let d = *self.shape().dims().last().expect("rank >= 1 checked") as usize;
        let rows = self.len() / d;
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[d as u32],
            workgroup_count(rows),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `layer_norm` — trailing-axis normalization with affine; `eps`
    /// is a runtime model property (carried to the kernel as bits in
    /// the params buffer). One invocation per leading row. A zero
    /// trailing axis rejects; weight and bias must be `[D]`.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`], [`TensorError::EmptyTrailingAxis`],
    /// [`TensorError::InnerDimensionMismatch`], the contract gate's
    /// errors, or a dispatch failure.
    pub fn layer_norm(
        &self,
        weight: &GpuTensorRef<'_>,
        bias: &GpuTensorRef<'_>,
        eps: f32,
    ) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::LayerNorm;
        require_f32_ports::<K>()?;
        let in_shape = self.layout.shape();
        let w_shape = weight.shape();
        let b_shape = bias.shape();
        let out_shape = gate::<K>(
            &[in_shape, w_shape, b_shape],
            &[self.len(), weight.len(), bias.len()],
            self.len(),
        )?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let d = *in_shape
            .dims()
            .last()
            .expect("shape rule guarantees rank >= 1") as usize;
        let rows = self.len() / d;
        let lhs_ref = self.as_ref();
        let weight_ref = weight.clone();
        let bias_ref = bias.clone();
        let views = Self::operand_views(&[&lhs_ref, &weight_ref, &bias_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[d as u32, eps.to_bits()],
            workgroup_count(rows),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `transpose_last2` — `[..., S, D] -> [..., D, S]`, a pure
    /// permutation (bit-exact).
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for rank < 2, the contract gate's
    /// errors, or a dispatch failure.
    pub fn transpose_last2(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::TransposeLast2;
        require_f32_ports::<K>()?;
        if self.shape().rank() < 2 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 2 or more",
                got: self.shape().rank(),
            });
        }
        let in_shape = self.layout.shape();
        let out_shape = gate::<K>(&[in_shape], &[self.len()], self.len())?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let dims = in_shape.dims();
        let n = dims.len();
        let s = dims[n - 2];
        let d = dims[n - 1];
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_len = self.len();
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[s, d],
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    // ── Binary elementwise / broadcast ─────────────────────────────

    fn binary<K>(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError>
    where
        K: GpuKernel + BroadcastKernel + TensorOp,
    {
        require_f32_ports::<K>()?;
        let lhs_shape = self.layout.shape();
        let rhs_shape = rhs.shape();
        let out_shape = gate::<K>(
            &[lhs_shape, rhs_shape],
            &[self.len(), rhs.len()],
            self.len().max(rhs.len()),
        )?;
        let broadcast = lhs_shape.element_count() != out_shape.element_count()
            || rhs_shape.element_count() != out_shape.element_count();
        if broadcast && K::SHAPE_RULE != crate::op::ShapeRule::Broadcast {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "op's rule is {:?}; unequal shapes are not broadcast for it",
                    K::SHAPE_RULE
                ),
            });
        }
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let out_buf = if broadcast {
            let params = broadcast_params(&[lhs_shape, rhs_shape], &out_shape)?;
            let lhs_ref = self.as_ref();
            let rhs_ref = rhs.clone();
            let views = Self::operand_views(&[&lhs_ref, &rhs_ref], K::NAME)?;
            self.ctx
                .dispatch_typed_broadcast::<K>(&views, out_len, &params)?
        } else {
            let params = K::params(&[lhs_shape, rhs_shape])?;
            let lhs_ref = self.as_ref();
            let rhs_ref = rhs.clone();
            let views = Self::operand_views(&[&lhs_ref, &rhs_ref], K::NAME)?;
            self.ctx.dispatch_typed::<K>(
                &views,
                out_len,
                &params,
                workgroup_count(out_len),
                (256, 1, 1),
            )?
        };
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `add` — elementwise for equal shapes, stride-mapped broadcast
    /// otherwise (never a materialized expansion).
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn add(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        self.binary::<crate::ops::l0::Add>(rhs)
    }

    /// `mul` — elementwise / broadcast, as [`add`](GpuTensor::add).
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn mul(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        self.binary::<crate::ops::l0::Mul>(rhs)
    }

    /// `broadcast_div` — division with the broadcast shape rule.
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn broadcast_div(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        self.binary::<crate::ops::l0::BroadcastDiv>(rhs)
    }

    // ── Gather ─────────────────────────────────────────────────────

    /// `gather` — embedding-table row lookup. Indices are
    /// runtime-computed `u32` values, not checkpoint data: they upload
    /// per call by design, mirroring the harness entry's contract.
    ///
    /// # Errors
    ///
    /// [`TensorError::IndexOutOfRange`] before any dispatch (the CPU
    /// gate, host-side — same as the harness entry), or the contract
    /// gate's errors.
    pub fn gather(&self, indices: &[u32]) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l0::Gather;
        let table_shape = self.layout.shape();
        let idx_shape = Shape::new(&[indices.len() as u32])?;
        let cols = table_shape.dims().get(1).copied().unwrap_or(0);
        let out_len = indices.len().saturating_mul(cols as usize);
        let out_shape = gate::<K>(
            &[table_shape, &idx_shape],
            &[self.len(), indices.len()],
            out_len,
        )?;
        // Index validation (the CPU gate, host-side) — BEFORE dispatch.
        let rows = table_shape.dims()[0];
        for (position, &index) in indices.iter().enumerate() {
            if index >= rows {
                return Err(TensorError::IndexOutOfRange {
                    op: <K as TensorOp>::NAME,
                    position: position as u64,
                    index,
                    rows,
                });
            }
        }
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        // Port order: table view first, then the freshly uploaded
        // index buffer as a whole view; output and params trail.
        let table_ref = self.as_ref();
        let operands = [&table_ref];
        let mut views = Self::operand_views(&operands, K::NAME)?;
        let idx_buf = self
            .ctx
            .backend()
            .create_buffer(indices)
            .map_err(gpu_err::<K>)?;
        views.push(idx_buf.whole_view().map_err(gpu_err::<K>)?);
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &[],
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    // ── Reductions ─────────────────────────────────────────────────

    /// `sum` — full reduction to a scalar, strictly left-to-right (the
    /// FixedOrderReduction contract). An empty tensor sums to `0.0`
    /// (the contract value; see module docs).
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn sum(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l1::Sum;
        require_f32_ports::<K>()?;
        if self.is_empty() {
            // The kernel's empty accumulation: 0.0 — pinned equal to
            // the harness entry's dispatched result in the tests.
            let scalar = Shape::new(&[])?;
            return GpuTensor::from_host(&self.ctx, &[0.0], &scalar);
        }
        let out_shape = gate::<K>(&[self.layout.shape()], &[self.len()], 1)?;
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        // One sequential invocation: the parenthesization IS the
        // contract.
        let out_buf = self
            .ctx
            .dispatch_typed::<K>(&views, 1, &[], (1, 1, 1), (1, 1, 1))?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `max` — full reduction with earliest-wins ties. An EMPTY input
    /// rejects with [`TensorError::EmptyReduction`] (the CPU gate).
    ///
    /// # Errors
    ///
    /// [`TensorError::EmptyReduction`] on an empty input, the contract
    /// gate's errors, or a dispatch failure.
    pub fn max(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l1::Max;
        if self.is_empty() {
            return Err(TensorError::EmptyReduction {
                op: crate::ops::l1::Max::NAME,
            });
        }
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(&[self.layout.shape()], &[self.len()], 1)?;
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_buf = self
            .ctx
            .dispatch_typed::<K>(&views, 1, &[], (1, 1, 1), (1, 1, 1))?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `rowwise_l2_norm` — `[R, C] -> [R]`, one invocation per row,
    /// sequential accumulation within the row. `[R, 0]` produces `R`
    /// zero rows (the contract value; see module docs); `[0, C]`
    /// produces an empty result with no dispatch.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for non-rank-2 input, the
    /// contract gate's errors, or a dispatch failure.
    pub fn rowwise_l2_norm(&self) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l1::RowwiseL2Norm;
        require_f32_ports::<K>()?;
        // Rank guard BEFORE indexing (r1 P1): a rank-0 shape would
        // panic at dims()[0] before the gate's validate rejects it.
        if self.shape().rank() != 2 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 2",
                got: self.shape().rank(),
            });
        }
        let out_shape = gate::<K>(
            &[self.layout.shape()],
            &[self.len()],
            self.shape().dims()[0] as usize,
        )?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        // Zero columns with nonzero rows: zero terms per row -> zero
        // rows, the kernel's own result for an empty accumulation
        // (pinned in the tests).
        if self.is_empty() {
            let rows = self.shape().dims()[0] as usize;
            return GpuTensor::zeros(&self.ctx, &out_shape, rows);
        }
        let params = K::params(&[self.layout.shape()])?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let lhs_ref = self.as_ref();
        let views = Self::operand_views(&[&lhs_ref], K::NAME)?;
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &params,
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// `masked_mean` — `[B,S,D] + [B,S] -> [B,D]`, both accumulation
    /// loops strictly left-to-right over the token axis. A zero-`S`
    /// input produces all-zero rows (the contract value; an empty row
    /// of tokens means mean `0.0`); a zero-width output writes nothing.
    ///
    /// # Errors
    ///
    /// The contract gate's errors, or a dispatch failure.
    pub fn masked_mean(&self, mask: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l1::MaskedMean;
        require_f32_ports::<K>()?;
        let b = self.shape().dims().first().copied().unwrap_or(0);
        let d = self.shape().dims().get(2).copied().unwrap_or(0);
        let out_count = u64::from(b).saturating_mul(u64::from(d));
        let out_shape = gate::<K>(
            &[self.layout.shape(), mask.shape()],
            &[self.len(), mask.len()],
            out_count as usize,
        )?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        // Zero tokens with nonzero output: every row is all-masked,
        // which the contract defines as 0.0 (pinned in the tests).
        if self.is_empty() {
            let count = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
            return GpuTensor::zeros(&self.ctx, &out_shape, count);
        }
        let params = K::params(&[self.layout.shape(), mask.shape()])?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let lhs_ref = self.as_ref();
        let mask_ref = mask.clone();
        let views = Self::operand_views(&[&lhs_ref, &mask_ref], K::NAME)?;
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &params,
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    /// The attention mask step (T3b): `select(MASK_NEG, self, mask !=
    /// 0.0)` with NumPy broadcasting — a score survives a nonzero
    /// mask entry, else becomes exactly `f32::MIN`. In the attention
    /// composition the mask is `[B,1,1,S]` (the `[B,S]` tokenizer mask
    /// re-viewed). Exact — no seam. The mask entry is truthy here;
    /// the `{0.0, 1.0}` restriction is [`Self::attention`]'s
    /// contract, validated on the host slice there.
    pub fn attention_mask(&self, mask: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        self.binary::<crate::ops::l3::AttentionMask>(mask)
    }

    /// The shared attention validation prologue — ONE copy of the
    /// contract gate for the composed and fused methods (drift
    /// between two copies of a contract is how silent divergences
    /// start). Rank, mask shape, the shape rule, the `{0.0, 1.0}`
    /// restriction BEFORE the empty short-circuit (r1 #81 P1), and
    /// the empty return itself.
    fn attention_validate(
        &self,
        k: &GpuTensor<B>,
        v: &GpuTensor<B>,
        mask: &[f32],
    ) -> Result<(Shape, usize, usize), TensorError> {
        type K = crate::ops::l3::Attention;
        require_f32_ports::<K>()?;
        let q_shape = self.layout.shape();
        let k_shape = k.layout.shape();
        let v_shape = v.layout.shape();
        // The mask arrives as a host slice; its layout is implied
        // [B,S] and validated against Q's batch and sequence axes.
        let q_dims = q_shape.dims();
        if q_dims.len() != 4 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 4",
                got: q_shape.rank(),
            });
        }
        let (b, s) = (q_dims[0] as usize, q_dims[2] as usize);
        let mask_shape = Shape::new(&[b as u32, s as u32])?;
        if mask.len() != b * s {
            return Err(TensorError::ByteLenMismatch {
                name: K::NAME.to_string(),
                shape: vec![b as u32, s as u32],
                dtype: Dtype::F32,
                expected: u64::from(u32::try_from(b * s).unwrap_or(u32::MAX))
                    * u64::from(std::mem::size_of::<f32>() as u32),
                got: u64::try_from(std::mem::size_of_val(mask)).unwrap_or(u64::MAX),
            });
        }
        let out_shape = gate::<K>(
            &[q_shape, k_shape, v_shape, &mask_shape],
            &[self.len(), k.len(), v.len(), mask.len()],
            self.len(),
        )?;
        // The {0.0, 1.0} restriction runs BEFORE the empty
        // short-circuit (r1 #81 P1: an empty output — e.g. D=0 — with
        // a mask slice holding 0.5 must still reject) — the shared
        // copy (the harness entry validates through it too).
        crate::gpu::validate_attention_mask(K::NAME, mask)?;
        Ok((out_shape, b, s))
    }

    /// Scaled dot-product attention with key-padding mask (T3b) — the
    /// composed form on the typed door. `self` is `Q [B,H,S,D]`;
    /// `k` and `v` are `[B,H,S,D]`; `mask` is the fleet-native
    /// `[B,S]` 0/1 form (the tokenizer's, the same one `masked_mean`
    /// takes) as a HOST slice — it uploads once per call, exactly the
    /// gather-indices pattern (runtime data, not a stored weight).
    /// Returns `[B,H,S,D]`.
    ///
    /// The composition (see [`crate::ops::l3::Attention`] for the full
    /// contract): host-computed `scale = 1/sqrt(D)` applied once to `Q`
    /// as a `[1]`-broadcast multiply; `scores = Q_scaled · K^T` via
    /// `transpose_last2` + `batched_matmul`; the mask step
    /// ([`attention_mask`]: the `[B,S]` mask re-viewed `[B,1,1,S]`,
    /// REPLACING masked scores with exactly `f32::MIN`);
    /// `softmax` over the trailing axis; `probs · V` via
    /// `batched_matmul`. Two `[B,H,S,S]` intermediates live on
    /// the device — the fused T3c kernel removes them.
    ///
    /// Every kernel in the chain is a fixed-order form, so the
    /// composed dispatch is deterministic (repeat-dispatch bit-for-bit
    /// on one door); cross-door equivalence is the softmax seam only.
    pub fn attention(
        &self,
        k: &GpuTensor<B>,
        v: &GpuTensor<B>,
        mask: &[f32],
    ) -> Result<GpuTensor<B>, TensorError> {
        let (out_shape, b, s) = self.attention_validate(k, v, mask)?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        // Empty S with nonzero output is impossible (S is in the
        // output); the softmax's EmptyTrailingAxis rejection cannot
        // fire through this path — the short-circuit above covers
        // every empty case.
        // Step 1 — the scale, applied once (the shared host
        // expression — attention_scale — so the composed operand and
        // the fused params bits cannot drift; no GPU seam in a host
        // scalar).
        let d = out_shape.dims()[3] as usize;
        let scale = crate::gpu::attention_scale(d as u32);
        let scale_t = GpuTensor::from_host(&self.ctx, &[scale], &Shape::new(&[1])?)?;
        let q_scaled = self.mul(&scale_t.as_ref())?;
        // Step 2 — scores = Q_scaled · K^T.
        let k_t = k.transpose_last2()?;
        let mut scores = q_scaled.batched_matmul(&k_t.as_ref())?;
        // Step 3 — the mask step: the [B,S] host mask re-viewed as
        // [B,1,1,S] (identical row-major bytes) and uploaded; the
        // select REPLACES masked scores with exactly MASK_NEG —
        // replace, not add, is what makes the fully-masked-row
        // guarantee total (see the AttentionMask docs).
        let mask_shape_4d = Shape::new(&[b as u32, 1, 1, s as u32])?;
        let mask_t = GpuTensor::from_host(&self.ctx, mask, &mask_shape_4d)?;
        scores = scores.attention_mask(&mask_t.as_ref())?;
        // Step 4 — softmax over the trailing (key) axis.
        let probs = scores.softmax()?;
        // Step 5 — out = probs · V.
        probs.batched_matmul(&v.as_ref())
    }

    /// The FUSED scaled dot-product attention (T3c) — same contract,
    /// same mask, same validation as [`Self::attention`]: one kernel,
    /// one invocation per `(b,h,i)` row, serial within the row, and
    /// NO `[B,H,S,S]` score or probability intermediate ever
    /// materialized — the memory-traffic win over the composed path
    /// (the `K^T` transpose is replaced by swapped indexing inside
    /// the kernel).
    ///
    /// The kernel mirrors the composed path's arithmetic step-for-
    /// step — the pre-scaled `Q` multiply (the scale from the same
    /// host expression, riding the params buffer as bits), the
    /// fma-per-term score chain, the mask select, the softmax's
    /// max/sum/divide order, the fma-per-term output contraction —
    /// so the fused and composed results are **bit-exact against
    /// each other** on one door, and share the same single cross-door
    /// seam (the softmax `exp`). Determinism: fixed order, serial
    /// within each row (the T2b reduction discipline — parallelism
    /// across rows only).
    ///
    /// Choose it over the composed form when the score matrix's
    /// memory traffic dominates (large `B·H·S²`; T4's perf gates
    /// measure the crossover).
    pub fn attention_fused(
        &self,
        k: &GpuTensor<B>,
        v: &GpuTensor<B>,
        mask: &[f32],
    ) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l3::Attention;
        let (out_shape, b, s) = self.attention_validate(k, v, mask)?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        let rows = b
            .checked_mul(out_shape.dims()[1] as usize)
            .and_then(|x| x.checked_mul(s))
            .ok_or_else(|| TensorError::GpuDispatch {
                op: K::NAME,
                message: "row count overflows usize".to_string(),
            })?;
        let out_len = self.len();
        // The mask uploads once per call as [B,S] (the kernel reads
        // it directly — no re-view, no broadcast buffer).
        let mask_shape = Shape::new(&[b as u32, s as u32])?;
        let mask_t = GpuTensor::from_host(&self.ctx, mask, &mask_shape)?;
        let q_ref = self.as_ref();
        let k_ref = k.as_ref();
        let v_ref = v.as_ref();
        let m_ref = mask_t.as_ref();
        let views = Self::operand_views(&[&q_ref, &k_ref, &v_ref, &m_ref], K::NAME)?;
        let q_shape = self.layout.shape();
        let params = crate::gpu::attention_params(&[q_shape])?;
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &params,
            workgroup_count(rows),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }

    // ── GEMM ───────────────────────────────────────────────────────

    /// `matmul` — `[M,K] x [K,N] -> [M,N]`, K ascending, one `fma`
    /// request per term (FixedOrderGemm). `K = 0` produces the
    /// all-zero output (the contract value; see module docs).
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for non-rank-2 inputs, the
    /// contract gate's errors, or a dispatch failure.
    pub fn matmul(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l2::MatMul;
        // Guards BEFORE indexing (the #74 r1 lesson): rank on both
        // ports, then a u64-widened output count.
        for (port, shape) in [(0, self.shape()), (1, rhs.shape())] {
            if shape.rank() != 2 {
                return Err(TensorError::RankMismatch {
                    op: K::NAME,
                    port,
                    expected: "rank 2",
                    got: shape.rank(),
                });
            }
        }
        let m = self.shape().dims()[0];
        let n = rhs.shape().dims()[1];
        let out_count = u64::from(m).saturating_mul(u64::from(n));
        self.gemm::<K>(rhs, out_count)
    }

    /// `batched_matmul` — `[B,H,S,D] x [B,H,D,T] -> [B,H,S,T]`,
    /// per-slice GEMM, `D` ascending (FixedOrderGemm). `D = 0` produces
    /// all zeros; empty `B`/`H`/`S`/`T` writes nothing.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] for non-rank-4 inputs, the
    /// contract gate's errors, or a dispatch failure.
    pub fn batched_matmul(&self, rhs: &GpuTensorRef<'_>) -> Result<GpuTensor<B>, TensorError> {
        type K = crate::ops::l2::BatchedMatMul;
        for (port, shape) in [(0, self.shape()), (1, rhs.shape())] {
            if shape.rank() != 4 {
                return Err(TensorError::RankMismatch {
                    op: K::NAME,
                    port,
                    expected: "rank 4",
                    got: shape.rank(),
                });
            }
        }
        // Zero-aware checked output count (r1 #75): any zero dim ->
        // exact empty output, no overflow computing the product first.
        let dims = [
            self.shape().dims()[0],
            self.shape().dims()[1],
            self.shape().dims()[2],
            rhs.shape().dims()[3],
        ];
        let out_count = super::dim_product(&dims)?;
        self.gemm::<K>(rhs, out_count)
    }

    fn gemm<K>(&self, rhs: &GpuTensorRef<'_>, out_count: u64) -> Result<GpuTensor<B>, TensorError>
    where
        K: GpuKernel + TensorOp,
    {
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(
            &[self.layout.shape(), rhs.shape()],
            &[self.len(), rhs.len()],
            out_count as usize,
        )?;
        if out_shape.element_count() == 0 {
            return GpuTensor::empty(&self.ctx, out_shape);
        }
        // Zero inner dimension: the empty contraction accumulates to
        // 0.0 per output element — the kernel's own result (pinned in
        // the tests).
        if self.is_empty() || rhs.is_empty() {
            let count = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
            return GpuTensor::zeros(&self.ctx, &out_shape, count);
        }
        let params = K::params(&[self.layout.shape(), rhs.shape()])?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let lhs_ref = self.as_ref();
        let rhs_ref = rhs.clone();
        let views = Self::operand_views(&[&lhs_ref, &rhs_ref], K::NAME)?;
        let out_buf = self.ctx.dispatch_typed::<K>(
            &views,
            out_len,
            &params,
            workgroup_count(out_len),
            (256, 1, 1),
        )?;
        GpuTensor::wrap_output(&self.ctx, out_buf, out_shape)
    }
}
