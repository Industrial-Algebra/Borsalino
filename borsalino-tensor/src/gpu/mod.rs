// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! GPU execution of the tensor op set through Borsalino (T2a + T2b).
//!
//! [`TensorGpu`] wraps any [`GpuBackend`] and executes contracted ops as
//! WGSL kernels: compile-once-per-op (cached), operands bound in port
//! order with the output last and any op-params buffers after it, one
//! dispatch sized from the output element count. The CPU reference
//! ([`crate::cpu`]) remains the equivalence oracle — every kernel test
//! in this crate runs both and compares per
//! [`DeterminismClass`](crate::op::DeterminismClass).
//!
//! T2b adds broadcast execution (stride-mapped in the kernel, never a
//! materialized expansion — equal shapes keep the elementwise pipeline)
//! and the fixed-order reductions (`sum`, `max`, `rowwise_l2_norm`,
//! `masked_mean`). Reduction kernels preserve the CPU reference's
//! accumulation order: one invocation per output element, accumulating
//! strictly left-to-right, one **fused multiply-add request per term**
//! (`fma` in WGSL, `mul_add` on the CPU). Two spec facts shape the
//! contract:
//!
//! - WGSL does not forbid contracting `acc + a*b` into an FMA — which
//!   is why the fusion is requested EXPLICITLY on both sides instead of
//!   left to the compiler.
//! - WGSL does not guarantee `fma` is single-rounded either: its
//!   accuracy is "inherited from `e1 * e2 + e3`", so a backend may
//!   legally evaluate it as separate rounded operations.
//!
//! There is therefore NO spec-level guarantee of accumulator
//! bit-equality. What exists is per-stack evidence, and it is exactly
//! as strong as the tests: the `gpu_fma_backend_semantics_probe`
//! requires the single-rounded answer from a standalone discriminator
//! kernel (fused `−2⁻⁴⁶` vs unfused `0`), and the reduction oracle
//! tests compare FINAL OUTPUTS — bit-exact for the ops with no
//! architecture-precision tail op (`sum`, `max`), ulp-bounded for
//! `masked_mean`/`rowwise_l2_norm` (whose division/sqrt tails could
//! mask a sub-ulp accumulator deviation). Accumulator bit-equality is
//! claimed for the tested fixtures and the probed `fma` semantics —
//! not verified as a full rounding sequence.
//! The order-preserving structure forecloses intra-axis parallelism (a
//! tree or chunked split is a different parenthesization, hence
//! different bits); parallelism is across output rows, where it is
//! free.
//!
//! T2c adds the GEMM pair (`matmul`, `batched_matmul`) — one invocation
//! per output element, the K contraction strictly ascending, one `fma`
//! request per term: the CPU reference's accumulation order and term
//! granularity (FixedOrderGemm). Both the batch/head walk and the
//! parallelism across output elements add no accumulation, so neither
//! can change a bit pattern.
//!
//! Two doors share this executor and its contract gates (T2d-2):
//! the **harness door** — the `execute_*` entries with per-call buffer
//! lifetimes (created, dispatched, read back), which remains the
//! verification surface — and the **typed door**
//! ([`typed`](crate::gpu::typed)): `GpuTensor` owns its buffer and
//! dispatches through [`GpuBackend::dispatch_v`] with operands as
//! views, so intermediate values flow device-to-device with no host
//! round-trip. Manifest-driven weight binding is
//! [`weights`](crate::gpu::weights): one section buffer, per-entry
//! views. The binding machinery is the substrate's two doors — whole
//! buffers vs views — not a duplicated contract.
//!
//! # Transcendental ops — the third equivalence seam (T3a)
//!
//! L3's activations break the linear exact-match class: the WGSL
//! `exp`/`tanh` intrinsics and CPU `libm` are different
//! implementations of the same functions. The operator settled the
//! design (2026-12-04, T3 plan §2): **measured-ulp tolerance** — the
//! `gpu_l3` probe measures the seam distances on the hardware it runs
//! on and the per-op equivalence tests assert within them. Measured
//! on this stack (RTX 5080):
//!
//! - **`tanh`** — <= 1 ulp over the normal range;
//! - **`exp`** — <= 2 ulp through the normal range, worst 30 ulp at
//!   the top of the finite range (the exp2 composition's rounding at
//!   maximum exponent, observed at `x = 88`) — bound 32;
//! - **`1/sqrt`** — <= 2 ulp (the T2b `sqrt` + `div` pair composed).
//!
//! Two amplification classes need a RELATIVE ruler instead of ulp
//! (the output is small exactly where the seam is amplified, so ulp
//! overstates the error):
//!
//! - **cancellation** — `gelu_tanh`'s `1 + tanh(arg)` cancels on
//!   negative inputs (measured ~3e-6 relative worst; bound 1e-4);
//!   `layer_norm`'s mean-division seam amplified by `x - mean`
//!   cancellation on large-magnitude/small-deviation rows (measured
//!   ~5.5e-3 relative worst; bound 1e-2). A CONSTANT row whose
//!   `sum / D` division is exact is bit-exact across doors (pinned);
//!   one whose division rounds is the wobble corner — the phantom
//!   deviation is unbounded in relative terms and stays out of the
//!   equivalence sweep.
//! - **subnormal results** — the pinned FTZ/DAZ seam (T2a): the GPU
//!   may flush them; comparisons accept the flushed form.
//!
//! The composed `attention` (T3b) and the FUSED kernel (T3c) share
//! one seam set: the composed path chains the measured forms above
//! and drifts 7.1e-7 relative worst vs the CPU reference (bound
//! 1e-5); the fused kernel replicates the composed arithmetic
//! step-for-step in a single dispatch — pre-scaled `Q` multiply,
//! fma-per-term scores, the mask select, the softmax order, the
//! fma-per-term output contraction — so **fused and composed are
//! bit-exact against each other** on one door, and the fused path's
//! cross-door drift is the same softmax seam (measured 1.28e-6 on
//! the same fixture class). The fused kernel never materializes the
//! `[B,H,S,S]` scores or probabilities: one invocation per `(b,h,i)`
//! row, serial within the row (the T2c discipline at row
//! granularity), the K^T read replaced by swapped indexing. Pass 3
//! accumulates j-outer with read-modify-write on the row's private
//! output slice — one `exp` per `(i, j)`, the composed path's own exp
//! count (its softmax kernel also evaluates `exp` in both its sum and
//! write passes). Its exact steps (scale, GEMM, the
//! `attention_mask` select, GEMM) carry no seam at all. The mask
//! step REPLACES masked scores with exactly `f32::MIN` (not the
//! candle/HF additive form — see `AttentionMask`'s docs): the
//! fully-masked-row uniform guarantee is total for any score
//! magnitudes, at the cost of one documented corner (a row whose
//! every unmasked score is itself exactly `f32::MIN` softmaxes to
//! uniform; no finite floor can close it).
//!
//! `layer_norm`'s mean (an add-only chain) and variance (one explicit
//! `fma` request per term, both doors) are bit-exact accumulations;
//! only the tails carry the seam — including at epsilon scale (the
//! `1/sqrt` of `var + eps` with `eps` down to 1e-12 measures <= 2 ulp,
//! probed directly on that domain). `softmax` has no cancellation in
//! `x - m` (differences are large) and stays on the ulp ruler:
//! measured 48 ulp worst over full-domain sweeps (the exp seam at its
//! worst compounds with the division tail and the sum's own seam),
//! bound 64. The
//! [`EquivalenceClass`](crate::op::EquivalenceClass) on each op
//! declares which ruler its tests use.
//!
//! # Architecture-precision ops — the second GPU equivalence seam
//!
//! On this stack (RTX 5080, Vulkan via naga) two f32 operations are NOT
//! correctly rounded where the CPU's are:
//!
//! - **division** — finite quotients can round one ulp off the
//!   correctly-rounded result (`1e10 / 7` observed);
//! - **`sqrt`** — up to two ulp off (RTX 5080, observed).
//!
//! The GEMMs end in no tail op — their outputs compare bit-exact
//! (empirically, for the tested fixtures, on stacks that pass the
//! `fma` probe). Affected results: `masked_mean` (ends in `weighted / weight`),
//! `rowwise_l2_norm` (ends in `sqrt`), and the FINITE results of
//! `BroadcastDiv`/elementwise `div` (divisions whose exact quotient is
//! representable still land bit-exact; others may round one ulp off).
//! Their oracles assert ulp-distance bounds — **the bounds are what
//! this stack exhibits, not a portable guarantee**: on another
//! backend the same tests run and report that stack's bound (or
//! bit-equality). **Dispatch-to-dispatch determinism is unconditional**
//! (the same approximation replays identically). Additionally, **NaN
//! payloads are platform-defined**: GPU `0/0` emits `0x7FFFFFFF` where
//! the CPU emits the canonical quiet NaN — NaN results compare by
//! class, never by bits. Everything else (add/mul, broadcast mapping,
//! gather, transpose, `sum`, `max`, and the reduction accumulations)
//! is bit-exact against the CPU oracle on the normal range for the
//! tested fixtures — empirical fact on this stack (which passes the
//! `fma` semantics probe), not spec promise.
//!
//! # Subnormal policy (FTZ/DAZ) — the first GPU equivalence seam
//!
//! [`DeterminismClass::BitExact`](crate::op::DeterminismClass::BitExact)
//! means two things here, and the split is load-bearing:
//!
//! 1. **Dispatch-to-dispatch**: identical inputs produce identical bits —
//!    unconditionally true (the flush behaviour below is itself
//!    deterministic).
//! 2. **GPU vs the CPU oracle**: bit-equal **on the normal range**.
//!    Subnormals do not survive GPU arithmetic: Vulkan and Metal permit
//!    flush-to-zero and denormals-are-zero, WGSL exposes no way to
//!    disable them, and the hardware exercises both — arithmetic
//!    flushes subnormal inputs AND results to a **sign-preserving zero**,
//!    and comparisons read subnormals as zero (so `relu` of a positive
//!    subnormal yields `+0.0`, not the value).
//!
//! The equivalence tests pin both halves: normal-range fixtures require
//! oracle bit-equality; subnormal probes pin the flush rule itself.
//! Katakuri's `TrustPolicy` keeps subnormal weights (finite and legal) —
//! consumers moving such weights to GPU execution accept the flush; the
//! seam is this policy, stated once, here.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use borsalino::{ComputePipeline, GpuBackend, GpuBuffer, GpuBufferView};

pub mod kernels;
pub mod typed;
pub mod weights;

use crate::error::TensorError;
use crate::op::TensorOp;
use crate::ops::l0::Gather;

/// WGSL source and entry point for a contracted op's kernel.
pub trait GpuKernel: TensorOp {
    /// The kernel source (see [`crate::gpu::kernels`]).
    const SOURCE: &'static str;
    /// The kernel entry-point function name.
    const ENTRY: &'static str;
    /// Op-params carried in a trailing `u32` buffer (shape data the
    /// kernel cannot recover from binding lengths). Empty = none.
    fn params(input_shapes: &[&crate::layout::Shape]) -> Result<Vec<u32>, TensorError>;
}

/// A GPU executor for the tensor op set over any Borsalino backend.
pub struct TensorGpu<B: GpuBackend> {
    backend: B,
    /// Compile-once cache behind interior mutability (T2d-2): the
    /// typed API shares one executor behind an `Arc`, so pipeline
    /// compilation cannot require `&mut`.
    pipelines: RefCell<HashMap<&'static str, ComputePipeline>>,
    /// Broadcast variants, keyed by the same op names (T2b), same
    /// interior mutability.
    broadcast_pipelines: RefCell<HashMap<&'static str, ComputePipeline>>,
}

impl<B: GpuBackend> TensorGpu<B> {
    /// Wrap a backend (the caller owns backend selection and strategy).
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            pipelines: RefCell::new(HashMap::new()),
            broadcast_pipelines: RefCell::new(HashMap::new()),
        }
    }

    /// Move this executor into an [`Arc`] — the shared form the typed
    /// API (T2d-2) builds on: [`GpuTensor`](crate::gpu::typed::GpuTensor)
    /// owns an `Arc<TensorGpu>` so every tensor it produces can dispatch
    /// through the same pipeline cache.
    pub fn into_shared(self) -> Arc<Self> {
        Arc::new(self)
    }

    /// Borrow the underlying backend (for Borsalino-native verification
    /// drivers — determinism sweeps, numerical checks).
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The compiled-pipeline names (test observability). The cache is
    /// interior-mutable since T2d-2, so the map itself cannot be
    /// borrowed out; the names answer the observable question ("was
    /// this op compiled?").
    pub fn pipeline_names(&self) -> Vec<&'static str> {
        self.pipelines.borrow().keys().copied().collect()
    }

    /// The broadcast-pipeline names (test observability, T2b paths).
    pub fn broadcast_pipeline_names(&self) -> Vec<&'static str> {
        self.broadcast_pipelines.borrow().keys().copied().collect()
    }

    /// Disjoint field borrows: `backend` is shared, `pipelines` is
    /// mutable — one method, no clone needed.
    fn ensure_pipeline<K: GpuKernel>(
        backend: &B,
        pipelines: &mut HashMap<&'static str, ComputePipeline>,
    ) -> Result<(), TensorError> {
        if !pipelines.contains_key(K::NAME) {
            let compiled =
                backend
                    .compile(K::ENTRY, K::SOURCE)
                    .map_err(|e| TensorError::GpuDispatch {
                        op: K::NAME,
                        message: format!("compile: {e}"),
                    })?;
            pipelines.insert(K::NAME, compiled);
        }
        Ok(())
    }

    /// Compile-once cache for broadcast kernels (mirrors
    /// [`Self::ensure_pipeline`], keyed by the same op name in a
    /// separate map).
    fn ensure_broadcast_pipeline<K: BroadcastKernel>(
        backend: &B,
        pipelines: &mut HashMap<&'static str, ComputePipeline>,
    ) -> Result<(), TensorError> {
        if !pipelines.contains_key(K::NAME) {
            let compiled = backend
                .compile(K::BROADCAST_ENTRY, K::BROADCAST_SOURCE)
                .map_err(gpu_err::<K>)?;
            pipelines.insert(K::NAME, compiled);
        }
        Ok(())
    }

    /// Execute a unary op over flat f32 operands: binds `input` then the
    /// `output` buffer, dispatches, reads the output back.
    ///
    /// The contract gate runs first (r1): shapes through the op's rule,
    /// slice lengths against shapes, output length against the inferred
    /// shape — before any buffer exists.
    pub fn execute_unary<K: GpuKernel>(
        &self,
        input: &[f32],
        output_len: usize,
        input_shapes: &[&crate::layout::Shape],
    ) -> Result<Vec<f32>, TensorError> {
        // Entry arity (r3 P1): the gate checks shapes-vs-INPUTS, but
        // `execute_unary::<Add>` with BOTH shapes passed it — the zip of
        // layouts with a one-element lens slice silently dropped the
        // missing operand's span check and reached compilation. Each
        // entry serves exactly its own arity.
        if K::INPUTS.len() != 1 {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "execute_unary serves 1-input ops; {} takes {} — use the matching entry",
                    K::NAME,
                    K::INPUTS.len()
                ),
            });
        }
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(input_shapes, &[input.len()], output_len)?;
        require_elementwise::<K>(input_shapes, &out_shape)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let in_buf = self
            .backend
            .create_buffer(input)
            .map_err(|e| gpu_err::<K>(e))?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(|e| gpu_err::<K>(e))?;
        let params = K::params(input_shapes)?;
        let params_buf = if params.is_empty() {
            None
        } else {
            Some(
                self.backend
                    .create_buffer(&params)
                    .map_err(|e| gpu_err::<K>(e))?,
            )
        };

        let mut buffers: Vec<&GpuBuffer> = vec![&in_buf, &out_buf];
        if let Some(pb) = params_buf.as_ref() {
            buffers.push(pb);
        }

        let workgroups = workgroup_count(output_len);
        self.backend
            .dispatch(pipeline, &buffers, workgroups)
            .map_err(|e| gpu_err::<K>(e))?;
        let result: Vec<f32> = self
            .backend
            .read_buffer(&out_buf)
            .map_err(|e| gpu_err::<K>(e))?;
        Ok(result)
    }

    /// Execute a binary op over flat f32 operands (same-shape class):
    /// binds lhs, rhs, then the output buffer.
    pub fn execute_binary<K: GpuKernel + BroadcastKernel>(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        output_len: usize,
        input_shapes: &[&crate::layout::Shape],
    ) -> Result<Vec<f32>, TensorError> {
        if K::INPUTS.len() != 2 {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "execute_binary serves 2-input ops; {} takes {} — use the matching entry",
                    K::NAME,
                    K::INPUTS.len()
                ),
            });
        }
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(input_shapes, &[lhs.len(), rhs.len()], output_len)?;
        // T2b: unequal counts now EXECUTE for Broadcast-rule ops —
        // stride-mapped in the kernel, never a materialized expansion.
        // Equal counts keep the plain elementwise pipeline (no params
        // buffer, no per-element de-linearization).
        let broadcast = input_shapes
            .iter()
            .any(|shape| shape.element_count() != out_shape.element_count());
        if broadcast && K::SHAPE_RULE != crate::op::ShapeRule::Broadcast {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "op's rule is {:?}; unequal shapes are not broadcast for it",
                    K::SHAPE_RULE
                ),
            });
        }
        // Params first (pipeline references cannot escape a RefCell
        // borrow guard, so ensure + dispatch run inside per-branch
        // scopes below).
        let params = if broadcast {
            broadcast_params(input_shapes, &out_shape)?
        } else {
            K::params(input_shapes)?
        };
        let lhs_buf = self
            .backend
            .create_buffer(lhs)
            .map_err(|e| gpu_err::<K>(e))?;
        let rhs_buf = self
            .backend
            .create_buffer(rhs)
            .map_err(|e| gpu_err::<K>(e))?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(|e| gpu_err::<K>(e))?;
        let params_buf = if params.is_empty() {
            None
        } else {
            Some(
                self.backend
                    .create_buffer(&params)
                    .map_err(|e| gpu_err::<K>(e))?,
            )
        };
        let mut buffers: Vec<&GpuBuffer> = vec![&lhs_buf, &rhs_buf, &out_buf];
        if let Some(pb) = params_buf.as_ref() {
            buffers.push(pb);
        }
        if broadcast {
            Self::ensure_broadcast_pipeline::<K>(
                &self.backend,
                &mut self.broadcast_pipelines.borrow_mut(),
            )?;
            let cache = self.broadcast_pipelines.borrow();
            let pipeline = cache.get(K::NAME).expect("just ensured");
            self.backend
                .dispatch(pipeline, &buffers, workgroup_count(output_len))
                .map_err(|e| gpu_err::<K>(e))?;
        } else {
            Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
            let cache = self.pipelines.borrow();
            let pipeline = cache.get(K::NAME).expect("just ensured");
            self.backend
                .dispatch(pipeline, &buffers, workgroup_count(output_len))
                .map_err(|e| gpu_err::<K>(e))?;
        }
        let result: Vec<f32> = self
            .backend
            .read_buffer(&out_buf)
            .map_err(|e| gpu_err::<K>(e))?;
        Ok(result)
    }

    /// The typed door's dispatch core (T2d-2): NONEMPTY operand views
    /// in port order, a freshly allocated whole output buffer, the
    /// op-params buffer trailing — bound through
    /// [`GpuBackend::dispatch_v_ex`]. Returns the output buffer
    /// (unread); the caller wraps or reads it. Empty-operand contracts
    /// are settled by the callers before this runs (zero-length
    /// bindings are invalid).
    pub(super) fn dispatch_typed<K: GpuKernel>(
        &self,
        operand_views: &[GpuBufferView<'_>],
        output_len: usize,
        params: &[u32],
        workgroups: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<GpuBuffer, TensorError> {
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(gpu_err::<K>)?;
        let params_buf = if params.is_empty() {
            None
        } else {
            Some(self.backend.create_buffer(params).map_err(gpu_err::<K>)?)
        };
        let mut views: Vec<GpuBufferView<'_>> = Vec::with_capacity(operand_views.len() + 2);
        views.extend_from_slice(operand_views);
        views.push(out_buf.whole_view().map_err(gpu_err::<K>)?);
        if let Some(pb) = params_buf.as_ref() {
            views.push(pb.whole_view().map_err(gpu_err::<K>)?);
        }
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        self.backend
            .dispatch_v_ex(pipeline, &views, workgroups, threads_per_group)
            .map_err(gpu_err::<K>)?;
        Ok(out_buf)
    }

    /// The broadcast form of [`Self::dispatch_typed`] (equal shapes
    /// take the elementwise core; this one binds the broadcast kernel
    /// and its stride params). 256-thread workgroups, as the harness
    /// broadcast path uses.
    pub(super) fn dispatch_typed_broadcast<K: BroadcastKernel>(
        &self,
        operand_views: &[GpuBufferView<'_>],
        output_len: usize,
        params: &[u32],
    ) -> Result<GpuBuffer, TensorError> {
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(gpu_err::<K>)?;
        let params_buf = if params.is_empty() {
            None
        } else {
            Some(self.backend.create_buffer(params).map_err(gpu_err::<K>)?)
        };
        let mut views: Vec<GpuBufferView<'_>> = Vec::with_capacity(operand_views.len() + 2);
        views.extend_from_slice(operand_views);
        views.push(out_buf.whole_view().map_err(gpu_err::<K>)?);
        if let Some(pb) = params_buf.as_ref() {
            views.push(pb.whole_view().map_err(gpu_err::<K>)?);
        }
        Self::ensure_broadcast_pipeline::<K>(
            &self.backend,
            &mut self.broadcast_pipelines.borrow_mut(),
        )?;
        let cache = self.broadcast_pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        self.backend
            .dispatch_v_ex(pipeline, &views, workgroup_count(output_len), (256, 1, 1))
            .map_err(gpu_err::<K>)?;
        Ok(out_buf)
    }
}

/// Broadcast execution (T2b): ops whose `ShapeRule` is `Broadcast`
/// execute unequal-shape operands through a stride-mapped kernel instead
/// of materializing an expanded operand. One trait per op because the
/// broadcast source is distinct from the same-shape [`GpuKernel`]
/// source (both stay live: equal shapes take the elementwise pipeline).
pub trait BroadcastKernel: crate::op::TensorOp {
    /// The broadcast WGSL source for this op.
    const BROADCAST_SOURCE: &'static str;
    /// The broadcast shader's entry point — distinct from `NAME` (the
    /// compiled entry is `broadcast_<op>`; compiling by op name looks up
    /// an entry point the source does not contain and the driver
    /// rejects the module).
    const BROADCAST_ENTRY: &'static str;
}

impl BroadcastKernel for crate::ops::l0::Add {
    const BROADCAST_SOURCE: &'static str = kernels::BROADCAST_ADD;
    const BROADCAST_ENTRY: &'static str = "broadcast_add";
}

impl BroadcastKernel for crate::ops::l0::Mul {
    const BROADCAST_SOURCE: &'static str = kernels::BROADCAST_MUL;
    const BROADCAST_ENTRY: &'static str = "broadcast_mul";
}

impl BroadcastKernel for crate::ops::l0::BroadcastDiv {
    const BROADCAST_SOURCE: &'static str = kernels::BROADCAST_DIV;
    const BROADCAST_ENTRY: &'static str = "broadcast_div";
}

impl BroadcastKernel for crate::ops::l3::AttentionMask {
    const BROADCAST_SOURCE: &'static str = kernels::BROADCAST_ATTENTION_MASK;
    const BROADCAST_ENTRY: &'static str = "broadcast_attention_mask";
}

impl GpuKernel for crate::ops::l0::BroadcastDiv {
    const SOURCE: &'static str = kernels::DIV;
    const ENTRY: &'static str = "div";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

/// Host-side broadcast params (T2b): `[rank, out_dims..., lhs_strides...,
/// rhs_strides...]` as `u32`s. Strides are stride-0 on broadcast axes —
/// the same mapping the CPU reference's `broadcast_strides` computes, so
/// both sides walk identical element pairs.
fn broadcast_params(input_shapes: &[&Shape], out_shape: &Shape) -> Result<Vec<u32>, TensorError> {
    let rank = out_shape.rank();
    let mut params = Vec::with_capacity(1 + 3 * rank);
    params.push(rank as u32);
    params.extend(out_shape.dims().iter().copied());
    for shape in input_shapes {
        let strides = crate::cpu::l0::broadcast_strides(shape, rank);
        params.extend(strides.iter().map(|&s| s as u32));
    }
    Ok(params)
}

/// Zero-aware checked u32 stride product: zero when either factor is
/// zero (the stride is then unused — the executor's empty-output early
/// return fires); overflow REJECTS rather than silently producing a
/// wrong stride (the entry path cannot reach this — the gate bounds
/// the spans — but the method is public with no documented
/// precondition).
fn stride_product(op: &'static str, a: u32, b: u32) -> Result<u32, TensorError> {
    if a == 0 || b == 0 {
        return Ok(0);
    }
    a.checked_mul(b).ok_or(TensorError::GpuDispatch {
        op,
        message: format!("stride product {a}x{b} overflows u32"),
    })
}

/// Zero-aware checked output-count product (r1 #75 P1): a single zero
/// dimension makes the output empty regardless of the others —
/// `[MAX,MAX,MAX,0]` must reach the empty-output early return, not
/// overflow u64 computing `MAX^3` first. All-nonzero products that
/// exceed u64 reject (the gate would reject them as > u32::MAX anyway).
fn dim_product(dims: &[u32]) -> Result<u64, TensorError> {
    // Scan for a zero FIRST: any zero dimension makes the output empty
    // regardless of the others — [MAX,MAX,MAX,0] must reach the
    // empty-output early return, not overflow computing MAX^3 before
    // meeting the zero.
    if dims.contains(&0) {
        return Ok(0);
    }
    let mut product: u64 = 1;
    for &dim in dims {
        if dim == 0 {
            return Ok(0);
        }
        product = product
            .checked_mul(u64::from(dim))
            .ok_or_else(|| TensorError::GpuDispatch {
                op: "output count",
                message: "output element count overflows u64".to_string(),
            })?;
    }
    Ok(product)
}

fn gpu_err<K: TensorOp>(e: borsalino::GpuError) -> TensorError {
    TensorError::GpuDispatch {
        op: K::NAME,
        message: e.to_string(),
    }
}

/// The generic f32 entry points refuse mixed-dtype ops (r2 P1): u32
/// and f32 are both 4 bytes, so byte-length checks cannot tell a
/// `[u32]`-shaped port fed an `&[f32]` slice apart — and that path
/// would bypass `execute_gather`'s index validation into Unchecked
/// reads. Mixed-dtype ops take dedicated entries.
fn require_f32_ports<K: TensorOp>() -> Result<(), TensorError> {
    for (port, input) in K::INPUTS.iter().enumerate() {
        if input.dtype != crate::dtype::Dtype::F32 {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "port {port} takes {:?}; this entry point is f32-only (use a dedicated entry)",
                    input.dtype
                ),
            });
        }
    }
    Ok(())
}

/// The executor's contract gate (review r1 P1): shapes must satisfy the
/// op's rule, operand slices must match their shapes' element counts,
/// and `output_len` must equal the inferred output — BEFORE any buffer
/// is created or dispatched. Kernels compile with `Unchecked` buffer
/// bounds, so a short operand against a declared shape would otherwise
/// be an unchecked GPU read.
///
/// Also rejects output counts the 1-D dispatch grid cannot cover
/// (r1 P2: `ceil(n/256)` saturates `u32` above `u32::MAX` elements and
/// would silently omit the tail).
fn gate<K: TensorOp>(
    input_shapes: &[&Shape],
    input_lens: &[usize],
    output_len: usize,
) -> Result<Shape, TensorError> {
    use crate::exec::{check_output, check_span, validate};

    // Arity first (r2 P1): a caller passing MORE shapes than the op has
    // ports would index `K::INPUTS` out of bounds; fewer shapes means a
    // port silently defaults to layout[0]'s dtype downstream.
    if input_shapes.len() != K::INPUTS.len() {
        return Err(TensorError::GpuDispatch {
            op: K::NAME,
            message: format!(
                "executor arity mismatch: op takes {} inputs, {} shapes given",
                K::INPUTS.len(),
                input_shapes.len()
            ),
        });
    }

    let layouts: Vec<crate::layout::TensorLayout> = input_shapes
        .iter()
        .enumerate()
        .map(|(port, shape)| {
            crate::layout::TensorLayout::row_major(K::INPUTS[port].dtype, (*shape).clone())
        })
        .collect::<Result<_, _>>()?;
    let layout_refs: Vec<&crate::layout::TensorLayout> = layouts.iter().collect();
    let out_shape = validate::<K>(&layout_refs)?;
    for (port, (layout, len)) in layouts.iter().zip(input_lens).enumerate() {
        check_span::<K>(port, layout, *len)?;
    }
    check_output::<K>(&out_shape, output_len)?;
    if output_len > u32::MAX as usize {
        return Err(TensorError::GpuDispatch {
            op: K::NAME,
            message: format!(
                "output count {output_len} exceeds the 1-D dispatch limit (u32::MAX elements)"
            ),
        });
    }
    Ok(out_shape)
}

/// Elementwise entries additionally require same-shape operands (r2 P1):
/// an op's rule may infer a larger output from broadcast dims — the CPU
/// reference expands; these kernels read elementwise and would need
/// Unchecked OOB reads to satisfy that. Broadcast execution is T2b;
/// reject rather than read past a short operand. (Gather is exempt:
/// its indices operand is `[N]` while the output is `[N, D]` by
/// design.)
fn require_elementwise<K: TensorOp>(
    input_shapes: &[&Shape],
    out_shape: &Shape,
) -> Result<(), TensorError> {
    for shape in input_shapes {
        if shape.element_count() != out_shape.element_count() {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "broadcasting is not yet supported by the GPU executor (input {:?} vs output {:?}); T2b",
                    shape, out_shape
                ),
            });
        }
    }
    Ok(())
}

/// 1-D dispatch grid for `n` elements at 256 threads per group.
impl<B: GpuBackend> TensorGpu<B> {
    /// Execute `gather`: `[V, D]` table + `[N]` u32 indices → `[N, D]`.
    ///
    /// Mirrors the CPU reference's contract exactly: the whole index
    /// list is validated BEFORE dispatch — an out-of-range index
    /// rejects with [`TensorError::IndexOutOfRange`] instead of the
    /// kernel's defensive clamp ever mattering (review r1: gather
    /// lacked executor integration; the kernel clamp is the last line,
    /// not the contract).
    pub fn execute_gather(
        &self,
        table: &[f32],
        indices: &[u32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        gate::<Gather>(input_shapes, &[table.len(), indices.len()], output_len)?;
        // Index validation (the CPU gate, host-side).
        let rows = input_shapes[0].dims()[0];
        for (position, &index) in indices.iter().enumerate() {
            if index >= rows {
                return Err(TensorError::IndexOutOfRange {
                    op: <Gather as TensorOp>::NAME,
                    position: position as u64,
                    index,
                    rows,
                });
            }
        }
        Self::ensure_pipeline::<Gather>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(Gather::NAME).expect("just ensured");
        let table_buf = self
            .backend
            .create_buffer(table)
            .map_err(gpu_err::<Gather>)?;
        let index_buf = self
            .backend
            .create_buffer(indices)
            .map_err(gpu_err::<Gather>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(gpu_err::<Gather>)?;
        let buffers: Vec<&GpuBuffer> = vec![&table_buf, &index_buf, &out_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(output_len))
            .map_err(gpu_err::<Gather>)?;
        let result: Vec<f32> = self
            .backend
            .read_buffer(&out_buf)
            .map_err(gpu_err::<Gather>)?;
        Ok(result)
    }

    /// Execute `sum` (T2b): full reduction to a scalar. The kernel runs
    /// one sequential left-to-right accumulation — the CPU reference's
    /// exact parenthesization (an empty input sums to `0.0`, matching
    /// the CPU loop).
    pub fn execute_sum(&self, input: &[f32], shape: &Shape) -> Result<Vec<f32>, TensorError> {
        self.full_reduction::<crate::ops::l1::Sum>(input, &[shape])
    }

    /// Execute `max` (T2b): full reduction to a scalar, strictly-`>`
    /// with earliest-wins ties. An EMPTY input rejects with
    /// [`TensorError::EmptyReduction`] before dispatch — the CPU gate.
    pub fn execute_max(&self, input: &[f32], shape: &Shape) -> Result<Vec<f32>, TensorError> {
        if input.is_empty() {
            return Err(TensorError::EmptyReduction {
                op: crate::ops::l1::Max::NAME,
            });
        }
        self.full_reduction::<crate::ops::l1::Max>(input, &[shape])
    }

    /// Shared full-reduction dispatch: gate, one-invocation dispatch,
    /// scalar readback.
    fn full_reduction<K: GpuKernel>(
        &self,
        input: &[f32],
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        require_f32_ports::<K>()?;
        gate::<K>(input_shapes, &[input.len()], 1)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let in_buf = self.backend.create_buffer(input).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(1)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&in_buf, &out_buf];
        // One sequential invocation: the parenthesization IS the
        // contract (FixedOrderReduction).
        self.backend
            .dispatch(pipeline, &buffers, (1, 1, 1))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `rowwise_l2_norm` (T2b): `[R, C] -> [R]`, one invocation
    /// per row, sequential accumulation within the row. A zero-row input
    /// (`[0, C]`) writes nothing — empty result, no dispatch.
    pub fn execute_rowwise_l2_norm(
        &self,
        input: &[f32],
        shape: &Shape,
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l1::RowwiseL2Norm;
        require_f32_ports::<K>()?;
        // Rank guard BEFORE indexing (r1 P1): a rank-0 shape would panic
        // at dims()[0] before the gate's validate could reject it.
        if shape.rank() != 2 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 2",
                got: shape.rank(),
            });
        }
        let out_shape = gate::<K>(&[shape], &[input.len()], shape.dims()[0] as usize)?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let params = K::params(&[shape])?;
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let in_buf = self.backend.create_buffer(input).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(out_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&in_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(out_len))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `masked_mean` (T2b): `[B,S,D] + [B,S] -> [B,D]`, one
    /// invocation per `(batch, column)` pair, both accumulation loops
    /// strictly left-to-right over the token axis. A zero-width output
    /// writes nothing — empty result, no dispatch (the CPU gate).
    pub fn execute_masked_mean(
        &self,
        values: &[f32],
        mask: &[f32],
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l1::MaskedMean;
        require_f32_ports::<K>()?;
        // Arity + rank guards BEFORE indexing (r1 P1): empty shape lists
        // and short-rank shapes panicked at dims() before the gate could
        // reject them; the B*D product is widened so it cannot overflow
        // u32 before the gate compares it against the inferred count.
        if input_shapes.len() != K::INPUTS.len() {
            return Err(TensorError::GpuDispatch {
                op: K::NAME,
                message: format!(
                    "executor arity mismatch: op takes {} inputs, {} shapes given",
                    K::INPUTS.len(),
                    input_shapes.len()
                ),
            });
        }
        if input_shapes[0].rank() != 3 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 3",
                got: input_shapes[0].rank(),
            });
        }
        let out_shape = gate::<K>(
            input_shapes,
            &[values.len(), mask.len()],
            (u64::from(input_shapes[0].dims()[0]) * u64::from(input_shapes[0].dims()[2])) as usize,
        )?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let params = K::params(input_shapes)?;
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let values_buf = self.backend.create_buffer(values).map_err(gpu_err::<K>)?;
        let mask_buf = self.backend.create_buffer(mask).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(out_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&values_buf, &mask_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(out_len))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `attention_mask` (T3b) — `select(MASK_NEG, score,
    /// mask != 0.0)`, broadcast-compatible (in the attention
    /// composition: scores `[B,H,S,S]` against the `[B,1,1,S]` mask
    /// re-view). Exact — no seam. The mask entry is truthy; the
    /// `{0.0, 1.0}` restriction is attention's contract.
    pub fn execute_attention_mask(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        self.execute_binary::<crate::ops::l3::AttentionMask>(lhs, rhs, output_len, input_shapes)
    }

    /// Execute the FUSED `attention` (T3c) — one invocation per
    /// `(b,h,i)` row, serial within the row, no `[B,H,S,S]`
    /// intermediate ever materialized (see the kernel docs). The
    /// arithmetic mirrors the composed path step-for-step, so the
    /// two are bit-exact against each other and share the same
    /// cross-door seam set (the softmax `exp` only). Same contract,
    /// same gate: Q/K/V `[B,H,S,D]` + mask `[B,S]`.
    pub fn execute_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        mask: &[f32],
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l3::Attention;
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(
            input_shapes,
            &[q.len(), k.len(), v.len(), mask.len()],
            q.len(),
        )?;
        validate_attention_mask(K::NAME, mask)?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let dims = input_shapes[0].dims();
        let (b, h, s) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        let rows = b
            .checked_mul(h)
            .and_then(|x| x.checked_mul(s))
            .ok_or_else(|| TensorError::GpuDispatch {
                op: K::NAME,
                message: "row count overflows usize".to_string(),
            })?;
        let params = attention_params(input_shapes)?;
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let q_buf = self.backend.create_buffer(q).map_err(gpu_err::<K>)?;
        let k_buf = self.backend.create_buffer(k).map_err(gpu_err::<K>)?;
        let v_buf = self.backend.create_buffer(v).map_err(gpu_err::<K>)?;
        let m_buf = self.backend.create_buffer(mask).map_err(gpu_err::<K>)?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(out_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&q_buf, &k_buf, &v_buf, &m_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(rows))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `tanh` (T3a) — elementwise, the transcendental
    /// equivalence class (measured ulp bound, see the module docs).
    pub fn execute_tanh(
        &self,
        input: &[f32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        self.execute_unary::<crate::ops::l3::Tanh>(input, output_len, input_shapes)
    }

    /// Execute `gelu_tanh` (T3a) — elementwise, the candle
    /// `GeluApproximate` chain, transcendental equivalence class.
    pub fn execute_gelu_tanh(
        &self,
        input: &[f32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        self.execute_unary::<crate::ops::l3::GeluTanh>(input, output_len, input_shapes)
    }

    /// Execute `softmax` (T3a): `[..., D] -> [..., D]`, max-subtracted
    /// over each trailing-axis row. One invocation per leading row,
    /// serial within the row. A zero trailing axis rejects (the shape
    /// rule); an empty input (zero elements) writes nothing.
    pub fn execute_softmax(
        &self,
        input: &[f32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l3::Softmax;
        require_f32_ports::<K>()?;
        if input_shapes.len() != 1 {
            return Err(TensorError::ArityMismatch {
                op: K::NAME,
                expected: 1,
                got: input_shapes.len(),
            });
        }
        if input_shapes[0].rank() < 1 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 1 or more",
                got: input_shapes[0].rank(),
            });
        }
        let out_shape = gate::<K>(input_shapes, &[input.len()], output_len)?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let d = *input_shapes[0].dims().last().expect("rank >= 1 checked") as usize;
        let rows = input.len() / d;
        let params = vec![d as u32];
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let in_buf = self.backend.create_buffer(input).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&in_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(rows))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `layer_norm` (T3a): `[..., D] + [D] weight + [D] bias`
    /// with runtime `eps` (a model property; carried to the kernel as
    /// `f32::to_bits` in the trailing u32 params). One invocation per
    /// leading row. A zero trailing axis rejects (the shape rule); an
    /// empty values input writes nothing.
    pub fn execute_layer_norm(
        &self,
        values: &[f32],
        weight: &[f32],
        bias: &[f32],
        input_shapes: &[&Shape],
        eps: f32,
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l3::LayerNorm;
        require_f32_ports::<K>()?;
        let out_shape = gate::<K>(
            input_shapes,
            &[values.len(), weight.len(), bias.len()],
            values.len(),
        )?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let d = *input_shapes[0]
            .dims()
            .last()
            .expect("shape rule guarantees rank >= 1") as usize;
        let rows = values.len() / d;
        // The eps bits ride the params buffer (the kernel bitcasts).
        let params: Vec<u32> = vec![d as u32, eps.to_bits()];
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let val_buf = self.backend.create_buffer(values).map_err(gpu_err::<K>)?;
        let w_buf = self.backend.create_buffer(weight).map_err(gpu_err::<K>)?;
        let b_buf = self.backend.create_buffer(bias).map_err(gpu_err::<K>)?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(out_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&val_buf, &w_buf, &b_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(rows))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `transpose_last2` (T3a): `[..., S, D] -> [..., D, S]`,
    /// one invocation per output element — a pure permutation,
    /// bit-exact cross-door. An empty input writes nothing.
    pub fn execute_transpose_last2(
        &self,
        input: &[f32],
        output_len: usize,
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l3::TransposeLast2;
        require_f32_ports::<K>()?;
        if input_shapes.len() != 1 {
            return Err(TensorError::ArityMismatch {
                op: K::NAME,
                expected: 1,
                got: input_shapes.len(),
            });
        }
        if input_shapes[0].rank() < 2 {
            return Err(TensorError::RankMismatch {
                op: K::NAME,
                port: 0,
                expected: "rank 2 or more",
                got: input_shapes[0].rank(),
            });
        }
        let out_shape = gate::<K>(input_shapes, &[input.len()], output_len)?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        let dims = input_shapes[0].dims();
        let n = dims.len();
        let s = dims[n - 2];
        let d = dims[n - 1];
        let params = vec![s, d];
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let in_buf = self.backend.create_buffer(input).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(output_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&in_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(output_len))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }

    /// Execute `matmul` (T2c): `[M,K] x [K,N] -> `[M,N]`. One invocation
    /// per output element, K contraction ascending, one `fma` request
    /// per term — the CPU reference's accumulation order and term
    /// granularity. An empty output (`M` or `N` zero) writes nothing;
    /// `K` zero produces an all-zero output (an empty contraction
    /// accumulates to `0.0`, matching the CPU loop).
    pub fn execute_matmul(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l2::MatMul;
        // Guards BEFORE indexing (#74 r1's lesson, applied from the
        // start): presence + rank on both ports, then a u64-widened
        // output count.
        for (port, expected) in [(0usize, 2usize), (1, 2)] {
            let Some(shape) = input_shapes.get(port) else {
                return Err(TensorError::GpuDispatch {
                    op: K::NAME,
                    message: format!("missing input shape for port {port}"),
                });
            };
            if shape.rank() != expected {
                return Err(TensorError::RankMismatch {
                    op: K::NAME,
                    port,
                    expected: "rank 2",
                    got: shape.rank(),
                });
            }
        }
        let m = input_shapes[0].dims()[0];
        let n = input_shapes[1].dims()[1];
        let out_shape = gate::<K>(
            input_shapes,
            &[lhs.len(), rhs.len()],
            (u64::from(m) * u64::from(n)) as usize,
        )?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        self.gemm_dispatch::<K>(lhs, rhs, input_shapes, &out_shape)
    }

    /// Execute `batched_matmul` (T2c): `[B,H,S,D] x [B,H,D,T] ->
    /// `[B,H,S,T]`. One invocation per output element, per-slice
    /// independent GEMM (the batch/head walk adds no accumulation), K
    /// ascending, one `fma` request per term. Empty `B`, `H`, `S` or
    /// `T` writes nothing; zero `D` produces all zeros.
    pub fn execute_batched_matmul(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        input_shapes: &[&Shape],
    ) -> Result<Vec<f32>, TensorError> {
        type K = crate::ops::l2::BatchedMatMul;
        for (port, expected) in [(0usize, 4usize), (1, 4)] {
            let Some(shape) = input_shapes.get(port) else {
                return Err(TensorError::GpuDispatch {
                    op: K::NAME,
                    message: format!("missing input shape for port {port}"),
                });
            };
            if shape.rank() != expected {
                return Err(TensorError::RankMismatch {
                    op: K::NAME,
                    port,
                    expected: "rank 4",
                    got: shape.rank(),
                });
            }
        }
        let b = input_shapes[0].dims()[0];
        let h = input_shapes[0].dims()[1];
        let s = input_shapes[0].dims()[2];
        let t = input_shapes[1].dims()[3];
        let out_shape = gate::<K>(
            input_shapes,
            &[lhs.len(), rhs.len()],
            dim_product(&[b, h, s, t])? as usize,
        )?;
        if out_shape.element_count() == 0 {
            return Ok(Vec::new());
        }
        self.gemm_dispatch::<K>(lhs, rhs, input_shapes, &out_shape)
    }

    /// Shared GEMM dispatch: params buffer, one dispatch over the flat
    /// output count, readback.
    fn gemm_dispatch<K: GpuKernel>(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        input_shapes: &[&Shape],
        out_shape: &Shape,
    ) -> Result<Vec<f32>, TensorError> {
        require_f32_ports::<K>()?;
        let params = K::params(input_shapes)?;
        let params_buf = self.backend.create_buffer(&params).map_err(gpu_err::<K>)?;
        let out_len = usize::try_from(out_shape.element_count()).expect("gate caps at u32::MAX");
        Self::ensure_pipeline::<K>(&self.backend, &mut self.pipelines.borrow_mut())?;
        let cache = self.pipelines.borrow();
        let pipeline = cache.get(K::NAME).expect("just ensured");
        let lhs_buf = self.backend.create_buffer(lhs).map_err(gpu_err::<K>)?;
        let rhs_buf = self.backend.create_buffer(rhs).map_err(gpu_err::<K>)?;
        let out_buf = self
            .backend
            .create_buffer_uninit::<f32>(out_len)
            .map_err(gpu_err::<K>)?;
        let buffers: Vec<&GpuBuffer> = vec![&lhs_buf, &rhs_buf, &out_buf, &params_buf];
        self.backend
            .dispatch(pipeline, &buffers, workgroup_count(out_len))
            .map_err(gpu_err::<K>)?;
        let result: Vec<f32> = self.backend.read_buffer(&out_buf).map_err(gpu_err::<K>)?;
        Ok(result)
    }
}

fn workgroup_count(n: usize) -> (u32, u32, u32) {
    let n = u32::try_from(n).unwrap_or(u32::MAX);
    (n.div_ceil(256), 1, 1)
}

// ── GpuKernel implementations for the T2a op set ─────────────────────

use crate::layout::Shape;

impl GpuKernel for crate::ops::l3::Relu {
    const SOURCE: &'static str = kernels::RELU;
    const ENTRY: &'static str = "relu";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l3::AttentionMask {
    const SOURCE: &'static str = kernels::ATTENTION_MASK;
    const ENTRY: &'static str = "attention_mask";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l3::Attention {
    const SOURCE: &'static str = kernels::FUSED_ATTENTION;
    const ENTRY: &'static str = "attention";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        attention_params(input_shapes)
    }
}

/// The attention scale `1/sqrt(D)` — the ONE source of the host
/// expression (the fused params, and the composed path's
/// broadcast-multiply operand, both come from here, so the bits
/// cannot drift between doors).
pub(crate) fn attention_scale(d: u32) -> f32 {
    1.0 / (d as f32).sqrt()
}

/// The fused attention kernel's params — `[B, H, S, D, scale_bits]`.
fn attention_params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
    let dims = input_shapes[0].dims();
    Ok(vec![
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        attention_scale(dims[3]).to_bits(),
    ])
}

/// The attention mask's `{0.0, 1.0}` restriction — the ONE copy of
/// the value check, shared by the typed door's prologue and the
/// harness entry (r1 #82 P1: the harness previously trusted mask
/// values the typed door rejects, and its empty short-circuit
/// bypassed even that). Runs BEFORE the empty return on both doors.
pub(crate) fn validate_attention_mask(op: &'static str, mask: &[f32]) -> Result<(), TensorError> {
    for (index, &m) in mask.iter().enumerate() {
        if !(m == 0.0 || m == 1.0) {
            return Err(TensorError::InvalidMask {
                op,
                port: 3,
                index,
                value_bits: m.to_bits(),
            });
        }
    }
    Ok(())
}

impl GpuKernel for crate::ops::l3::Tanh {
    const SOURCE: &'static str = kernels::TANH;
    /// `tanh_kernel` — a WGSL function named `tanh` would shadow the
    /// builtin (naga rejects the recursion).
    const ENTRY: &'static str = "tanh_kernel";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l3::GeluTanh {
    const SOURCE: &'static str = kernels::GELU_TANH;
    const ENTRY: &'static str = "gelu_tanh";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l3::LayerNorm {
    const SOURCE: &'static str = kernels::LAYER_NORM;
    const ENTRY: &'static str = "layer_norm";

    /// The shape-derived part only (`[D]`): `layer_norm` is dispatched
    /// exclusively through [`TensorGpu::execute_layer_norm`] and the
    /// typed door's `layer_norm`, which append the runtime `eps` bits
    /// — `params` alone would bind an incomplete buffer. There is no
    /// generic path to `layer_norm` (it is not elementwise), so this
    /// cannot bind a wrong buffer through a generic entry.
    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let d = *first.dims().last().ok_or(TensorError::RankMismatch {
            op: Self::NAME,
            port: 0,
            expected: "rank 1 or more",
            got: 0,
        })?;
        Ok(vec![d])
    }
}

impl GpuKernel for crate::ops::l3::Softmax {
    const SOURCE: &'static str = kernels::SOFTMAX;
    const ENTRY: &'static str = "softmax";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let d = *first.dims().last().ok_or(TensorError::RankMismatch {
            op: Self::NAME,
            port: 0,
            expected: "rank 1 or more",
            got: 0,
        })?;
        Ok(vec![d])
    }
}

impl GpuKernel for crate::ops::l3::TransposeLast2 {
    const SOURCE: &'static str = kernels::TRANSPOSE_LAST2;
    const ENTRY: &'static str = "transpose_last2";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let dims = first.dims();
        if dims.len() < 2 {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 2 or more",
                got: dims.len(),
            });
        }
        Ok(vec![dims[dims.len() - 2], dims[dims.len() - 1]])
    }
}

impl GpuKernel for crate::ops::l0::Add {
    const SOURCE: &'static str = kernels::ADD;
    const ENTRY: &'static str = "add";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l0::Mul {
    const SOURCE: &'static str = kernels::MUL;
    const ENTRY: &'static str = "mul";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l0::Gather {
    const SOURCE: &'static str = kernels::GATHER;
    const ENTRY: &'static str = "gather";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l1::Sum {
    const SOURCE: &'static str = kernels::SUM;
    const ENTRY: &'static str = "sum";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l1::Max {
    const SOURCE: &'static str = kernels::MAX;
    const ENTRY: &'static str = "max";

    fn params(_input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        Ok(Vec::new())
    }
}

impl GpuKernel for crate::ops::l1::RowwiseL2Norm {
    const SOURCE: &'static str = kernels::ROWWISE_L2_NORM;
    const ENTRY: &'static str = "rowwise_l2_norm";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let [_, cols] = first.dims() else {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 2",
                got: first.rank(),
            });
        };
        Ok(vec![*cols])
    }
}

impl GpuKernel for crate::ops::l1::MaskedMean {
    const SOURCE: &'static str = kernels::MASKED_MEAN;
    const ENTRY: &'static str = "masked_mean";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let [_, tokens, width] = first.dims() else {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 3",
                got: first.rank(),
            });
        };
        Ok(vec![*tokens, *width])
    }
}

impl GpuKernel for crate::ops::l2::MatMul {
    const SOURCE: &'static str = kernels::MATMUL;
    const ENTRY: &'static str = "matmul";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let [_, k] = first.dims() else {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 2",
                got: first.rank(),
            });
        };
        let n = match input_shapes.get(1) {
            Some(second) => second.dims().get(1).copied().unwrap_or(0),
            None => 0,
        };
        Ok(vec![*k, n])
    }
}

impl GpuKernel for crate::ops::l2::BatchedMatMul {
    const SOURCE: &'static str = kernels::BATCHED_MATMUL;
    const ENTRY: &'static str = "batched_matmul";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let [_, _, rows, inner] = first.dims() else {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 4",
                got: first.rank(),
            });
        };
        let columns = match input_shapes.get(1) {
            Some(second) => second.dims().get(3).copied().unwrap_or(0),
            None => 0,
        };
        // The slice strides are `S*D` and `D*T` in u32 — computed only
        // when both factors are non-zero (a zero dimension makes the
        // product unused: the executor's empty-output early return
        // fires, and a direct public call gets well-defined zeros);
        // otherwise checked, because the method is public with no
        // documented precondition (r1 #75 P2).
        let lhs_stride = stride_product(Self::NAME, *rows, *inner)?;
        let rhs_stride = stride_product(Self::NAME, *inner, columns)?;
        Ok(vec![*rows, columns, *inner, lhs_stride, rhs_stride])
    }
}

impl GpuKernel for crate::ops::l2::Transpose2D {
    const SOURCE: &'static str = kernels::TRANSPOSE_2D;
    const ENTRY: &'static str = "transpose_2d";

    fn params(input_shapes: &[&Shape]) -> Result<Vec<u32>, TensorError> {
        // The input's row count R: not recoverable from binding lengths
        // (input and output have the same element count). The executor
        // calls this only after the gate, but the trait method is
        // public — reject instead of indexing (r3 P1).
        let Some(first) = input_shapes.first() else {
            return Err(TensorError::GpuDispatch {
                op: Self::NAME,
                message: "params called without input shapes".to_string(),
            });
        };
        let [rows, _cols] = first.dims() else {
            return Err(TensorError::RankMismatch {
                op: Self::NAME,
                port: 0,
                expected: "rank 2",
                got: input_shapes[0].rank(),
            });
        };
        Ok(vec![*rows])
    }
}
