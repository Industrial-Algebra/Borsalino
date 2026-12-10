// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! CPU reference for L3 — activations.
//!
//! Elementwise and order-free: the row-major element order is walked
//! once, single-threaded, and each output element depends on exactly one
//! input element (see the [module policy](crate::cpu)). Bit-exact by
//! construction — the same inputs produce the same bits on every run and
//! every platform.

use crate::error::TensorError;
use crate::exec::{Executable, View, check_output, check_span, require_finite, validate};
use crate::ops::l3::Relu;

impl Executable for Relu {
    type Operands<'a> = View<'a, f32>;
    type Output = f32;

    fn execute(values: View<'_, f32>, output: &mut [f32]) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        require_finite::<Self>(0, values.data)?;
        // The contract's exact form (see the op docs): the comparison, not
        // `f32::max` — `max` may return either operand for -0.0 vs +0.0,
        // which would not be bit-exact. NaN never reaches here
        // (`require_finite`); were the gate lifted, the comparison sends
        // NaN to +0.0 deterministically.
        for (slot, &value) in output.iter_mut().zip(values.data) {
            *slot = if value > 0.0 { value } else { 0.0 };
        }
        Ok(())
    }
}

impl Executable for crate::ops::l3::Tanh {
    type Operands<'a> = View<'a, f32>;
    type Output = f32;

    fn execute(values: View<'_, f32>, output: &mut [f32]) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        require_finite::<Self>(0, values.data)?;
        for (slot, &value) in output.iter_mut().zip(values.data) {
            *slot = value.tanh();
        }
        Ok(())
    }
}

impl Executable for crate::ops::l3::GeluTanh {
    type Operands<'a> = View<'a, f32>;
    type Output = f32;

    fn execute(values: View<'_, f32>, output: &mut [f32]) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        require_finite::<Self>(0, values.data)?;
        // The contract's written order (see the op docs) — the WGSL kernel
        // writes the SAME chain with the SAME literals (the kernel's
        // full-precision literal and this shortest round-trip form
        // parse to the same f32: sqrt(2/pi) rounded once), so the only
        // cross-door differences are the tanh seam and legal mul/add
        // fusion, both inside the transcendental tolerance class.
        for (slot, &value) in output.iter_mut().zip(values.data) {
            let c = value * value * value;
            let inner = value + 0.044_715_f32 * c;
            let arg = 0.797_884_6_f32 * inner;
            let t = arg.tanh();
            *slot = 0.5 * value * (1.0 + t);
        }
        Ok(())
    }
}

impl Executable for crate::ops::l3::LayerNorm {
    /// The values, weight, and bias views in port order, then the
    /// epsilon scalar (a runtime model property, not a buffer).
    type Operands<'a> = (View<'a, f32>, View<'a, f32>, View<'a, f32>, f32);
    type Output = f32;

    fn execute(
        (values, weight, bias, eps): (View<'_, f32>, View<'_, f32>, View<'_, f32>, f32),
        output: &mut [f32],
    ) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout, weight.layout, bias.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_span::<Self>(1, weight.layout, weight.data.len())?;
        check_span::<Self>(2, bias.layout, bias.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        require_finite::<Self>(0, values.data)?;
        require_finite::<Self>(1, weight.data)?;
        require_finite::<Self>(2, bias.data)?;

        let dims = values.layout.shape().dims();
        let d = *dims.last().expect("shape rule guarantees rank >= 1") as usize;
        let rows = values.data.len() / d;

        for row in 0..rows {
            let base = row * d;
            let x = &values.data[base..base + d];

            // mean: plain adds, strictly ascending — an add-only chain
            // cannot fuse, so this accumulation is bit-exact cross-door.
            let mut sum = 0.0_f32;
            for &v in x {
                sum += v;
            }
            let mean = sum / d as f32;

            // var: one explicit fma request per term (single-rounded on
            // both doors — the T2c discipline), strictly ascending.
            let mut acc = 0.0_f32;
            for &v in x {
                let dev = v - mean;
                acc = dev.mul_add(dev, acc);
            }
            let var = acc / d as f32;

            // The seam: 1/sqrt (architecture-precision on both doors).
            let s = 1.0 / (var + eps).sqrt();

            for (i, (&v, (&w, &b))) in x
                .iter()
                .zip(weight.data.iter().zip(bias.data.iter()))
                .enumerate()
            {
                output[base + i] = (v - mean) * s * w + b;
            }
        }
        Ok(())
    }
}

impl Executable for crate::ops::l3::Softmax {
    type Operands<'a> = View<'a, f32>;
    type Output = f32;

    fn execute(values: View<'_, f32>, output: &mut [f32]) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        require_finite::<Self>(0, values.data)?;

        let dims = values.layout.shape().dims();
        let d = *dims.last().expect("shape rule guarantees rank >= 1") as usize;
        let rows = values.data.len() / d;

        for row in 0..rows {
            let base = row * d;
            let x = &values.data[base..base + d];

            // m = max(row), comparison form, strictly ascending. For the
            // finite inputs the gate admits, the only ties are ±0.0 and
            // exp(±0 − ±0) = 1.0 either way — the choice cannot reach
            // the output.
            let mut m = x[0];
            for &v in &x[1..] {
                if v > m {
                    m = v;
                }
            }

            // s = Σ exp(x − m), strictly ascending. The subtraction
            // before exp is the numerics contract (a dropped max
            // overflows exp on large-magnitude rows).
            let mut s = 0.0_f32;
            for &v in x {
                s += (v - m).exp();
            }

            for (i, &v) in x.iter().enumerate() {
                output[base + i] = (v - m).exp() / s;
            }
        }
        Ok(())
    }
}

impl Executable for crate::ops::l3::TransposeLast2 {
    type Operands<'a> = View<'a, f32>;
    type Output = f32;

    fn execute(values: View<'_, f32>, output: &mut [f32]) -> Result<(), TensorError> {
        let out_shape = validate::<Self>(&[values.layout])?;
        check_span::<Self>(0, values.layout, values.data.len())?;
        check_output::<Self>(&out_shape, output.len())?;
        let dims = values.layout.shape().dims();
        let n = dims.len();
        let s = dims[n - 2] as usize;
        let d = dims[n - 1] as usize;
        // Leading elements (everything before the swapped pair).
        let lead = values.data.len() / (s.max(1) * d.max(1)).max(1);

        // Pure permutation: out[lead, d_i, s_i] = in[lead, s_i, d_i].
        for l in 0..lead {
            let out_base = l * d * s;
            let in_base = l * s * d;
            for di in 0..d {
                for si in 0..s {
                    output[out_base + di * s + si] = values.data[in_base + si * d + di];
                }
            }
        }
        Ok(())
    }
}
