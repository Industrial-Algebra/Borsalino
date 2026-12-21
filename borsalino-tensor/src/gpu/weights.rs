// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Manifest-driven weight binding (T2d-2).
//!
//! A [`WeightStore`] holds a Katakuri checkpoint's **whole data section
//! as one device buffer** and binds each manifest entry as a
//! [`GpuTensorRef`] — a byte-ranged view of its span (the substrate
//! view primitive from T2d-1). No per-entry buffers, no repacking: the
//! section uploads once, and `get(name)` lends the entry as a borrowed
//! operand.
//!
//! Two constructors mirror Borsalino's own buffer duality:
//!
//! - [`WeightStore::device`] uploads the bytes as a device buffer
//!   (the Katakuri flow — `ValidatedCheckpoint::canonical_data_bytes()`
//!   hands over owned bytes, which are uploaded once and then freed);
//! - [`WeightStore::pinned`] maps the host bytes directly — genuine
//!   zero-copy on unified memory, a copy on discrete GPUs (the host
//!   slice must outlive the store, enforced by the borrow checker
//!   through the pin handle the store holds).
//!
//! # Alignment
//!
//! Entry byte offsets must satisfy the backend's storage-offset
//! alignment limit (the 5080's Vulkan limit is 16 bytes). The store
//! checks every offset against
//! [`GpuBackend::storage_offset_alignment`] **at build** and rejects
//! with the entry's name and the limit — it reports, it does not
//! silently repack (a repack would not be zero-copy). Katakuri's
//! manifest packing can adopt alignment-aware padding in a future
//! co-design; until then, entries whose offsets violate the limit fail
//! loudly here.
//!
//! The manifest is validated first ([`validate_manifest`], the T0
//! co-sign gate): footprint arithmetic, non-overlapping spans, in-bounds
//! spans, element-aligned offsets, the f32 contract dtype.

use std::collections::HashMap;
use std::sync::Arc;

use borsalino::{BufferPinHandle, GpuBackend, GpuBuffer};

use crate::error::TensorError;
use crate::layout::TensorLayout;
use crate::manifest::{TensorManifest, validate_manifest};

use super::TensorGpu;
use super::typed::GpuTensorRef;

/// One manifest entry, resolved to its byte span and layout.
#[derive(Clone, Debug)]
struct Entry {
    byte_offset: u64,
    byte_len: u64,
    layout: TensorLayout,
}

/// A checkpoint's data section on the device, with per-entry views.
///
/// See the [module docs](self) for the binding model and the alignment
/// contract.
#[derive(Debug)]
pub struct WeightStore<'a> {
    /// The whole data section as ONE buffer, `u8` elements — entries
    /// bind as byte-ranged views (byte offset == element offset for a
    /// `u8` buffer).
    section: GpuBuffer,
    /// The pin handle for the `pinned` constructor: ties the section
    /// buffer's lifetime to the host bytes it maps (unified-memory
    /// zero-copy). `None` for the `device` constructor.
    _pin: Option<BufferPinHandle<'a>>,
    entries: HashMap<String, Entry>,
}

impl WeightStore<'static> {
    /// Build from owned host bytes: one device-buffer upload of the
    /// whole section (the Katakuri `ValidatedCheckpoint` flow — the
    /// bytes are uploaded once and the host copy can be dropped).
    ///
    /// # Errors
    ///
    /// [`TensorError::UnalignedOffset`] when an entry's byte offset
    /// violates the backend's storage-offset alignment limit (named,
    /// with the limit); plus everything [`validate_manifest`] reports;
    /// [`TensorError::GpuDispatch`] on a failed upload.
    pub fn device<B: GpuBackend>(
        ctx: &Arc<TensorGpu<B>>,
        manifest: &TensorManifest,
        data: &[u8],
    ) -> Result<Self, TensorError> {
        let entries = Self::resolve(ctx, manifest, data)?;
        let section =
            ctx.backend()
                .create_device_buffer(data)
                .map_err(|e| TensorError::GpuDispatch {
                    op: "WeightStore::device",
                    message: format!("section upload: {e}"),
                })?;
        Ok(Self {
            section,
            _pin: None,
            entries,
        })
    }
}

impl<'a> WeightStore<'a> {
    /// Build over borrowed host bytes: the section maps the host slice
    /// directly — zero-copy on unified memory, a copy on discrete GPUs
    /// (where the pin handle is a no-op). The host bytes must outlive
    /// the store; the borrow checker enforces it through the pin.
    ///
    /// # Errors
    ///
    /// [`TensorError::UnalignedOffset`] when an entry's byte offset
    /// violates the backend's storage-offset alignment limit (named,
    /// with the limit); plus everything [`validate_manifest`] reports;
    /// [`TensorError::GpuDispatch`] on a failed mapping.
    pub fn pinned<B: GpuBackend>(
        ctx: &Arc<TensorGpu<B>>,
        manifest: &TensorManifest,
        data: &'a [u8],
    ) -> Result<Self, TensorError> {
        let entries = Self::resolve(ctx, manifest, data)?;
        let (section, pin) =
            ctx.backend()
                .create_buffer_pinned(data)
                .map_err(|e| TensorError::GpuDispatch {
                    op: "WeightStore::pinned",
                    message: format!("section pin: {e}"),
                })?;
        Ok(Self {
            section,
            _pin: Some(pin),
            entries,
        })
    }

    /// Validate the manifest against the data section, then check every
    /// entry's offset against the backend's storage-offset alignment
    /// limit, then resolve layouts.
    fn resolve<B: GpuBackend>(
        ctx: &Arc<TensorGpu<B>>,
        manifest: &TensorManifest,
        data: &[u8],
    ) -> Result<HashMap<String, Entry>, TensorError> {
        let available = u64::try_from(data.len()).unwrap_or(u64::MAX);
        validate_manifest(manifest, available)?;

        let alignment = ctx.backend().storage_offset_alignment();
        let mut entries = HashMap::with_capacity(manifest.entries.len());
        for entry in &manifest.entries {
            // validate_manifest guarantees element alignment (4 for
            // f32); the device limit can be stricter (16 on the 5080).
            // Report with the entry's name — do not silently repack.
            if entry.byte_offset % alignment != 0 {
                return Err(TensorError::UnalignedOffset {
                    name: entry.name.clone(),
                    offset: entry.byte_offset,
                    alignment,
                });
            }
            // Shape::new and the row-major layout cannot fail here:
            // validate_manifest already built this entry's layout (it
            // checks the footprint arithmetic and dtype contract), so
            // the same construction succeeds — errors mapped anyway
            // rather than assumed away.
            let shape = crate::layout::Shape::new(&entry.shape)?;
            let layout = TensorLayout::row_major(crate::dtype::Dtype::F32, shape)?;
            entries.insert(
                entry.name.clone(),
                Entry {
                    byte_offset: entry.byte_offset,
                    byte_len: entry.byte_len,
                    layout,
                },
            );
        }
        Ok(entries)
    }

    /// The entry count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the manifest had no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entry names (unordered).
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Lend an entry as a borrowed operand — a byte-ranged view of its
    /// span inside the section buffer. Zero-entry tensors (a zero
    /// dimension) produce a view-less ref carrying the layout.
    ///
    /// Weights are never cloned or moved: ops take the ref by shared
    /// reference like any operand, and the ref cannot outlive the
    /// store.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<GpuTensorRef<'_>> {
        let entry = self.entries.get(name)?;
        if entry.byte_len == 0 {
            return Some(GpuTensorRef::viewless(entry.layout.clone()));
        }
        // Span and alignment were validated at build (`resolve`);
        // `view` re-checks the span against the section buffer —
        // the same "just ensured" class as the pipeline cache.
        let view = self
            .section
            .view(entry.byte_offset as usize, entry.byte_len as usize)
            .expect("span and alignment validated at build");
        Some(GpuTensorRef::from_parts(view, entry.layout.clone()))
    }
}
