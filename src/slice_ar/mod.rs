//! The **slice autoregressor**: model, full-song training, and autoregressive MIDI generation.
//!
//! ```text
//! MIDI (.mid) ──parse_smf──► beat-relative SliceSong ──SliceBatch──►
//!   [Bidirectional SliceEncoder] ──► [Mamba-3 Layers] ──► [Causal SliceDecoder]
//!   ──► exact NLL loss / autoregressive MIDI export
//! ```
//!
//! - [`model`]: [`model::SliceAr`], [`model::batch::SliceBatch`], and [`model::loss::slice_loss`].
//! - [`train`]: [`train::TrainingConfig`] and length-bucketed full-song training.
//! - [`generation`]: seedless rollouts, seeded continuations, and teacher-forced renders.

pub mod generation;
pub mod model;
pub mod train;
