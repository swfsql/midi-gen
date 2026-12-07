//! The **io autoregressor** — the whole model.
//!
//! - [`model`]: the Mamba-3 stack over the 16-lane stacked io, plus its output heads.
//! - [`train`]: the aligned-grid data pipeline and the training loop.
//! - [`generation`]: the free-run rollout, the teacher-forced renders, and MIDI emission.

pub mod generation;
pub mod model;
pub mod train;
