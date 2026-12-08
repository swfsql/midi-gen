//! The **io autoregressor** — the whole model.
//!
//! - [`model`]: the Mamba-3 stack over the 16-lane stacked io, plus its output heads.
//! - [`train`]: the aligned-grid data pipeline and the training loop.
//! - [`generation`]: the free-run rollout, the teacher-forced renders, and MIDI emission.
//!
//! The pipeline has one stage. The model reads the io directly, so there is no encode step:
//!
//! ```text
//! MIDI (.mid) ──parse (midly)──► quantized musical steps ──expand_lane (+ lead-in)──►
//!    stacked ticks of each lane ──align (16 lanes, freeze)──► grid ──► [Mamba-3 IoAr]
//!    ──► logits of the next tick ──sample + legality projection──► generated MIDI
//! ```
//!
//! The model input and the model output are the same hard 0/1 io, in one layout. So a free
//! run feeds each decoded tick back with no round trip, and its inputs have the form of the
//! training inputs.

pub mod generation;
pub mod model;
pub mod train;
