//! The **io autoregressor**: the whole model, its training and its generation.
//!
//! - [`model`]: the Mamba-3 layer stack over the stacked io of the 16 lanes, and its output
//!   heads.
//! - [`train`]: the data pipeline of the grid and the training loop.
//! - [`generation`]: the free run, the teacher-forced renders, and the MIDI writer.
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
//! run gives each decoded tick to the model as the next input, with no round trip. These
//! inputs have the form of the training inputs.

pub mod generation;
pub mod model;
pub mod train;
