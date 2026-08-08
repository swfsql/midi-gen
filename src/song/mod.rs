//! The **MIDI data representation** — everything between a `.mid` file and the tensor the
//! model consumes, shared by training, generation and the `--stage sanity` diagnostics.
//!
//! - [`note_sequence`]: parse (`midly`) → quantized musical steps → moving-hand finger
//!   assignment → the stack expansion (`expand_lane`) → `to_tensor`.
//! - [`io`]: [`io::IoConfig`], the io layout (fingers / bins / instrument classes / stack
//!   bit) and the head weights every loss term reads.
//! - [`corpus`]: reading the `.mid` corpus into [`note_sequence::ChannelsNotes`].
//! - [`instruments`]: program ↔ class-index tables.
//! - [`clock`]: the synthetic positional clock and its stack-bit-driven cursor.

pub mod clock;
pub mod corpus;
pub mod instruments;
pub mod io;
pub mod note_sequence;
