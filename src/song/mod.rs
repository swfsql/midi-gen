//! The **MIDI data representation**: all the code between a `.mid` file and the tensor that the
//! model reads. Training, generation and the `--stage sanity` diagnostics share it.
//!
//! - [`note_sequence`]: parse (`midly`) → quantized musical steps → moving-hand finger
//!   assignment → the stack expansion (`expand_lane`) → `to_tensor`.
//! - [`io`]: [`io::IoConfig`], the io layout (fingers / bins / instrument classes / stack
//!   bit) and the loss weights of the output heads.
//! - [`corpus`]: reading the `.mid` corpus into [`note_sequence::ChannelsNotes`].
//! - [`instruments`]: program ↔ class-index tables.
//! - [`clock`]: the synthetic positional clock and its stack-bit-driven cursor.

pub mod clock;
pub mod corpus;
/// The program ↔ class tables, the group × member axes of the instrument, the drum keys
/// (`DRUM_KEYS`) and the drum lane (`DRUM_LANE`).
pub mod instruments;
pub mod io;
pub mod note_sequence;
