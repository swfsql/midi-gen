pub mod model;
pub mod model_soft;
mod note_sequence;
pub mod train;

pub use note_sequence::{NoteEvent, NoteSequence, NoteSequenceConfig, Notes, notes_sequence};
