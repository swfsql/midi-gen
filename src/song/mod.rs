//! MIDI data representation: from `.mid` files to beat-relative [`slice::SliceSong`] values.
//!
//! - [`instruments`]: program tables, General MIDI family indices, and drum key tables.
//! - [`mod@slice`]: beat-relative slice parsing, active-harmony tracking, and MIDI export.
//! - [`corpus`]: loading `.mid` files from a corpus directory.

pub mod corpus;
/// Instrument program tables, General MIDI family indices, and drum key tables.
pub mod instruments;
pub mod slice;
