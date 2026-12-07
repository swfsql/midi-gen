//! Defaults for standalone auto-regressive generation
//! (`--stage ar --inference`). The model/data configs are loaded from the
//! artifacts directories; only the rollout knobs live here.

/// Rollout length (ticks) per generated song.
pub const MAX_TICKS: usize = 1024;

/// Number of songs to generate.
pub const ITEMS: usize = 10;
