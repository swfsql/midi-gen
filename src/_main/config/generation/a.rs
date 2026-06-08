//! Defaults for standalone auto-regressive generation
//! (`--stage ar --inference`). The model/data configs are loaded from the
//! artifacts directories; only the rollout knobs live here.

/// Rollout length (outer-patches) per generated song.
pub const MAX_STEPS: usize = 1024;

/// Number of songs to generate.
pub const ITEMS: usize = 10;
