//! The defaults of a standalone generation (`--stage ar --inference`). The model and data
//! configs come from the artifacts directory. Only the rollout knobs are here.

/// The rollout length of each generated song, in ticks.
pub const MAX_TICKS: usize = 1024;

/// The number of songs to generate.
pub const ITEMS: usize = 10;
