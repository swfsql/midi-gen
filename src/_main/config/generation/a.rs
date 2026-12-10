//! Defaults for standalone generation (`--stage ar --inference`).
//!
//! Model and slice configs come from the artifacts directory. Only rollout knobs live here.

/// Number of slices generated per song.
pub const MAX_SLICES: usize = 512;

/// Number of sampled songs generated.
pub const ITEMS: usize = 6;

/// Sampling temperature for stochastic generation.
pub const TEMPERATURE: f32 = 1.0;

/// Nucleus (top-p) probability cutoff for stochastic generation.
pub const TOP_P: f32 = 0.95;
