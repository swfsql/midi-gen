//! Tests for [`InnerConfig`]'s io layout (the AR's per-channel latent/codebook widths).
//!
//! The AR always spans all 16 MIDI channels, so both the input (latents) and the early
//! output (codebook categoricals) are 16 equal blocks. A wrong multiplier here would
//! silently misalign every channel's slice.

use super::*;

#[test]
fn io_dims_are_sixteen_channel_blocks() {
    let c = InnerConfig::new()
        .with_latents_per_channel(4)
        .with_codebook_size(32);

    assert_eq!(vec![4usize; 16], c.io_lengths());
    assert_eq!(16 * 4, c.io_dim());

    assert_eq!(vec![32usize; 16], c.early_output_lengths());
    assert_eq!(16 * 32, c.early_output_dim());
}

#[test]
fn defaults_are_unit_width() {
    let c = InnerConfig::new();
    assert_eq!(16, c.io_dim());
    assert_eq!(16, c.early_output_dim());
}
