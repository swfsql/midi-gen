//! End-to-end forward of a tiny [`AutoRegressive`] prior.
//!
//! The AR reads the previous tick's per-channel `z` (16 channels · `latents_per_channel`)
//! and emits, per channel, a categorical over the AE codebook (16 · `codebook_size`). This
//! pins that io wiring on a real forward pass and confirms the chunked `forward` and the
//! recurrent `step` agree in output width.

use super::*;

const LPC: usize = 2; // latents per channel
const CODEBOOK: usize = 4;
const SEQ: usize = 3;

#[test]
fn ar_forward_output_is_sixteen_codebook_categoricals_and_finite() {
    let device = Device::default();
    let cfg = tiny_ar_config(LPC, CODEBOOK);
    let model = cfg.init(&device);

    // input width = 16 channels · latents_per_channel.
    let io_dim = 16 * LPC;
    let x = Tensor::<3>::zeros([1, SEQ, io_dim], &device).add_scalar(0.1);
    let (y, _caches) = model.forward_with_caches(x, None, ar_caches(&cfg, 1, &device));

    // output width = 16 channels · codebook_size (one categorical per channel per tick).
    assert_eq!([1, SEQ, 16 * CODEBOOK], y.dims());
    assert!(all_finite(&y));
}

#[test]
fn ar_step_matches_forward_output_width() {
    let device = Device::default();
    let cfg = tiny_ar_config(LPC, CODEBOOK);
    let model = cfg.init(&device);

    let io_dim = 16 * LPC;
    let x = Tensor::<2>::zeros([1, io_dim], &device).add_scalar(0.1);
    // the recurrent path carries one class-latent cursor per virtual layer.
    let mut index = 0usize;
    let mut indexes = vec![0usize; cfg.n_layer];
    let (y, _caches) = model.step(
        x,
        None,
        ar_caches(&cfg, 1, &device),
        &mut index,
        &mut indexes,
    );
    assert_eq!([1, 16 * CODEBOOK], y.dims());
    assert!(all_finite(&y));
}

#[test]
fn ar_step_with_the_two_gate_copy_rim_is_finite_at_the_generation_shapes() {
    // the generation loop's recurrent path (`step` → `output_logits2`) with prev_copy:
    // width contract + finiteness, including the all-zero cold-start input (whose copy
    // logits are flat by the eps-guarded normalization).
    let device = Device::default();
    let cfg = tiny_ar_config_factored(LPC, CODEBOOK, 3).with_prev_copy(true);
    let codebook =
        Tensor::<2>::from_floats([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]], &device);
    let model = cfg.init(&device).tie_code_unembed(codebook);

    let mut index = 0usize;
    let mut indexes = vec![0usize; cfg.n_layer];
    let x = Tensor::<2>::zeros([1, 16 * LPC], &device); // cold start: all-zero z
    let (y, caches) = model.step(
        x,
        None,
        ar_caches(&cfg, 1, &device),
        &mut index,
        &mut indexes,
    );
    assert_eq!([1, 16 * CODEBOOK], y.dims());
    assert!(all_finite(&y));
    let x = Tensor::<2>::zeros([1, 16 * LPC], &device).add_scalar(0.3);
    let (y, _caches) = model.step(x, None, caches, &mut index, &mut indexes);
    assert_eq!([1, 16 * CODEBOOK], y.dims());
    assert!(all_finite(&y));
}
