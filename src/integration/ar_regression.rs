//! End-to-end AR **training** path: [`AutoRegressive::forward_regression`] (teacher-forced).
//!
//! This is the Regime-B objective wired up on a real forward: it shifts `z[0..T-1]` against the
//! next-tick soft code targets `probs[1..T]`, reduces the per-channel soft cross-entropy, and
//! returns the per-(batch, tick, channel) CE on the inner backend (the fn is autodiff-only — it
//! calls `.inner()` unconditionally). So it is exercised only on the autodiff device, and we
//! confirm the loss is finite and backpropagates to the AR's input projection.

use super::*;

const LPC: usize = 2; // latents per channel
const CODEBOOK: usize = 4;
const SEQ: usize = 3;

#[test]
fn teacher_forced_ar_loss_backpropagates_and_reports_per_channel_ce() {
    let device = Device::default().autodiff();
    let cfg = tiny_ar_config(LPC, CODEBOOK);
    let model = cfg.init(&device);
    let io = cfg.inner_io.clone();

    let io_dim = 16 * LPC; // AR input width
    let early = 16 * CODEBOOK; // AR output width (per-channel codebook categoricals)
    let inputs = Tensor::<3>::zeros([1, SEQ, io_dim], &device).add_scalar(0.1);
    // per-channel uniform soft targets (each channel's CODEBOOK entries sum to 1).
    let target_probs =
        Tensor::<3>::zeros([1, SEQ, early], &device).add_scalar(1.0 / CODEBOOK as f32);

    let (out, ce_per_channel, _caches) =
        model.forward_regression(inputs, None, target_probs, None, ar_caches(&cfg, 1, &device), io);

    // loss keeps the autodiff graph; the per-channel CE comes back on the inner backend.
    assert!(out.loss.device().is_autodiff());
    assert!(all_finite(&out.loss));
    assert!(!ce_per_channel.device().is_autodiff());
    // next-tick shift ⇒ SEQ-1 target ticks, one CE per channel.
    assert_eq!([1, SEQ - 1, 16], ce_per_channel.dims());

    // gradients flow back to the AR's input projection.
    let grads = out.loss.backward();
    let g = model.in_proj.weight.val().grad(&grads).expect("AR in_proj should receive a gradient");
    assert!(all_finite(&g));
    assert_eq!(model.in_proj.weight.val().dims(), g.dims());
}
