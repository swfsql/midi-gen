//! Song-tail padding (review item 1): `MiniEpoch::from_single_song_stacked` now KEEPS the
//! trailing partial chunk — the song's ending, and the whole of any lane shorter than
//! `patch_dim` — instead of dropping it with `chunks_exact`. The tail chunk is hold-padded
//! up to `patch_dim` (exact tensor shape for the JIT / batched stack) with its real length
//! recorded in `NotesPatch::valid_len`, and the loss masks the padding ticks out.
//!
//! Two invariants are pinned here: (1) the tail survives with the right `valid_len` and a
//! hold padding, and (2) the per-tick validity mask makes the padding content *irrelevant*
//! to every reconstruction-side loss + joint metric — the correctness claim the mask exists
//! for.

use super::*;

use crate::auto_encoder::train::MiniEpoch;

/// A lane whose expanded stream is shorter than `patch_dim` becomes exactly ONE patch,
/// hold-padded up to `patch_dim`, with `valid_len` = the real length. (Under the old
/// `chunks_exact` this lane produced ZERO patches and was invisible to training.)
#[test]
fn stacked_song_keeps_and_hold_pads_the_short_tail_lane() {
    let device = Device::default();
    let outer0 = outer_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer0);
    let exp_len = expand_lane(&cn.channels[0].notes, &outer0).len();
    assert!(exp_len >= 2, "need a couple of real ticks");

    // patch_dim strictly larger than the lane ⇒ a single, hold-padded tail patch.
    let patch_dim = exp_len + 3;
    let outer = outer0.with_patch_dim(patch_dim);
    let me = MiniEpoch::from_single_song_stacked(&cn, &outer);
    let lane = &me.channels[0];

    assert_eq!(lane.len(), 1, "short lane must survive as one patch (was 0 before)");
    assert_eq!(lane[0].patch.len(), patch_dim, "shape must be exactly patch_dim");
    assert_eq!(lane[0].valid_len, exp_len, "valid_len = real (unpadded) length");

    // every padding tick is a hold (exact clone) of the last real tick.
    let last_real = lane[0].patch[exp_len - 1].to_tensor(&device, &outer);
    for t in exp_len..patch_dim {
        let padt = lane[0].patch[t].to_tensor(&device, &outer);
        let d = (last_real.clone() - padt).abs().sum().into_scalar::<f32>();
        assert_eq!(d, 0.0, "padding tick {t} must be a hold of the last real tick");
    }
}

/// The validity mask makes the hold-padding invisible to the loss: two inputs that share
/// their real prefix but differ in the (masked) padding region yield bit-identical
/// reconstruction losses + joint metrics. The model is causal, so the shared prefix decodes
/// identically; the mask then zeroes the padding's contribution. (`mi_loss` is intentionally
/// left unmasked — the codebook regularizer is a global statistic — so the TOTAL loss may
/// differ; only the recon side is asserted.)
#[test]
fn tail_padding_mask_nullifies_padding_content_in_the_recon_loss() {
    let device = Device::default();
    let outer = outer_tiny();
    let cfg = tiny_ae_config(outer.io_dim(), outer.latent_dim, 4);
    let model = cfg.init(&device);

    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer);
    let ticks = expand_lane(&cn.channels[0].notes, &outer);
    let seq = ticks.len();
    assert!(seq >= 2, "need a couple of real ticks");
    let k = 2usize.min(seq); // real prefix length
    let l = k + 3; // padded length (same for A and B ⇒ identical scan structure)

    // A: prefix hold-padded (repeat last real tick). B: same prefix, padded with a DIFFERENT
    // tick (the first). They differ ONLY in the masked padding region.
    let mut a = ticks[0..k].to_vec();
    a.resize(l, ticks[k - 1].clone());
    let mut b = ticks[0..k].to_vec();
    b.resize(l, ticks[0].clone());

    let input_a = lane_tensor(&a, &outer, &device);
    let input_b = lane_tensor(&b, &outer, &device);
    let diff = (input_a.clone() - input_b.clone()).abs().sum().into_scalar::<f32>();
    assert!(diff > 0.0, "padding regions must differ for a meaningful test");

    // real prefix [0,k) = 1, padding [k,l) = 0.
    let mask_data: Vec<f32> = (0..l).map(|t| if t < k { 1.0 } else { 0.0 }).collect();
    let mask =
        Tensor::<3>::from_data(burn::tensor::TensorData::new(mask_data, [1, l, 1]), &device);

    let (out_a, ..) = model.forward_regression_prefix(
        input_a,
        None,
        1.0,
        1,
        Some(mask.clone()),
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );
    let (out_b, ..) = model.forward_regression_prefix(
        input_b,
        None,
        1.0,
        1,
        Some(mask),
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );

    let close = |x: Tensor<1>, y: Tensor<1>, name: &str| {
        let (x, y) = (x.into_scalar::<f32>(), y.into_scalar::<f32>());
        assert!(
            (x - y).abs() < 1e-5,
            "{name}: {x} vs {y} — padding content leaked past the mask"
        );
    };
    close(out_a.notes_on_loss, out_b.notes_on_loss, "notes_on_loss");
    close(out_a.restrike_loss, out_b.restrike_loss, "restrike_loss");
    close(out_a.instruments_loss, out_b.instruments_loss, "instruments_loss");
    close(out_a.stack_loss, out_b.stack_loss, "stack_loss");
    close(
        out_a.notes_on_joint_active_acc,
        out_b.notes_on_joint_active_acc,
        "joint_active_acc",
    );
    close(
        out_a.notes_on_joint_silent_acc,
        out_b.notes_on_joint_silent_acc,
        "joint_silent_acc",
    );
}
