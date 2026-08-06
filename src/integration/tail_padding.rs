//! Song-tail padding (review item 1 + its follow-up): `MiniEpoch::from_single_song_stacked`
//! (the AE training path) and `MiniEpoch::from_single_song` (the V1-style sanity-dump path)
//! now KEEP the trailing partial chunk — the song's ending, and the whole of any lane
//! shorter than `patch_dim` — instead of dropping it with `chunks_exact`. The tail chunk is
//! hold-padded up to `patch_dim` (exact tensor shape for the JIT / batched stack) with its
//! real length recorded in `NotesPatch::valid_len`, and the AE loss masks the padding out.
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

    assert_eq!(
        lane.len(),
        1,
        "short lane must survive as one patch (was 0 before)"
    );
    assert_eq!(
        lane[0].patch.len(),
        patch_dim,
        "shape must be exactly patch_dim"
    );
    assert_eq!(
        lane[0].valid_len, exp_len,
        "valid_len = real (unpadded) length"
    );

    // every padding tick is a hold (exact clone) of the last real tick.
    let last_real = lane[0].patch[exp_len - 1].to_tensor(&device, &outer);
    for t in exp_len..patch_dim {
        let padt = lane[0].patch[t].to_tensor(&device, &outer);
        let d = (last_real.clone() - padt).abs().sum().into_scalar::<f32>();
        assert_eq!(
            d, 0.0,
            "padding tick {t} must be a hold of the last real tick"
        );
    }
}

/// The legacy (sanity-dump) path keeps + hold-pads its tail too — including the 2-tick
/// null/instrument lead-in it prepends — and the padded tail patch still satisfies the
/// consumer's exact-shape contract (`single_patch_to_tensor` asserts `[16, patch_dim, io]`).
#[test]
fn legacy_from_single_song_keeps_and_hold_pads_the_tail() {
    let device = Device::default();
    let outer0 = outer_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer0);
    let n = cn.channels[0].notes.len();
    assert!(n >= 1);
    let full = 2 + n; // null + instrument lead-in ticks prepended by from_single_song

    // Whole lane shorter than patch_dim ⇒ a single, hold-padded patch (was ZERO before).
    let patch_dim = full + 3;
    let outer = outer0.clone().with_patch_dim(patch_dim);
    let me = MiniEpoch::from_single_song(&cn, &outer);
    let lane = &me.channels[0];
    assert_eq!(
        lane.len(),
        1,
        "short lane must survive as one patch (was 0 before)"
    );
    assert_eq!(
        lane[0].patch.len(),
        patch_dim,
        "shape must be exactly patch_dim"
    );
    assert_eq!(
        lane[0].valid_len, full,
        "valid_len = lead-in + real song length"
    );
    // every padding tick is a hold (exact clone) of the last real tick.
    let last_real = lane[0].patch[full - 1].to_tensor(&device, &outer);
    for t in full..patch_dim {
        let padt = lane[0].patch[t].to_tensor(&device, &outer);
        let d = (last_real.clone() - padt).abs().sum().into_scalar::<f32>();
        assert_eq!(
            d, 0.0,
            "padding tick {t} must be a hold of the last real tick"
        );
    }
    // the sanity-dump consumer's exact-shape contract holds on the padded tail patch.
    let t3 = me.single_patch_to_tensor(0, &outer, &device);
    assert_eq!([16, patch_dim, outer.io_dim()], t3.dims());

    // Song longer than patch_dim with a partial remainder ⇒ full patches + a padded tail.
    let patch_dim = full - 1;
    let outer = outer0.with_patch_dim(patch_dim);
    let me = MiniEpoch::from_single_song(&cn, &outer);
    let lane = &me.channels[0];
    assert_eq!(lane.len(), 2, "one full patch + the kept 1-tick tail");
    assert_eq!(lane[0].valid_len, patch_dim, "full patch is unpadded");
    assert_eq!(lane[1].patch.len(), patch_dim);
    assert_eq!(lane[1].valid_len, 1, "the tail's single real tick");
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
    let cfg = tiny_ae_config_outer(&outer, 4);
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
    let diff = (input_a.clone() - input_b.clone())
        .abs()
        .sum()
        .into_scalar::<f32>();
    assert!(
        diff > 0.0,
        "padding regions must differ for a meaningful test"
    );

    // real prefix [0,k) = 1, padding [k,l) = 0.
    let mask_data: Vec<f32> = (0..l).map(|t| if t < k { 1.0 } else { 0.0 }).collect();
    let mask = Tensor::<3>::from_data(burn::tensor::TensorData::new(mask_data, [1, l, 1]), &device);

    let (out_a, ..) = model.forward_regression_prefix(
        input_a,
        None, // prev boundary: song start
        None,
        1.0,
        1,
        Some(mask.clone()),
        None, // no collection masks in this test
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );
    let (out_b, ..) = model.forward_regression_prefix(
        input_b,
        None, // prev boundary: song start
        None,
        1.0,
        1,
        Some(mask),
        None, // no collection masks in this test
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
    close(out_a.note_on.loss, out_b.note_on.loss, "notes_on_loss");
    close(out_a.restrike.loss, out_b.restrike.loss, "restrike_loss");
    close(
        out_a.instrument.loss,
        out_b.instrument.loss,
        "instruments_loss",
    );
    close(out_a.stack.loss, out_b.stack.loss, "stack_loss");
    close(
        out_a.joint.active_acc,
        out_b.joint.active_acc,
        "joint_active_acc",
    );
    close(
        out_a.joint.silent_acc,
        out_b.joint.silent_acc,
        "joint_silent_acc",
    );
}

/// `step_masks_to_ticks` (the in-mask readout's step→tick alignment): every expanded
/// tick inherits its musical step's mask, and the step index advances after each
/// settled (`stack_bit == 0`) tick — the clock convention.
#[test]
fn step_masks_map_to_ticks_via_the_stack_grammar() {
    let outer = outer_tiny();
    let mk = |stack_bit: bool| {
        let mut t = crate::auto_encoder::note_sequence::SingleTickNotes::new(&outer);
        t.stack_bit = stack_bit;
        t
    };
    // steps: [t0] (settled), [t1 t2 t3] (a 3-tick stack), [t4] (settled).
    let ticks = vec![mk(false), mk(true), mk(true), mk(false), mk(false)];
    let masks = crate::auto_encoder::train::step_masks_to_ticks(&ticks, &[10, 20, 30]);
    assert_eq!(vec![10u16, 20, 20, 20, 30], masks);
}

/// The per-tick settled-collection masks (the in-mask-mass readout's reference —
/// metric-only, never io/loss) ride the training patches: aligned with the expanded
/// ticks, padded like them, carrying the lane's realized pitch classes; silent lanes
/// carry none.
#[test]
fn stacked_song_patches_carry_the_settled_collection_masks() {
    let outer0 = outer_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer0);
    let exp_len = expand_lane(&cn.channels[0].notes, &outer0).len();
    let patch_dim = exp_len + 3;
    let outer = outer0.with_patch_dim(patch_dim);
    let me = MiniEpoch::from_single_song_stacked(&cn, &outer);

    // two_note_song strikes MIDI keys 60 and 64 = key classes 61/65 = pcs 0/4: one
    // settled segment, so every real tick's mask is {0, 4} — and the hold-padding
    // repeats it (the readout is valid-masked anyway).
    let p = &me.channels[0][0];
    assert_eq!(patch_dim, p.collection.len());
    let want = (1u16 << 0) | (1 << 4);
    assert!(
        p.collection.iter().all(|&m| m == want),
        "expected every tick mask {want:#b}, got {:?}",
        p.collection,
    );
    // a silent lane carries no reference masks (all zero ⇒ readout skips it).
    assert!(me.channels[1][0].collection.iter().all(|&m| m == 0));
}
