//! Tests for the AR global-alignment helpers and the trainer's tail-window padding.
//!
//! [`segment_steps`] cuts a lane's expanded stream into musical steps — each a run of
//! look-ahead "more coming" ticks (`stack_bit = true`) terminated by one settled tick
//! (`stack_bit = false`). Its `(start, len)` output drives the ragged-lane alignment onto
//! the shared grid, so an off-by-one would misplace every downstream lane freeze.
//!
//! The `trainer::pad_*`/`tail_valid_weight` helpers keep the final PARTIAL inner-patch
//! window (the song's ending) trainable at the exact `inner_patch_dim` shape: hold-pad
//! the grid tensors, zero-pad active/transition, and zero-weight the padded targets so
//! `weighted_mean` excludes them from numerator AND denominator.

use super::TrainingConfig;
use super::segment_steps;
use super::trainer::{kl_norm_acc_perc, pad_hold_tail, pad_zeros_tail, tail_valid_weight};
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;
use crate::auto_regressive::codebook_ce_loss;
use crate::auto_regressive::data::InnerConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;

/// Expanded ticks carrying just the look-ahead stack bits (`true` = more coming).
fn ticks(bits: &[bool]) -> Vec<SingleTickNotes> {
    let c = OuterConfig::new();
    bits.iter()
        .map(|&b| {
            let mut t = SingleTickNotes::new(&c);
            t.stack_bit = b;
            t
        })
        .collect()
}

#[test]
fn normal_ticks_are_one_tick_steps() {
    assert_eq!(
        vec![(0, 1), (1, 1), (2, 1)],
        segment_steps(&ticks(&[false, false, false]))
    );
}

#[test]
fn a_stack_is_one_step_of_its_full_length() {
    // step0 normal | step1 = stack of 3 (two "more coming" + settled) | step2 normal.
    let steps = segment_steps(&ticks(&[false, true, true, false, false]));
    assert_eq!(vec![(0, 1), (1, 3), (4, 1)], steps);
    // step lengths sum back to the tick count.
    assert_eq!(5, steps.iter().map(|&(_, l)| l).sum::<usize>());
}

#[test]
fn empty_stream_has_no_steps() {
    assert!(segment_steps(&ticks(&[])).is_empty());
}

#[test]
fn unterminated_trailing_stack_is_taken_as_one_step() {
    // defensive: a stream ending mid-stack (no settled tick) still yields a single step
    // spanning the remaining ticks rather than looping or panicking.
    assert_eq!(vec![(0, 2)], segment_steps(&ticks(&[true, true])));
}

fn t3(data: Vec<f32>, dims: [usize; 3]) -> Tensor<3> {
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data, dims),
        &Device::default(),
    )
}

#[test]
fn pad_hold_tail_repeats_the_final_tick() {
    let x = t3(vec![1., 2., 3., 4., 5., 6.], [1, 2, 3]);
    let y = pad_hold_tail(x, 2);
    assert_eq!([1, 4, 3], y.dims());
    let v: Vec<f32> = y.into_data().iter::<f32>().collect();
    assert_eq!(vec![1., 2., 3., 4., 5., 6., 4., 5., 6., 4., 5., 6.], v);
}

#[test]
fn pad_zeros_tail_appends_zero_ticks() {
    let x = t3(vec![1., 2., 3., 4.], [1, 2, 2]);
    let y = pad_zeros_tail(x, 1);
    assert_eq!([1, 3, 2], y.dims());
    let v: Vec<f32> = y.into_data().iter::<f32>().collect();
    assert_eq!(vec![1., 2., 3., 4., 0., 0.], v);
}

#[test]
fn tail_valid_weight_is_a_target_tick_prefix() {
    let w = tail_valid_weight(4, 3, &Device::default());
    assert_eq!([1, 4, 16], w.dims());
    let v: Vec<f32> = w.into_data().iter::<f32>().collect();
    assert!(
        v[0..3 * 16].iter().all(|&x| x == 1.0),
        "real targets weigh 1.0"
    );
    assert!(
        v[3 * 16..].iter().all(|&x| x == 0.0),
        "padded targets weigh 0.0"
    );
}

/// A-vs-B: the hold-padded window with the validity weight yields the SAME codebook CE
/// as the plain unpadded real prefix — even with the padding content replaced by junk
/// (the weight, not the padding values, is what protects the loss). This is the
/// correctness claim the final-partial-window training rests on.
#[test]
fn padded_masked_ce_equals_the_unpadded_prefix_ce() {
    let device = Device::default();
    let (real, pad, k) = (3usize, 2usize, 2usize);
    let io = InnerConfig::new().with_codebook_size(k);
    let f = 16 * k;
    // deterministic pseudo-content: arbitrary logits, valid per-channel target simplexes.
    let logits_real: Vec<f32> = (0..real * f)
        .map(|i| ((i % 7) as f32) * 0.25 - 0.5)
        .collect();
    let targets_real: Vec<f32> = (0..real * 16)
        .flat_map(|i| {
            let p = 0.25 + 0.25 * ((i % 3) as f32); // in [0.25, 0.75]
            [p, 1.0 - p]
        })
        .collect();
    let loss_a = codebook_ce_loss(
        t3(logits_real.clone(), [1, real, f]),
        t3(targets_real.clone(), [1, real, f]),
        None,
        &io,
    )
    .into_scalar::<f32>();

    // B: junk-padded to `real + pad` ticks, plus the validity weight.
    let junk: Vec<f32> = (0..pad * f).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let junk_t: Vec<f32> = (0..pad * 16).flat_map(|_| [0.9f32, 0.1]).collect();
    let mut logits_b = logits_real;
    logits_b.extend(junk);
    let mut targets_b = targets_real;
    targets_b.extend(junk_t);
    let loss_b = codebook_ce_loss(
        t3(logits_b, [1, real + pad, f]),
        t3(targets_b, [1, real + pad, f]),
        Some(tail_valid_weight(real + pad, real, &device)),
        &io,
    )
    .into_scalar::<f32>();

    assert!(
        (loss_a - loss_b).abs() < 1e-5,
        "{loss_a} vs {loss_b}: padding leaked past the validity weight"
    );
}

#[test]
fn kl_norm_acc_spans_uniform_guess_to_exact_match() {
    let ln_k = 4.0f32.ln();
    let ln2 = core::f32::consts::LN_2;
    // Two hard targets (H = 0 each): reducible budget = 2·ln4.
    // KL = 0 ⇒ exact match ⇒ 100%.
    assert!((kl_norm_acc_perc(0.0, 0.0, 2.0, ln_k) - 100.0).abs() < 1e-4);
    // KL = lnK − H per channel-tick (a uniform-over-codes guess) ⇒ 0%.
    assert!(kl_norm_acc_perc(2.0 * ln_k, 0.0, 2.0, ln_k).abs() < 1e-4);
    // halfway KL ⇒ 50%.
    assert!((kl_norm_acc_perc(ln_k, 0.0, 2.0, ln_k) - 50.0).abs() < 1e-4);
    // Soft targets shrink the budget: H = ln2 each ⇒ budget = 2·(ln4 − ln2); half of
    // it left as KL ⇒ still 50% (softness must not cap the metric).
    let budget = 2.0 * (ln_k - ln2);
    assert!((kl_norm_acc_perc(budget / 2.0, 2.0 * ln2, 2.0, ln_k) - 50.0).abs() < 1e-3);
    // empty population (or vanishing budget) ⇒ NaN, the caller's skip signal.
    assert!(kl_norm_acc_perc(0.0, 0.0, 0.0, ln_k).is_nan());
    assert!(kl_norm_acc_perc(0.0, 2.0 * ln_k, 2.0, ln_k).is_nan());
}

/// The cache knobs' defaults ARE the production behaviour, so nothing has to be set in
/// the experiment config for the cache to work.
#[test]
fn z_cache_defaults_are_the_production_behaviour() {
    let cfg = TrainingConfig::new(
        NoteSequenceConfig::new(),
        OuterConfig::new(),
        AdamWConfig::new(),
    );
    assert!(cfg.z_cache.read, "serve cached latents by default");
    assert!(
        cfg.z_cache.write,
        "persist newly-encoded latents by default"
    );
    assert_eq!(0, cfg.z_cache.max_bytes, "no size ceiling by default");

    // The block is persisted, so a run dir records what the cache was doing.
    let json: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert!(json.get("z_cache").is_some_and(|v| v.is_object()));
}
