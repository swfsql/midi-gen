//! The generation cleaning stage: [`SmfState::clean_decoded_latents`] turns the model's raw
//! per-tick output into the canonical, re-feedable "clean" tick stream (and emits MIDI into
//! the carried `SmfState`). It is the stateful heart of the rollout's predict→clean→feed-back
//! loop — and, since the cleaned tick IS the next input, the seam where the model's output
//! language must match its input language exactly.
//!
//! Rather than assert specific emitted notes (whose gate×key polarity is subtle), we pin the
//! robust contract on a real (tiny) model output: the cleaned tensor keeps the
//! `[16, seq, io_dim]` shape and stays finite, the carried `SmfState` remains a well-formed
//! SMF, and — since greedy cleaning is deterministic — the same decoded input cleans to the
//! byte-identical tensor twice.

use super::*;
use crate::auto_regressive::generation::{CleanMode, SmfState};
use crate::sampling::DecodeSource;
use crate::song::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, expand_lane, notes_sequence,
};
use midly::TrackEventKind;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Build a REAL 0/1 io stream `[16, seq, io_dim]` (channel 0 = a real parsed lane, the
/// rest silent) — the domain the teacher-forced generation seed feeds.
fn real_io_16ch(outer: &IoConfig, device: &Device) -> (Tensor<3>, usize) {
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), outer);
    let ticks0 = expand_lane(&cn.channels[0].notes, outer, false);
    let seq = ticks0.len();
    let rest = SingleTickNotes::new(outer);

    let lanes: Vec<Tensor<2>> = (0..16)
        .map(|c| {
            let rows: Vec<Tensor<1>> = (0..seq)
                .map(|i| {
                    if c == 0 {
                        ticks0[i].to_tensor(device, outer, false)
                    } else {
                        rest.to_tensor(device, outer, false)
                    }
                })
                .collect();
            Tensor::stack::<2>(rows, 0) // [seq, io]
        })
        .collect();
    (Tensor::stack::<3>(lanes, 0), seq) // [16, seq, io]
}

/// Run a real (tiny) model over the 16-lane stream and return its predicted logits
/// `[16, seq, io_dim]` — the domain the cleaning stage consumes during a free-run.
fn decoded_16ch(outer: &IoConfig, device: &Device) -> (Tensor<3>, usize) {
    let (x, seq) = real_io_16ch(outer, device);
    let cfg = tiny_io_ar_config(outer);
    let model = cfg.init(device);
    // the rollout steps one tick at a time; stack the per-tick predictions back up.
    let mut caches = ar_caches(&cfg, 1, device);
    // the start latents are still due, so the first step emits them ahead of its tick (state
    // only — the logits are always the tick's); this is the `prime`-less half of a rollout.
    let mut cursors = ar_cursors(seq);
    let mut ticks: Vec<Tensor<2>> = Vec::with_capacity(seq);
    for t in 0..seq {
        let tick = x.clone().narrow(1, t, 1).reshape([1, 16 * outer.io_dim()]);
        let (y, c, _chain) = model.step(tick, None, caches, &mut cursors);
        caches = c;
        ticks.push(y.reshape([16, outer.io_dim()]));
    }
    (Tensor::stack::<3>(ticks, 1), seq) // [16, seq, io]
}

/// Clean a decoded tensor with the reconstruction-path arguments (mirrors `reconstruct_song`).
fn clean(
    state: &mut SmfState,
    decoded: Tensor<3>,
    seq: usize,
    outer: &IoConfig,
    rng: &mut ChaCha8Rng,
) -> Tensor<3> {
    let _ = seq;
    state
        .clean_decoded_latents(
            decoded,
            None,
            &[DecodeSource::Greedy], // logits, deterministic faithfulness decode
            CleanMode::Reconstruction,
            1, // batch_size
            outer,
            NoteSequenceConfig::new().quantization,
            rng,
        )
        .0
}

#[test]
fn clean_decoded_latents_preserves_shape_and_stays_finite() {
    let device = Device::default();
    let outer = io_tiny();
    let (decoded, seq) = decoded_16ch(&outer, &device);

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let cleaned = clean(&mut state, decoded, seq, &outer, &mut rng);

    // the cleaned stream keeps the decoder's [16, seq, io] layout and is finite.
    assert_eq!([16, seq, outer.io_dim()], cleaned.dims());
    assert!(all_finite(&cleaned));

    // the carried SmfState is a well-formed SMF (the tempo meta-event seeded at construction
    // survives — the emission never corrupted the track).
    let has_tempo = state.smfs[0].tracks[0]
        .iter()
        .any(|e| matches!(e.kind, TrackEventKind::Meta(midly::MetaMessage::Tempo(_))));
    assert!(
        has_tempo,
        "the seeded tempo event must remain in the emitted track"
    );
}

#[test]
fn greedy_clean_is_deterministic_for_the_same_decoded_input() {
    let device = Device::default();
    let outer = io_tiny();
    let (decoded, seq) = decoded_16ch(&outer, &device);

    // clean the identical decoded tensor twice with fresh state + equal rng seeds.
    let a = clean(
        &mut SmfState::new(1, &NoteSequenceConfig::new()),
        decoded.clone(),
        seq,
        &outer,
        &mut ChaCha8Rng::seed_from_u64(1),
    );
    let b = clean(
        &mut SmfState::new(1, &NoteSequenceConfig::new()),
        decoded,
        seq,
        &outer,
        &mut ChaCha8Rng::seed_from_u64(1),
    );

    let va: Vec<f32> = a.into_data().iter::<f32>().collect();
    let vb: Vec<f32> = b.into_data().iter::<f32>().collect();
    assert_eq!(va, vb, "greedy cleaning must be deterministic");
}

/// Clean a decoded tensor under an explicit decode mode and rng seed — the knob the periodic
/// renders now vary to emit a sampled and an argmax `.mid` of the same span.
fn clean_with(decoded: Tensor<3>, source: DecodeSource, seed: u64, outer: &IoConfig) -> Vec<f32> {
    SmfState::new(1, &NoteSequenceConfig::new())
        .clean_decoded_latents(
            decoded,
            None,
            &[source],
            CleanMode::Reconstruction,
            1,
            outer,
            NoteSequenceConfig::new().quantization,
            &mut ChaCha8Rng::seed_from_u64(seed),
        )
        .0
        .into_data()
        .iter::<f32>()
        .collect()
}

#[test]
fn the_argmax_decode_ignores_the_rng_and_the_sampled_one_does_not() {
    // The contract behind emitting BOTH renders per checkpoint: `Greedy` must be a pure
    // function of the logits (so the `-argmax` sibling is reproducible and, crucially,
    // consumes no draws — which is what lets it be emitted alongside the sampled render
    // without perturbing the rng stream the sampled one has always seen), while `Sampled`
    // must genuinely draw.
    //
    // All-zero logits are the maximum-entropy input: every gate is σ(0) = 0.5 and every
    // softmax uniform, so `Sampled` decides 16 lanes × 4 ticks × 2 fingers of coin flips and
    // agreeing across two seeds is a `~0.5^128` event. `Greedy` reads the same input as
    // "gate 0 ⇒ rest" (the strict threshold) on every cell.
    let outer = io_tiny();
    let seq = 4;
    let zeros = Tensor::<3>::zeros([16, seq, outer.io_dim()], &Device::default());

    assert_eq!(
        clean_with(zeros.clone(), DecodeSource::Greedy, 1, &outer),
        clean_with(zeros.clone(), DecodeSource::Greedy, 9_999, &outer),
        "the argmax decode must not depend on the rng"
    );
    assert_ne!(
        clean_with(zeros.clone(), DecodeSource::Sampled, 1, &outer),
        clean_with(zeros, DecodeSource::Sampled, 9_999, &outer),
        "the sampled decode must actually draw"
    );
}

/// Clean `batch` tiled copies of one decoded tensor, returning the per-copy row blocks.
fn clean_batched(
    decoded: Tensor<3>,
    sources: &[DecodeSource],
    seed: u64,
    outer: &IoConfig,
) -> Vec<Vec<f32>> {
    let batch = sources.len();
    let tiled = Tensor::cat(vec![decoded; batch], 0);
    let (cleaned, _sched) = SmfState::new(batch, &NoteSequenceConfig::new())
        .clean_decoded_latents(
            tiled,
            None,
            sources,
            CleanMode::Reconstruction,
            batch,
            outer,
            NoteSequenceConfig::new().quantization,
            &mut ChaCha8Rng::seed_from_u64(seed),
        );
    (0..batch)
        .map(|b| {
            cleaned
                .clone()
                .narrow(0, b * 16, 16)
                .into_data()
                .iter::<f32>()
                .collect()
        })
        .collect()
}

#[test]
fn a_batched_clean_keeps_its_rows_independent_and_lets_them_decode_differently() {
    // The rollout runs its parallel decodes on the model batch, so one `clean_decoded_latents`
    // call now carries a sampled row and an argmax row of the SAME tick. Two things have to
    // hold for that to be equivalent to separate rollouts:
    //
    //   1. rows are isolated — `prev_more` / `seen_first` / `active_instruments` are all keyed
    //      by batch index, and nothing may leak across;
    //   2. a greedy row is unaffected by a sampled row sharing the call, i.e. the sampled
    //      row's draws do not shift the greedy row's decode.
    //
    // (2) is what lets the `-argmax` render be emitted alongside the sampled one without
    // either changing.
    let device = Device::default();
    let outer = io_tiny();
    let (decoded, _seq) = decoded_16ch(&outer, &device);

    // (1) two greedy rows of identical input decode identically, and match a lone greedy run.
    let solo = clean_with(decoded.clone(), DecodeSource::Greedy, 7, &outer);
    let both = clean_batched(
        decoded.clone(),
        &[DecodeSource::Greedy, DecodeSource::Greedy],
        7,
        &outer,
    );
    assert_eq!(both[0], both[1], "two greedy rows must not diverge");
    assert_eq!(solo, both[0], "a batched greedy row must match a lone one");

    // (2) the greedy row is byte-identical whether or not a sampled row rides with it.
    let mixed = clean_batched(
        decoded,
        &[DecodeSource::Sampled, DecodeSource::Greedy],
        7,
        &outer,
    );
    assert_eq!(
        solo, mixed[1],
        "a sampled row sharing the call must not perturb the greedy row"
    );
}

#[test]
fn generation_mode_cleans_real_io_seed_ticks_deterministically() {
    // The AR rollout's teacher-forced seed path: REAL 0/1 io ticks cleaned under
    // `CleanMode::Generation` (stack-bit timing + Phase-B held-key/stack-bit feedback, and
    // the serialized grammar's one-lane-per-tick freeze) — the mode combination the recon
    // tests above don't touch.
    let device = Device::default();
    let outer = io_tiny();
    let (real, seq) = real_io_16ch(&outer, &device);

    let clean = |rng_seed: u64, input: Tensor<3>| {
        let mut state = SmfState::new(1, &NoteSequenceConfig::new());
        let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);
        state
            .clean_decoded_latents(
                input,
                None,
                &[DecodeSource::RealIo],
                CleanMode::Generation,
                1, // batch_size
                &outer,
                NoteSequenceConfig::new().quantization,
                &mut rng,
            )
            .0
    };

    let a = clean(1, real.clone());
    assert_eq!([16, seq, outer.io_dim()], a.dims());
    assert!(all_finite(&a));

    // real io is decoded greedily by construction — it must never consult the RNG, so
    // DIFFERENT seeds still clean to the byte-identical tensor.
    let b = clean(2, real);
    let va: Vec<f32> = a.into_data().iter::<f32>().collect();
    let vb: Vec<f32> = b.into_data().iter::<f32>().collect();
    assert_eq!(va, vb, "real-io cleaning must be seed-independent");
}

#[test]
fn the_projection_reproduces_the_expansion_tick_for_tick() {
    // The rollout feeds its seed ticks (real 0/1 io, parsed under the production MovingHand
    // layout) through the SAME cleaning stage, and it is the CLEANED tensor — not the seed
    // patch — that the model consumes.
    //
    // Under the serialized grammar that cleaning is a **projection**: the acting lane's row
    // is its previous row with only the named slot re-decoded, and every other lane is a
    // copy the caller carries. So this pins the projection against the expansion that
    // produced the input — apply "previous row + the one named change" down the stream and
    // you must land back on exactly the row `expand_lane` wrote. Anything else and the
    // rollout's own feedback drifts out of the training distribution from tick 1.
    //
    // `two_note_song` is the discriminating case at `note_on_fingers = 2`: key 60 sounds,
    // ends, then key 64 sounds. MovingHand parks 60 on finger0 and gives 64 a fresh finger1
    // (register-ordered); re-deriving the layout here — as a sticky pass does — refills the
    // lowest FREE finger and puts 64 back on finger0.
    let device = Device::default();
    let outer = io_tiny();
    let (real_io, seq) = real_io_16ch(&outer, &device);

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (cleaned, _sched) = state.clean_decoded_latents(
        real_io.clone(),
        None, // real io names its own coordinates — no chained correction to apply
        &[DecodeSource::RealIo], // the seed domain: real 0/1 io, always greedy
        CleanMode::Generation,
        1, // batch_size
        &outer,
        NoteSequenceConfig::new().quantization,
        &mut rng,
    );
    assert_eq!([16, seq, outer.io_dim()], cleaned.dims());

    // Only lane 0 carries anything here, and only on the ticks where it acts — the rest of
    // the tensor is the caller's carried state, not this call's output.
    let width = outer.note_on_width();
    let [on_in, ..] = outer.split(real_io.clone());
    let [on_out, ..] = outer.split(cleaned);
    let expected: Vec<f32> = on_in.narrow(0, 0, 1).into_data().iter::<f32>().collect();
    let actual: Vec<f32> = on_out.narrow(0, 0, 1).into_data().iter::<f32>().collect();
    let acting: Vec<f32> = real_io
        .narrow(2, outer.io_dim() - outer.change_bins() - outer.acting_width(), 1)
        .narrow(0, 0, 1)
        .into_data()
        .iter::<f32>()
        .collect();
    let mut acted = 0usize;
    for t in 0..seq {
        if acting[t] < 0.5 {
            continue;
        }
        acted += 1;
        assert_eq!(
            &expected[t * width..(t + 1) * width],
            &actual[t * width..(t + 1) * width],
            "tick {t}: the projection must land on the row the expansion wrote"
        );
    }
    assert!(acted >= 2, "the song must exercise more than one change");
}
