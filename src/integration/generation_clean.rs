//! The decode and emission pass: [`SmfState::clean_decoded_ticks`] turns model logits or
//! real io into re-feedable io ticks and writes MIDI events into `SmfState`.
//!
//! Under [`CleanMode::Generation`], it applies the legality projection of ADR-0009 so the
//! fed-back io matches the model input language.
//! These tests check shape, finiteness, determinism under greedy decode, RNG isolation across
//! batch rows, and tick-for-tick grid parity with [`pin_schedule_columns`].

use super::*;
use crate::auto_regressive::generation::{
    CleanMode, CondTables, SmfState, TickSchedule, pin_schedule_columns,
};
use crate::sampling::DecodeSource;
use crate::song::instruments::InstrumentIndex;
use crate::song::note_sequence::{
    ChangeSlot, NoteSequenceConfig, SingleTickNotes, expand_lane, notes_sequence,
};
use midly::num::u7;
use midly::TrackEventKind;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Build a real 0/1 io stream `[16, seq, io_dim]` with channel 0 parsed and lanes 1..16 silent.
/// Teacher-forced generation feeds this stream.
fn real_io_16ch(outer: &IoConfig, device: &Device) -> (Tensor<3>, usize) {
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), outer);
    let ticks0 = expand_lane(&cn.channels[0].notes, outer, false);
    let seq = ticks0.len();
    let rest = SingleTickNotes::new(outer);

    let lanes: Vec<Tensor<2>> = (0..16)
        .map(|c| {
            let lane_ticks: Vec<Tensor<1>> = (0..seq)
                .map(|i| {
                    if c == 0 {
                        ticks0[i].to_tensor(device, outer, false)
                    } else {
                        rest.to_tensor(device, outer, false)
                    }
                })
                .collect();
            Tensor::stack::<2>(lane_ticks, 0) // [seq, io]
        })
        .collect();
    (Tensor::stack::<3>(lanes, 0), seq) // [16, seq, io]
}

/// Run a tiny model over the 16-lane stream and return predicted logits `[16, seq, io_dim]`.
/// Free-run decoding passes these logits to [`SmfState::clean_decoded_ticks`].
fn decoded_16ch(outer: &IoConfig, device: &Device) -> (Tensor<3>, usize) {
    let (x, seq) = real_io_16ch(outer, device);
    let cfg = tiny_io_ar_config(outer);
    let model = cfg.init(device);
    // Step one tick at a time and stack the per-tick predictions.
    let mut caches = ar_caches(&model, 1, device);
    // Start latents wait unconsumed, so step 0 emits them ahead of its tick.
    // Logits always correspond to the input tick.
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

/// Clean a decoded tensor using [`CleanMode::Reconstruction`] (mirrors `reconstruct_song`).
fn clean(
    state: &mut SmfState,
    decoded: Tensor<3>,
    seq: usize,
    outer: &IoConfig,
    rng: &mut ChaCha8Rng,
) -> Tensor<3> {
    let _ = seq;
    state
        .clean_decoded_ticks(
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
fn clean_decoded_ticks_preserves_shape_and_stays_finite() {
    let device = Device::default();
    let outer = io_tiny();
    let (decoded, seq) = decoded_16ch(&outer, &device);

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let cleaned = clean(&mut state, decoded, seq, &outer, &mut rng);

    // The cleaned stream keeps `[16, seq, io]` and stays finite.
    assert_eq!([16, seq, outer.io_dim()], cleaned.dims());
    assert!(all_finite(&cleaned));

    // The tempo meta-event seeded at construction stays in the emitted track.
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

    // Clean the same decoded tensor twice with fresh state and equal RNG seeds.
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
    assert_eq!(va, vb, "greedy projection must be deterministic");
}

/// Clean a decoded tensor under an explicit [`DecodeSource`] and RNG seed.
fn clean_with(decoded: Tensor<3>, source: DecodeSource, seed: u64, outer: &IoConfig) -> Vec<f32> {
    SmfState::new(1, &NoteSequenceConfig::new())
        .clean_decoded_ticks(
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
    // `Greedy` must be a pure function of the logits and consume no RNG draws.
    // That lets a render write `-argmax` alongside a sampled render without shifting the
    // sampled RNG stream.
    // `Sampled` must draw from the RNG.
    //
    // All-zero logits give maximum entropy: note gate `σ(0) = 0.5` and uniform softmaxes.
    // `Sampled` flips `16 * 4 * 2 = 128` finger coin flips, so matching two seeds has
    // probability `0.5^128`.
    // `Greedy` treats logit 0 as rest on every finger.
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

/// Clean `batch` tiled copies of one decoded tensor and return per-copy host buffers.
fn clean_batched(
    decoded: Tensor<3>,
    sources: &[DecodeSource],
    seed: u64,
    outer: &IoConfig,
) -> Vec<Vec<f32>> {
    let batch = sources.len();
    let tiled = Tensor::cat(vec![decoded; batch], 0);
    let (cleaned, _sched) = SmfState::new(batch, &NoteSequenceConfig::new()).clean_decoded_ticks(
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
    // A batched rollout decodes a sampled row and an argmax row in one call.
    // Two invariants make a batched call match separate rollouts:
    //
    // 1. State stays isolated per batch index (`prev_more`, `seen_first`, `active_instruments`).
    // 2. A sampled row draws without shifting any greedy row in the same batch.
    let device = Device::default();
    let outer = io_tiny();
    let (decoded, _seq) = decoded_16ch(&outer, &device);

    // Two greedy rows of identical input match each other and a lone greedy run.
    let solo = clean_with(decoded.clone(), DecodeSource::Greedy, 7, &outer);
    let both = clean_batched(
        decoded.clone(),
        &[DecodeSource::Greedy, DecodeSource::Greedy],
        7,
        &outer,
    );
    assert_eq!(both[0], both[1], "two greedy rows must not diverge");
    assert_eq!(solo, both[0], "a batched greedy row must match a lone one");

    // A greedy row stays identical when a sampled row shares the batch.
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
    // Teacher-forced prefix path under `CleanMode::Generation`: stack-bit timing, held-key
    // feedback, and legality projection.
    let device = Device::default();
    let outer = io_tiny();
    let (real, seq) = real_io_16ch(&outer, &device);

    let clean = |rng_seed: u64, input: Tensor<3>| {
        let mut state = SmfState::new(1, &NoteSequenceConfig::new());
        let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);
        state
            .clean_decoded_ticks(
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

    // Real io decodes greedily without consulting the RNG, so distinct seeds give equal outputs.
    let b = clean(2, real);
    let va: Vec<f32> = a.into_data().iter::<f32>().collect();
    let vb: Vec<f32> = b.into_data().iter::<f32>().collect();
    assert_eq!(va, vb, "real-io projection must be seed-independent");
}

#[test]
fn the_projection_reproduces_the_expansion_tick_for_tick() {
    // Under `CleanMode::Generation`, [`SmfState::clean_decoded_ticks`] applies the legality
    // projection: the acting lane takes its prior lane tick and decodes only its named slot.
    // Every other lane keeps its carried io.
    // Applying that projection to `expand_lane` output must reproduce every acting lane tick
    // of `expand_lane` without drift.
    //
    // `two_note_song` tests `MovingHand` at `note_on_fingers = 2`: key 60 sounds and ends, then
    // key 64 sounds.
    // `MovingHand` puts 60 on finger 0 and 64 on finger 1, whereas `Sticky` would reuse
    // finger 0.
    let device = Device::default();
    let outer = io_tiny();
    let (real_io, seq) = real_io_16ch(&outer, &device);

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (cleaned, _sched) = state.clean_decoded_ticks(
        real_io.clone(),
        None, // real io names its own keys, so no chained table applies
        &[DecodeSource::RealIo], // real 0/1 io decodes deterministically
        CleanMode::Generation,
        1, // batch_size
        &outer,
        NoteSequenceConfig::new().quantization,
        &mut rng,
    );
    assert_eq!([16, seq, outer.io_dim()], cleaned.dims());

    // Only lane 0 acts here. Non-acting ticks reflect caller-carried state, not this output.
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
            "tick {t}: the projection must land on the lane tick the expansion wrote"
        );
    }
    assert!(acted >= 2, "the song must exercise more than one change");
}

// --------------------------------------------------------------------------------------
// a named change that moves nothing
// --------------------------------------------------------------------------------------

/// Build one global tick `[16, 1, io_dim]` with `actor` acting on `change`.
fn sched_tick(
    io: &IoConfig,
    lane_ticks: &[SingleTickNotes],
    actor: Option<usize>,
    change: Option<crate::song::note_sequence::ChangeSlot>,
    more: bool,
    device: &Device,
) -> Tensor<3> {
    let io_dim = io.io_dim();
    let mut host = vec![0.0f32; 16 * io_dim];
    for lane in 0..16 {
        let mut tick = lane_ticks[lane].clone();
        tick.change = change.filter(|_| actor == Some(lane));
        tick.write_io_with(
            &mut host[lane * io_dim..(lane + 1) * io_dim],
            io,
            lane == crate::song::instruments::DRUM_LANE,
            crate::song::note_sequence::LaneTickOverlay {
                acting: actor == Some(lane),
                stack_bit: more,
                waiting: false,
            },
        );
    }
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(host, [16, 1, io_dim]),
        device,
    )
}

/// Pass hard-io ticks through [`SmfState::clean_decoded_ticks`] and return their schedules.
fn schedules_of(io: &IoConfig, ticks: &[Tensor<3>]) -> Vec<TickSchedule> {
    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    ticks
        .iter()
        .map(|t| {
            state
                .clean_decoded_ticks(
                    t.clone(),
                    None,
                    &[DecodeSource::RealIo],
                    CleanMode::Generation,
                    1,
                    io,
                    NoteSequenceConfig::new().quantization,
                    &mut rng,
                )
                .1[0]
        })
        .collect()
}

/// Build 16 lane ticks with lane 3 holding an instrument and optionally sounding key 60.
fn tick_with_lane3(io: &IoConfig, sounding: bool) -> Vec<SingleTickNotes> {
    (0..16)
        .map(|lane| {
            let mut t = SingleTickNotes::new(io);
            t.note_on_finger_slots = Some(vec![0usize; io.note_on_fingers]);
            t.note_on_finger_held = Some(vec![0usize; io.note_on_fingers]);
            if lane == 3 {
                t.set_instrument(Some(InstrumentIndex(0)));
                if sounding {
                    t.set_on(u7::new(60));
                    t.note_on_finger_slots = Some(
                        (0..io.note_on_fingers)
                            .map(|f| if f == 0 { 61 } else { 0 })
                            .collect(),
                    );
                }
            }
            t
        })
        .collect()
}

#[test]
fn a_named_change_that_moves_nothing_is_reported_as_a_hold() {
    // The scheduler names a change slot, and that named slot's output heads can draw the
    // value that the slot already holds.
    // `expand_lane` names a finger only when its key moves or it restrikes.
    // Feeding a no-op change back would put the rollout off-distribution.
    // In the grammar, a tick that changes nothing is a hold with `actor: None`.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);
    let sounding = tick_with_lane3(&io, true);

    let ticks = vec![
        // 1. Lane 3 takes its opening turn and sets an instrument (a real change).
        sched_tick(&io, &silent, Some(3), Some(ChangeSlot::Instrument), false, &device),
        // 2. Lane 3 strikes key 60 on finger 0 (a real change).
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), false, &device),
        // 3. Lane 3 names finger 0 again while holding key 60 without restrike (a no-op).
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), false, &device),
    ];
    let got = schedules_of(&io, &ticks);

    assert_eq!(Some(3), got[0].actor, "the opening establishment is a real change");
    assert_eq!(Some(3), got[1].actor, "the strike is a real change");
    assert_eq!(None, got[2].actor, "a change that applies nothing is a hold");
    assert_eq!(None, got[2].change);
}

#[test]
fn a_no_op_change_mid_stack_holds_without_settling_the_musical_step() {
    // Both readings of a mid-stack no-op lie outside the training grid, where `acting = none`
    // and `stack = 1` never appear together.
    // Settling the musical step on a content miss would advance the musical clock too fast.
    // Therefore the tick becomes a hold (`actor: None`) while keeping the model's `more` bit.
    // The stack-runaway guard bounds consecutive continuation holds.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);
    let sounding = tick_with_lane3(&io, true);

    let ticks = vec![
        sched_tick(&io, &silent, Some(3), Some(ChangeSlot::Instrument), false, &device),
        // Open a stack: this tick changes content and sets `more = true`.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), true, &device),
        // This continuation tick moves nothing while keeping `more = true`.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), true, &device),
        // A settled no-op stays settled because the model owns the stack bit.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), false, &device),
    ];
    let got = schedules_of(&io, &ticks);

    assert!(got[1].more, "the stack really was open");
    assert_eq!(Some(3), got[1].actor);
    assert_eq!(None, got[2].actor, "the no-op is a hold");
    assert!(
        got[2].more,
        "a no-op must not settle the musical step: keep the model stack bit"
    );
    assert_eq!(None, got[3].actor);
    assert!(!got[3].more, "…and a settled no-op stays settled");
}

#[test]
fn an_unused_lane_may_still_establish_none_on_its_opening_turn() {
    // One no-content change is valid in the corpus: a lane setting `none` on its opening turn.
    // Its lane tick equals the pre-song io, so a plain diff would treat it as a no-op.
    // The legality projection keeps that opening turn as `actor: Some(lane)`.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);

    let got = schedules_of(
        &io,
        &[
            // Lane 5 establishes `none` on its opening turn, which is a real choice.
            sched_tick(&io, &silent, Some(5), Some(ChangeSlot::Instrument), true, &device),
            // Naming it again after its opening turn moves nothing.
            sched_tick(&io, &silent, Some(5), Some(ChangeSlot::Instrument), true, &device),
        ],
    );
    assert_eq!(Some(5), got[0].actor, "the opening turn is a change even when it is `none`");
    assert_eq!(None, got[1].actor, "a second establishment moves nothing");
}

// --------------------------------------------------------------------------------------
// The named slot decodes under the rule that a named change must move
// --------------------------------------------------------------------------------------

/// Build one global tick of logits `[16, 1, io_dim]`.
/// Every finger rests, no lane holds an instrument, and `actor` names `slot`.
/// Returns the host buffer so callers can edit columns before uploading with `logit_tensor`.
fn logit_tick(io: &IoConfig, actor: usize, slot: usize, more: bool) -> Vec<f32> {
    let io_dim = io.io_dim();
    let (fingers, width) = (io.note_on_fingers, io.note_on_finger_width());
    let restrike_at = io.note_on_width();
    let group_at = restrike_at + fingers;
    let member_at = group_at + io.instrument_group_bins;
    let stack_at = member_at + io.instrument_member_bins;
    let mut host = vec![0.0f32; 16 * io_dim];
    for lane in 0..16 {
        let logits = &mut host[lane * io_dim..(lane + 1) * io_dim];
        for f in 0..fingers {
            logits[f * width] = -3.0; // note gate: this finger rests
            logits[restrike_at + f] = -9.0;
        }
        logits[group_at + crate::song::instruments::GROUP_NONE] = 9.0; // no instrument
        logits[stack_at] = if more { 9.0 } else { -9.0 };
        // Acting categorical outcome 17 is constant 0, so +9 selects a lane and -9 rejects it.
        logits[stack_at + 1] = if lane == actor { 9.0 } else { -9.0 };
        if lane == actor {
            logits[stack_at + 2 + slot] = 9.0;
        }
    }
    host
}

fn logit_tensor(host: &[f32], io: &IoConfig, device: &Device) -> Tensor<3> {
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(host.to_vec(), [16, 1, io.io_dim()]),
        device,
    )
}

/// Point one lane's finger at a pitch class, with an explicit note-gate logit.
fn poke_finger(host: &mut [f32], io: &IoConfig, lane: usize, f: usize, note_gate: f32, pc: usize) {
    let base = lane * io.io_dim() + f * io.note_on_finger_width();
    host[base] = note_gate;
    host[base + io.key_pc_offset() + pc] = 9.0;
}

#[test]
fn a_named_finger_strikes_even_when_its_own_note_gate_would_have_rested() {
    // The scheduler names lane 3 finger 0, while its note gate prefers rest under the rim copy.
    // Because the grammar requires a named slot to move, the legality projection excludes rest
    // and strikes the finger's best key.
    let io = io_tiny();
    let device = Device::default();

    // 1. Lane 3 takes its opening turn and sets an instrument (change slot 0).
    let mut est = logit_tick(&io, 3, 0, false);
    let group_at = 3 * io.io_dim() + io.note_on_width() + io.note_on_fingers;
    est[group_at + crate::song::instruments::GROUP_NONE] = -9.0;
    est[group_at + 1] = 9.0; // non-zero group, and member 0 selects its first program

    // 2. Lane 3 names finger 0 while its note gate still prefers rest.
    let mut strike = logit_tick(&io, 3, 1, false);
    poke_finger(&mut strike, &io, 3, 0, -3.0, 4); // pitch class 4, negative note gate

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut run = |state: &mut SmfState, host: &[f32]| {
        state.clean_decoded_ticks(
            logit_tensor(host, &io, &device),
            None, // no chained tables here
            &[DecodeSource::Greedy],
            CleanMode::Generation,
            1,
            &io,
            NoteSequenceConfig::new().quantization,
            &mut rng,
        )
    };
    let (_, est_sched) = run(&mut state, &est);
    assert_eq!(Some(3), est_sched[0].actor, "the establishment is a real change");

    let (clean, sched) = run(&mut state, &strike);
    assert_eq!(Some(3), sched[0].actor, "a named finger must move, so the tick acts");
    assert_eq!(Some(ChangeSlot::Finger(0)), sched[0].change);

    // Column 0 of finger 0 is the rest sentinel, so an active finger leaves it at 0.0.
    let rest_sentinel = clean.narrow(0, 3, 1).narrow(2, 0, 1).into_scalar::<f32>();
    assert_eq!(
        0.0, rest_sentinel,
        "lane 3 finger 0 must be sounding on the fed-back lane tick"
    );
}

#[test]
fn a_named_change_that_cannot_move_holds_without_touching_the_clock() {
    // Lane 5 sets `none` on its opening turn, so naming its instrument slot again moves nothing.
    // That tick becomes a hold (`actor: None`) while keeping the model's stack bit.
    let io = io_tiny();
    let device = Device::default();
    let est = logit_tick(&io, 5, 0, true); // lane 5's opening turn: `none` with `more = true`

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut run = |state: &mut SmfState, host: &[f32]| {
        state
            .clean_decoded_ticks(
                logit_tensor(host, &io, &device),
                None,
                &[DecodeSource::Greedy],
                CleanMode::Generation,
                1,
                &io,
                NoteSequenceConfig::new().quantization,
                &mut rng,
            )
            .1[0]
    };
    assert_eq!(
        Some(5),
        run(&mut state, &est).actor,
        "establishing `none` is a real decision"
    );
    let got = run(&mut state, &est);
    assert_eq!(None, got.actor, "a second establishment moves nothing, so it is a hold");
    assert!(
        got.more,
        "the hold must not settle the musical step when more is true"
    );
}

#[test]
fn the_named_slots_decode_reads_its_scheduler_correction() {
    // `output_logits` holds the marginal distribution averaged over scheduler choices.
    // `CondTables::named` supplies the logit correction conditioned on the named slot.
    // Here the raw logits and `CondTables::named` disagree so the test checks that `named` wins.
    let io = io_tiny();
    let device = Device::default();
    let io_dim = io.io_dim();
    let (raw_pc, cond_pc) = (4usize, 9usize);

    // Lane 3 sets an instrument, then names finger 0.
    // Raw logits pick `raw_pc`, while `CondTables::named` favors `cond_pc`.
    let mut est = logit_tick(&io, 3, 0, false);
    let group_at = 3 * io_dim + io.note_on_width() + io.note_on_fingers;
    est[group_at + crate::song::instruments::GROUP_NONE] = -9.0;
    est[group_at + 1] = 9.0;
    let mut strike = logit_tick(&io, 3, 1, false);
    poke_finger(&mut strike, &io, 3, 0, -3.0, raw_pc);

    // Correction in finger 0's pitch-class columns of lane 3.
    let mut delta = vec![0.0f32; 16 * io_dim];
    delta[3 * io_dim + io.key_pc_offset() + cond_pc] = 20.0;
    let cond = CondTables {
        octave: Tensor::<4>::zeros(
            [16, io.note_on_fingers, io.key_pc_bins, io.key_octave_bins],
            &device,
        ),
        member: Tensor::<3>::zeros(
            [16, io.instrument_group_bins, io.instrument_member_bins],
            &device,
        ),
        named: Some(Tensor::<3>::from_data(
            burn::tensor::TensorData::new(delta, [16, 1, io_dim]),
            &device,
        )
        .reshape([16, io_dim])),
    };

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut run = |state: &mut SmfState, host: &[f32], cond: Option<&CondTables>| {
        state.clean_decoded_ticks(
            logit_tensor(host, &io, &device),
            cond,
            &[DecodeSource::Greedy],
            CleanMode::Generation,
            1,
            &io,
            NoteSequenceConfig::new().quantization,
            &mut rng,
        )
    };
    // Read the active pitch class of lane 3 finger 0.
    let held_pc = |clean: &Tensor<3>, io: &IoConfig| -> usize {
        let block: Vec<f32> = clean
            .clone()
            .narrow(0, 3, 1)
            .narrow(2, io.key_pc_offset(), io.key_pc_bins)
            .into_data()
            .iter::<f32>()
            .collect();
        block
            .iter()
            .position(|&v| v > 0.5)
            .expect("the named finger must be sounding")
    };

    // With `CondTables::named`, `cond_pc` wins.
    run(&mut state, &est, Some(&cond));
    let (clean, sched) = run(&mut state, &strike, Some(&cond));
    assert_eq!(Some(3), sched[0].actor);
    assert_eq!(cond_pc, held_pc(&clean, &io), "the correction decides the key");

    // Without `CondTables::named`, the raw logits pick `raw_pc`.
    let mut bare = SmfState::new(1, &NoteSequenceConfig::new());
    let bare_cond = CondTables {
        named: None,
        ..cond
    };
    run(&mut bare, &est, Some(&bare_cond));
    let (clean, _) = run(&mut bare, &strike, Some(&bare_cond));
    assert_eq!(
        raw_pc,
        held_pc(&clean, &io),
        "the marginal alone decodes the raw logits"
    );
}

#[test]
fn a_lanes_opening_turn_reads_its_scheduler_correction_too() {
    // Many lanes in the corpus never sound, so the marginal instrument logits prefer `none`.
    // On a lane's opening turn, reading that marginal without `CondTables::named` would pick
    // `none` for every lane.
    // Therefore `CondTables::named` applies on the opening turn too.
    // Generation skips only the no-op exclusion there, because `none` is a valid opening choice.
    let io = io_tiny();
    let device = Device::default();
    let io_dim = io.io_dim();
    let group_at = io.note_on_width() + io.note_on_fingers;

    // Lane 3's opening turn, where raw logits prefer `none`.
    let est = logit_tick(&io, 3, 0, false);
    assert_eq!(
        9.0, est[3 * io_dim + group_at + crate::song::instruments::GROUP_NONE],
        "the fixture's raw logits must prefer `none`, or this test proves nothing"
    );

    // The named correction selects group 1 for the opening turn.
    let mut delta = vec![0.0f32; 16 * io_dim];
    delta[3 * io_dim + group_at + 1] = 20.0;
    let cond = |named: bool| CondTables {
        octave: Tensor::<4>::zeros(
            [16, io.note_on_fingers, io.key_pc_bins, io.key_octave_bins],
            &device,
        ),
        member: Tensor::<3>::zeros(
            [16, io.instrument_group_bins, io.instrument_member_bins],
            &device,
        ),
        named: named.then(|| {
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(delta.clone(), [16, 1, io_dim]),
                &device,
            )
            .reshape([16, io_dim])
        }),
    };

    let establish = |cond: &CondTables| -> Vec<midly::TrackEvent<'static>> {
        let mut state = SmfState::new(1, &NoteSequenceConfig::new());
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        state.clean_decoded_ticks(
            logit_tensor(&est, &io, &device),
            Some(cond),
            &[DecodeSource::Greedy],
            CleanMode::Generation,
            1,
            &io,
            NoteSequenceConfig::new().quantization,
            &mut rng,
        );
        state.smfs[0].tracks[0].clone()
    };
    let programs = |track: &[midly::TrackEvent<'static>]| -> Vec<u8> {
        track
            .iter()
            .filter_map(|e| match e.kind {
                TrackEventKind::Midi {
                    message: midly::MidiMessage::ProgramChange { program },
                    ..
                } => Some(program.as_int()),
                _ => None,
            })
            .collect()
    };

    assert_eq!(
        1,
        programs(&establish(&cond(true))).len(),
        "with the correction the lane establishes an instrument on its opening turn"
    );
    // Without the correction, the marginal chooses `none` and emits no program change.
    assert!(
        programs(&establish(&cond(false))).is_empty(),
        "raw logits alone establish no instrument"
    );
}

// --------------------------------------------------------------------------------------
// Rollout feedback against the training grid
// --------------------------------------------------------------------------------------

#[test]
fn the_rollout_feedback_reproduces_the_aligned_grid_tick_for_tick() {
    // The rollout loop (clean, freeze, and feed back) runs on real io as a perfect oracle.
    // Every fed-back column must match the training grid tick for tick.
    // This checks the carried store (frozen lanes keep prior io), [`pin_schedule_columns`],
    // the lead-in, and multi-tick musical steps.
    // `restruck_pair_song` exercises the restrike pulse: a frozen lane keeps its pulse within
    // the musical step, and a waiting lane clears it at the next musical step.
    let device = Device::default();
    let io = io_tiny();
    for (name, song) in [
        ("two_note", two_note_song()),
        ("chord_plus_single", chord_plus_single_song()),
        ("restruck_pair", restruck_pair_song()),
    ] {
        let song = aligned(song, &io);
        let len = song.t_global();
        let io_dim = io.io_dim();
        let grid = song.window_io(0, len, &io); // [tick][lane][io]

        // Seed the carried store with `pre_song_io`: all fingers rest, no instrument, lead-in bit.
        let mut carried = {
            let mut null = SingleTickNotes::new(&io);
            null.stack_bit = io.opening_lead_in;
            let mut pre_song_io = vec![0.0f32; io_dim];
            null.write_io(&mut pre_song_io, &io, false);
            pre_song_io.repeat(LANES)
        };

        let mut state = SmfState::new(1, &NoteSequenceConfig::new());
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        // Rollout musical-step clock driven by the grid stack bit.
        let mut prev_more = false;
        let mut restrikes = 0usize;
        for t in 0..len {
            let new_musical_step = [!prev_more];
            prev_more = grid[t * LANES * io_dim + stack_at(&io)] > 0.5;
            let tick = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    grid[t * LANES * io_dim..(t + 1) * LANES * io_dim].to_vec(),
                    [LANES, 1, io_dim],
                ),
                &device,
            );
            let (clean, schedules) = state.clean_decoded_ticks(
                tick,
                None,
                &[DecodeSource::RealIo],
                CleanMode::Generation,
                1,
                &io,
                NoteSequenceConfig::new().quantization,
                &mut rng,
            );
            // Freeze: every lane except the actor feeds back its stored io.
            let frozen: Vec<bool> = (0..LANES).map(|l| schedules[0].actor != Some(l)).collect();
            let keep: Vec<f32> = frozen.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            let mask = Tensor::<1>::from_floats(keep.as_slice(), &device).reshape([LANES, 1, 1]);
            let stored = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(carried.clone(), [LANES, 1, io_dim]),
                &device,
            );
            let merged = stored * mask.clone() + clean * (mask.neg() + 1.);
            let pinned = pin_schedule_columns(
                merged,
                &schedules,
                &frozen,
                &new_musical_step,
                1,
                &io,
                &device,
            );
            carried = pinned.into_data().iter::<f32>().collect();

            let want = &grid[t * LANES * io_dim..(t + 1) * LANES * io_dim];
            restrikes += want
                .chunks(io_dim)
                .map(|lane_io| {
                    lane_io[io.note_on_width()..io.note_on_width() + io.note_on_fingers]
                        .iter()
                        .filter(|&&v| v > 0.5)
                        .count()
                })
                .sum::<usize>();
            for (i, (&got, &expected)) in carried.iter().zip(want).enumerate() {
                assert_eq!(
                    expected, got,
                    "{name}: tick {t}, lane {}, column {} disagrees with the grid io",
                    i / io_dim,
                    i % io_dim,
                );
            }
        }
        assert!(len > LANES, "{name}: the span must reach past the opening lead-in");
        assert_eq!(
            name == "restruck_pair",
            restrikes > 0,
            "{name}: only restruck_pair may carry a restrike bit"
        );
    }
}

/// The io column index of the stack bit of a lane tick.
fn stack_at(io: &IoConfig) -> usize {
    io.io_dim() - io.change_bins() - io.acting_width() - io.stack_width()
}
