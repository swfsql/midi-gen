//! The generation cleaning stage: [`SmfState::clean_decoded_ticks`] turns the model's raw
//! per-tick output into the canonical, re-feedable "clean" tick stream (and emits MIDI into
//! the carried `SmfState`). It is the stateful heart of the rollout's predict→clean→feed-back
//! loop — and, since the cleaned tick IS the next input, the seam where the model's output
//! language must match its input language exactly.
//!
//! Rather than assert specific emitted notes (whose note-gate×key polarity is subtle), we pin the
//! robust contract on a real (tiny) model output: the cleaned tensor keeps the
//! `[16, seq, io_dim]` shape and stays finite, the carried `SmfState` remains a well-formed
//! SMF, and — since greedy cleaning is deterministic — the same decoded input cleans to the
//! byte-identical tensor twice.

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

/// Build a REAL 0/1 io stream `[16, seq, io_dim]` (channel 0 = a real parsed lane, the
/// rest silent) — the domain the teacher-forced generation seed feeds.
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

/// Run a real (tiny) model over the 16-lane stream and return its predicted logits
/// `[16, seq, io_dim]` — the domain the cleaning stage consumes during a free-run.
fn decoded_16ch(outer: &IoConfig, device: &Device) -> (Tensor<3>, usize) {
    let (x, seq) = real_io_16ch(outer, device);
    let cfg = tiny_io_ar_config(outer);
    let model = cfg.init(device);
    // the rollout steps one tick at a time; stack the per-tick predictions back up.
    let mut caches = ar_caches(&model, 1, device);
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
    // The contract behind emitting BOTH renders per checkpoint: `Greedy` must be a pure
    // function of the logits (so the `-argmax` sibling is reproducible and, crucially,
    // consumes no draws — which is what lets it be emitted alongside the sampled render
    // without perturbing the rng stream the sampled one has always seen), while `Sampled`
    // must genuinely draw.
    //
    // All-zero logits are the maximum-entropy input: every note gate is σ(0) = 0.5 and every
    // softmax uniform, so `Sampled` decides 16 lanes × 4 ticks × 2 fingers of coin flips and
    // agreeing across two seeds is a `~0.5^128` event. `Greedy` reads the same input as
    // "note gate 0 ⇒ rest" (the strict threshold) on every cell.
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
    // The rollout runs its parallel decodes on the model batch, so one `clean_decoded_ticks`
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
    // Under the serialized grammar that cleaning is a **projection**: the acting lane tick
    // is its previous lane tick with only the named slot re-decoded, and every other lane is a
    // copy the caller carries. So this pins the projection against the expansion that
    // produced the input — apply "previous lane tick + the one named change" down the stream
    // and you must land back on exactly the lane tick `expand_lane` wrote. Anything else and the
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
    let (cleaned, _sched) = state.clean_decoded_ticks(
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
            "tick {t}: the projection must land on the lane tick the expansion wrote"
        );
    }
    assert!(acted >= 2, "the song must exercise more than one change");
}

// --------------------------------------------------------------------------------------
// a named change that moves nothing
// --------------------------------------------------------------------------------------

/// One global tick of hard io: `[16, 1, io_dim]`, lane `actor` acting on `change`, every
/// lane's content taken from `lane_ticks`.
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

/// Feed a sequence of hard-io ticks through the generation cleaner, returning each tick's
/// resolved schedule.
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

/// The lane ticks of one tick for the scenarios below: lane 3 instrumented, optionally
/// sounding key 60.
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
    // The scheduler names a slot and that slot\'s own output heads name a value, and nothing stops
    // the second draw landing on the value the slot already holds. `expand_lane` never emits
    // such a tick — a finger is only named when its key moves or it restrikes — so feeding
    // one back would put the model on a lane tick the corpus does not contain.
    //
    // In the data\'s terms a tick that moves nothing IS a hold, and holds are exactly the
    // ticks with no actor. So the cleaner must report `actor: None`, whatever was drawn.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);
    let sounding = tick_with_lane3(&io, true);

    let ticks = vec![
        // 1. lane 3 takes its opening turn and establishes an instrument — a real change.
        sched_tick(&io, &silent, Some(3), Some(ChangeSlot::Instrument), false, &device),
        // 2. lane 3 strikes key 60 on finger 0 — a real change.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), false, &device),
        // 3. lane 3 is named on finger 0 again, but finger 0 already holds key 60 and does
        //    not restrike: the named change applies nothing.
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
    // The dangerous half, and the one the fix inverts. Both readings of a mid-stack no-op are
    // off-distribution: `acting = none` WITH `stack = 1` never co-occurs on the grid (`align`
    // tiles a musical step completely with its `Σᵢ cᵢ` change-ticks, so a tick with no actor
    // is always a one-tick musical step), and settling the musical step instead lets a CONTENT
    // miss rewrite the CLOCK.
    //
    // The second is far more expensive, because content misses are not rare. HAR-036 settled,
    // and its free run spent 220 musical steps on 256 ticks against the grid's 131 — the song
    // raced past at ~1.6× with most of its events dropped. So the musical step keeps the
    // model's own "more coming" and only the actor is dropped; the runaway guard still bounds
    // a run of them.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);
    let sounding = tick_with_lane3(&io, true);

    let ticks = vec![
        sched_tick(&io, &silent, Some(3), Some(ChangeSlot::Instrument), false, &device),
        // open a stack: this tick really changes something AND says more is coming.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), true, &device),
        // …and the continuation moves nothing, while still claiming `more`.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), true, &device),
        // a settled no-op stays settled — the bit is the model's either way.
        sched_tick(&io, &sounding, Some(3), Some(ChangeSlot::Finger(0)), false, &device),
    ];
    let got = schedules_of(&io, &ticks);

    assert!(got[1].more, "the stack really was open");
    assert_eq!(Some(3), got[1].actor);
    assert_eq!(None, got[2].actor, "the no-op is a hold");
    assert!(
        got[2].more,
        "a no-op must not settle the musical step: the stack bit is the model's answer about \
         TIMING and the miss was about CONTENT"
    );
    assert_eq!(None, got[3].actor);
    assert!(!got[3].more, "…and a settled no-op stays settled");
}

#[test]
fn an_unused_lane_may_still_establish_none_on_its_opening_turn() {
    // The one no-content change the corpus DOES contain, and the exception the downgrade
    // above must not swallow: a lane whose instrument is `none` still takes its lead-in turn,
    // because "this lane is unused" is part of the opening arrangement the model chooses.
    // Its lane tick is identical to the pre-turn lane tick, so a naive "did anything move?" test
    // reads it as a no-op.
    let io = io_tiny();
    let device = Device::default();
    let silent = tick_with_lane3(&io, false);

    let got = schedules_of(
        &io,
        &[
            // lane 5 never sounds and establishes `none` — a real decision, not a hold.
            sched_tick(&io, &silent, Some(5), Some(ChangeSlot::Instrument), true, &device),
            // …but naming it AGAIN, once its turn is spent, moves nothing.
            sched_tick(&io, &silent, Some(5), Some(ChangeSlot::Instrument), true, &device),
        ],
    );
    assert_eq!(Some(5), got[0].actor, "the opening turn is a change even when it is `none`");
    assert_eq!(None, got[1].actor, "a second establishment moves nothing");
}

// --------------------------------------------------------------------------------------
// the named slot is decoded under "a named change moves something"
// --------------------------------------------------------------------------------------

/// One global tick of hand-built **logits**, `[16, 1, io_dim]`. Every finger of every lane
/// rests (a negative note gate, no key named), no lane holds an instrument, and `actor`/`slot`
/// name one lane's change. Returned as the host buffer so a test can poke the few columns
/// its case is about; `logit_tensor` uploads it.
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
        // the acting categorical's 17th outcome is a constant 0, so ±9 names / rejects a lane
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
    // The regression this whole change is about, end to end. The scheduler names lane 3's
    // finger 0; that finger's note gate prefers rest, which is what the structural rim copy pins
    // every holding finger to and is why HAR-036 discarded three quarters of its own changes.
    // The grammar says a named change moves, so the projection must decode the slot from its
    // MOVING outcomes and the tick must come out as a real event.
    let io = io_tiny();
    let device = Device::default();

    // 1. lane 3 takes its opening turn and establishes an instrument (change slot 0).
    let mut est = logit_tick(&io, 3, 0, false);
    let group_at = 3 * io.io_dim() + io.note_on_width() + io.note_on_fingers;
    est[group_at + crate::song::instruments::GROUP_NONE] = -9.0;
    est[group_at + 1] = 9.0; // some real group; member 0 is its first program

    // 2. lane 3's finger 0 is named — with the note gate still saying "rest".
    let mut strike = logit_tick(&io, 3, 1, false);
    poke_finger(&mut strike, &io, 3, 0, -3.0, 4); // pitch class 4, note gate shut

    let mut state = SmfState::new(1, &NoteSequenceConfig::new());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut run = |state: &mut SmfState, host: &[f32]| {
        state.clean_decoded_ticks(
            logit_tensor(host, &io, &device),
            None, // no chained tables: the octave head reads its own logits here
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

    // …and the cleaned lane tick really sounds: the io's column 0 is the REST sentinel, so an
    // active finger leaves it at 0.
    let rest_sentinel = clean.narrow(0, 3, 1).narrow(2, 0, 1).into_scalar::<f32>();
    assert_eq!(
        0.0, rest_sentinel,
        "lane 3 finger 0 must be sounding on the fed-back lane tick"
    );
}

#[test]
fn a_named_change_that_cannot_move_holds_without_touching_the_clock() {
    // The residual, and the half of the fix that keeps a CONTENT miss from rewriting the
    // CLOCK. Lane 5 established `none` on its opening turn, so naming its instrument slot
    // again moves nothing — the tick is a hold. Its stack bit is the model's own answer about
    // TIMING and must survive a miss about CONTENT.
    let io = io_tiny();
    let device = Device::default();
    let est = logit_tick(&io, 5, 0, true); // lane 5's opening turn: `none`, "more coming"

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
    assert_eq!(None, got.actor, "a second establishment moves nothing — a hold");
    assert!(
        got.more,
        "…and the hold must not settle the musical step: the model said more was coming"
    );
}

#[test]
fn the_named_slots_decode_reads_its_scheduler_correction() {
    // The other end of the same chain. `output_logits` returns the MARGINAL — "what will this
    // slot's value be", averaged over which slot the scheduler picks — and the correction that
    // answers "given this slot is the one that changes" arrives separately, in `CondTables`.
    // A decode that reads the raw logits and forgets the correction is measuring a marginal,
    // silently and plausibly; here the two disagree on purpose, and the correction must win.
    let io = io_tiny();
    let device = Device::default();
    let io_dim = io.io_dim();
    let (raw_pc, cond_pc) = (4usize, 9usize);

    // lane 3 establishes an instrument, then its finger 0 is named. The raw logits point the
    // finger at `raw_pc`; the named correction points it at `cond_pc`, harder.
    let mut est = logit_tick(&io, 3, 0, false);
    let group_at = 3 * io_dim + io.note_on_width() + io.note_on_fingers;
    est[group_at + crate::song::instruments::GROUP_NONE] = -9.0;
    est[group_at + 1] = 9.0;
    let mut strike = logit_tick(&io, 3, 1, false);
    poke_finger(&mut strike, &io, 3, 0, -3.0, raw_pc);

    // …and the correction, in the named finger's own columns of lane 3.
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
    // the pitch class of whatever lane 3's finger 0 ended up holding.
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

    // with the correction: the harder pitch class wins.
    run(&mut state, &est, Some(&cond));
    let (clean, sched) = run(&mut state, &strike, Some(&cond));
    assert_eq!(Some(3), sched[0].actor);
    assert_eq!(cond_pc, held_pc(&clean, &io), "the correction decides the key");

    // without it, the same logits decode their own raw preference — so the assertion above is
    // really about the correction and nothing else.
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
    // The lead-in is the one place the instrument marginal is actively misleading, and the
    // one place the correction was originally skipped. A quarter of the corpus's lane slots
    // never sound, so "what does this lane hold" answers `none` for everybody — and reading
    // that marginal on a lane's OPENING turn establishes nothing, on any lane, ever. HAR-037's
    // teacher-forced renders came out with zero `ProgramChange` events and therefore zero
    // notes, while its free run (which teacher-forces the lead-in from real io) looked fine.
    //
    // So the correction applies on the first turn as well; only the "must differ from what
    // you hold" exclusion is withheld there, because a lane whose opening choice is `none` is
    // making a real choice.
    let io = io_tiny();
    let device = Device::default();
    let io_dim = io.io_dim();
    let group_at = io.note_on_width() + io.note_on_fingers;

    // lane 3's opening turn. The raw logits want `none` — the marginal — by a wide margin.
    let est = logit_tick(&io, 3, 0, false);
    assert_eq!(
        9.0, est[3 * io_dim + group_at + crate::song::instruments::GROUP_NONE],
        "the fixture's raw logits must prefer `none`, or this test proves nothing"
    );

    // …and the correction says: you are establishing NOW, take group 1.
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
    // …and without it the marginal wins and the lane is `none` for the rest of the song,
    // which is what silenced the render.
    assert!(
        programs(&establish(&cond(false))).is_empty(),
        "the raw logits alone establish nothing — that is the failure being pinned"
    );
}

// --------------------------------------------------------------------------------------
// the rollout's feedback against the grid it was trained on
// --------------------------------------------------------------------------------------

#[test]
fn the_rollout_feedback_reproduces_the_aligned_grid_tick_for_tick() {
    // The whole predict → clean → freeze → feed-back loop, run on REAL io so the model side
    // is a perfect oracle: what comes back must be the grid, cell for cell. This is the
    // contract that makes a free run in-distribution at all — the rollout never feeds the
    // grid, it feeds what this loop rebuilds, so any column that drifts here is a column the
    // model would see off-distribution from tick 1.
    //
    // It covers what the per-lane projection test cannot: the freeze store (only the acting
    // lane tick is refreshed, the other fifteen carry over), the scheduler-column overlay
    // (`pin_schedule_columns`, the generation twin of `LaneTickOverlay`), the opening lead-in, and
    // a musical step wide enough to serialize across lanes.
    //
    // The restrike PULSE is in scope and `restruck_plus_single` is here for it: the grid keeps
    // a lane's bit on the settled tick it froze on and drops it once the lane is merely waiting
    // out a later musical step, and `pin_schedule_columns` reproduces that from the other side by
    // expiring the pulse at each musical-step boundary. Both readings used to be wrong in
    // opposite directions and the disagreement was invisible to every other test.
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

        // the rollout's carried store, seeded with the pre-song io exactly as `rollout` does
        // (`pre_song_io`): all-rest, no instrument, and the lead-in's stack bit.
        let mut carried = {
            let mut null = SingleTickNotes::new(&io);
            null.stack_bit = io.opening_lead_in;
            let mut pre_song_io = vec![0.0f32; io_dim];
            null.write_io(&mut pre_song_io, &io, false);
            pre_song_io.repeat(LANES)
        };

        let mut state = SmfState::new(1, &NoteSequenceConfig::new());
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        // the rollout's musical-step clock, run off the grid's own stack bits.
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
            // the freeze: everyone but this tick's actor re-feeds their stored io.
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
                    "{name}: tick {t}, lane {}, io column {} — the fed-back io must BE the grid io",
                    i / io_dim,
                    i % io_dim,
                );
            }
        }
        assert!(len > LANES, "{name}: the span must reach past the opening lead-in");
        assert_eq!(
            name == "restruck_pair",
            restrikes > 0,
            "{name}: only the re-articulating song may carry a restrike bit — otherwise the \
             pulse rule above is not being exercised at all"
        );
    }
}

/// The io column index of the stack bit of a lane tick.
fn stack_at(io: &IoConfig) -> usize {
    io.io_dim() - io.change_bins() - io.acting_width() - io.stack_width()
}
