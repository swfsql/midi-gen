//! Default configs for the io autoregressor. Split into a model config
//! (`ar-model_config.json`) and a training config (`ar-training_config.json`), matching the
//! burn-mamba-style CLI load-or-init flow.
//!
//! The **io layout lives in the training config** ([`io`]) and the model config's layout
//! fields are sourced from it at launch (`ar_launch`), so the two can never drift.
//!
//! The binary uses these configs on the first launch of a run, and writes them into the run
//! directory. Each relaunch reads them back from there. Each `Mamba3Config` field is set here
//! explicitly, so no default of burn-mamba decides the block of a run.

use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::burn_stack::utils::{CosineAnnealingLr, Lr};
use burn_mamba::prelude::*;
use midi_gen::auto_regressive::model::IoArConfig;
use midi_gen::auto_regressive::train::TrainingConfig;
use midi_gen::song::corpus::LaneOrder;
use midi_gen::song::io::{FingerLayout, IoConfig};
use midi_gen::song::note_sequence::NoteSequenceConfig;
use midi_gen::train_harness::RunConfig;

pub const N_SONGS: usize = 415;

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_weight_decay(0.1)
        // Norm-based clipping: rescales the whole gradient instead of saturating each
        // component, so direction survives a spike. 1.0 is the conventional setting.
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// The Mamba-3 block. Every field is set here, so a change upstream cannot change what a
/// run trains.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(384) // d_model: the residual stream width
        // The width of each head's SSM state. Even, because the rotation pairs its dimensions.
        .with_state_rank(224)
        // d_inner = expand · d_model = 384: no widening inside the block.
        .with_expand(1)
        // nheads = d_inner / per_head_dim = 384 / 32 = 12.
        .with_per_head_dim(32)
        // One B/C group, shared by all 12 heads.
        .with_ngroups(1)
        // MIMO: 4 parallel B/C rank channels per head.
        .with_mimo_rank(4)
        // One recurrence step per tick (stock Mamba-3). More micro-steps multiply the cost of
        // the recurrence.
        .with_micro_steps(1)
        // The trapezoid's β tap reads the previous tick: the stock lag-1 rule. At one
        // micro-step the other patterns either equal it or switch the trapezoid off.
        .with_tap_pattern(TapPattern::HorizontalCarryOver)
        // Each head's decay is projected from the tick (stock Mamba-3), not computed by a
        // Kalman filter.
        .with_gain(Gain::Projected)
        // The initial κ of a Kalman gain. No effect here: the gain is `Projected`.
        .with_kalman_kappa_init(1e-2)
        // No tropical (max-plus) register beside the state.
        .with_tropical(Tropical::None)
        // Every parameter of a layer is held once: this stack applies each layer once.
        .with_untied(Vec::new())
        // A ∈ (−∞, −a_floor]: A never reaches 0, so no head becomes a pure integrator.
        .with_a_floor(1e-4)
        // The initial Δ (step size) of each head is log-uniform in [dt_min, dt_max], so the
        // heads start on a spread of timescales…
        .with_dt_min(1e-3)
        .with_dt_max(0.1)
        // …and a draw below this floor is raised to it. No effect here: dt_min is above it.
        .with_dt_init_floor(1e-4)
        // The runtime clamp of Δ after its softplus: one tick takes a step size of at most 10.
        .with_dt_limit((0., 10.))
        // A bias on the block's own in_proj and out_proj. The per-layer MLP follows this flag
        // too.
        .with_has_proj_bias(true)
        // Rotate every B/C dimension of the state (full RoPE).
        .with_rotation_fraction(1.0)
        // A per-head gated RMSNorm before out_proj, in place of the plain SiLU gate.
        .with_has_outproj_norm(true)
        // The abelian 2-D rotation (the Mamba-3 RoPE). `Quaternion4D` is the non-abelian one.
        .with_rotation(RotationKind::Complex2D)
        // One unit of Δ may turn a head's state by up to 2π (a full turn), so a half-turn
        // sits inside tanh's range, where it still has a gradient. Taken on purpose: the code
        // before the burn-mamba bump behaved as 1.0, which puts the half-turn on tanh's
        // asymptote, and every run up to ALL-039 trained that way.
        .with_rotation_range(2.0)
        // The SISO kernels. No effect at mimo_rank 4: only the general MIMO branch runs.
        .with_siso_specialization(true)
        .with_siso_specialization_decode(true)
}

/// The io layout + the loss weights of the output heads — the data-side source of truth.
pub fn io() -> IoConfig {
    IoConfig::new()
        // Note gate + chained which-note head. The note gate (active-finger detection) carries the
        // silence-suppression strength; the which-note factors train undiluted at 1.
        .with_note_gate_pos_weight(1.)
        // …and spend that weight on CHANGE rather than on ON: a falling edge (the finger
        // sounded last tick, rests now) counts as a positive too. The pos-weight's negatives
        // otherwise lump held rests — abundant and free under the rim copy — with releases,
        // which are rare, real work, and the one case the rim copy argues against; an onset was
        // carrying 8× the gradient of the release mirroring it. 86 of one window's 181
        // changed lane-ticks are falling edges against 90 onsets. `false` is the A/B control.
        .with_note_gate_weight_covers_releases(true)
        // `P(pitch class) · P(octave | pitch class)` on melodic lanes — the two `−log` terms
        // add up to the joint key NLL, so equal weights keep that sum honest.
        .with_note_pc_loss_weight(1.)
        .with_note_octave_loss_weight(1.)
        // The drum lane's flat vocabulary instead of those two. A third of the corpus's note
        // events land here, and its keys name sounds rather than pitches, so it gets its own
        // knob.
        .with_note_drum_key_loss_weight(1.)
        // `P(group) · P(member | group)`, masked where the group is no-instrument.
        .with_instrument_member_loss_weight(1.)
        // Restrike: up-weight the rare re-strike positives so the output head doesn't collapse to
        // all-zero (which would merge repeated notes / drum rolls). Watch `restrike_recall`.
        .with_restrike_pos_weight(6.0)
        .with_restrike_loss_weight(1.0)
        // Stack bit: the same collapse guard for the serialization flag (positives are only
        // the continuation ticks of a multi-change musical step). Watch `stack_recall`.
        .with_stack_pos_weight(6.0)
        .with_stack_loss_weight(1.0)
        // The serialized grammar's scheduler: `P(which lane moves next)` — one 17-way
        // categorical read across the 16 lanes' `acting` columns plus a "nothing moves"
        // reference — chained with `P(which of its slots | that lane)`. Full weight, on par
        // with the instrument group: generation reads the first output head to decide which lane is
        // even allowed to change, and copies the other fifteen verbatim, so a miss there is
        // not a wrong column but a tick handed to the wrong lane. Watch `schedule/acc`'s
        // `moving` series — `all` is dominated by the `none` class and sits high for free.
        .with_acting_loss_weight(1.0)
        .with_change_loss_weight(1.0)
        .with_finger_layout(FingerLayout::MovingHand)
        // Opening lead-in: the 16 instrument establishments serialized one lane per tick, so
        // the opening arrangement is an autoregressive chain rather than 16 marginals drawn
        // from one state. Costs `LANES` ticks per song. What supervises the opening TICK is
        // the model's start latents (`start_latents`), not this. `false` is the A/B control.
        .with_opening_lead_in(true)
        // Changed-tick-weighted loss: most ticks are holds, which the rim copy
        // reproduces for free, so a uniform per-tick mean would spend the gradient on
        // already-solved ticks. 4× re-concentrates it on onsets / releases / restrikes /
        // stack sub-changes / instrument changes. Folded into every output head's weighted mean, so
        // the total loss scale is preserved — only the per-tick shares shift.
        .with_changed_tick_loss_weight(4.0)
}

/// The default model config.
pub fn model_config() -> IoArConfig {
    IoArConfig::new(12, block_config())
        // The scan options of the training forward: the recomputing serial SSD path (it saves
        // memory in the backward), on the single-SSD pathway (about half the training memory
        // of double-SSD). The chunk length 96 is what burn-mamba's optimum gave this block at
        // the pin ALL-039 trained on (√(224 · 32) ≈ 84, rounded up to a multiple of 32), so
        // runs keep that chunking. These move speed and VRAM; the values and the gradients
        // move only by float rounding.
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated)
                .with_chunk_len(Some(96))
                .with_pathway(Pathway::SingleSsd),
        )
        // the layout is re-sourced from `io()` at launch; this keeps the standalone config
        // valid before that.
        .with_io_layout(&io())
        // One coordinate alphabet shared across all 8 fingers AND all 16 lanes: pitch
        // class / octave / drum-key structure is learned once from every strike in the
        // corpus instead of 8× over. Without it the factored split still leaves 12 pitch
        // classes and 11 octaves PER FINGER, and MovingHand's register bands mean finger 0
        // never sees a high octave and finger 7 never a low one — those cells stay near
        // init. 48 of the 88 coordinate columns; the compression IS the sharing, so it must
        // stay strictly below 88.
        .with_finger_factor_dim(Some(48))
        // Interaction capacity of the two chained heads. Zero-init, so training starts at
        // the plain independent product and pays weight decay for every departure from it;
        // the rank caps how many correction patterns each chained head can keep. Full would be 132
        // for octaves and 144 for members, so these are real caps — and pure model knobs,
        // since the io is byte-identical at every setting.
        .with_octave_cond_rank(Some(16))
        .with_member_cond_rank(Some(8))
        // One io alphabet shared across the 16 lane slots on both rims; lane identity stays
        // in `in_proj` / `early_out_proj`'s per-lane columns. `None` = dense (safer, ~4× the
        // rim parameters) if the bottleneck under-fits.
        .with_lane_factor_dim(Some(256))
        .with_lane_out_dim(Some(256))
        // ---- weight ties (see the `tie_*` docs; each is its own A/B knob) ----
        // Tie each shared alphabet's output map to its embedding, so a coordinate — and an io
        // feature — has ONE direction, trained by every occurrence of it as an input AND as a
        // target. Weights only: each output map keeps its own bias and one learnable output
        // scale (the input side reads hard 0/1 io, the output side emits logits).
        .with_tie_finger_alphabet(true)
        .with_tie_lane_alphabet(true)
        // The state rim stays UNTIED: tying `early_out_proj` to `in_proj` ties the read/write
        // subspace of the state across the whole Mamba stack, which is a much stronger claim
        // than tying a vocabulary. Its own A/B, so a regression is attributable.
        .with_tie_rims(false)
        // The rim gates move off the shared state onto each lane's own query: one projection shared
        // across the 16 lanes (~5k params instead of ~123k) instead of 16 lanes each learning
        // their own temporal-vs-rim-copy policy. Lane identity still enters — through the query.
        .with_rim_gate_from_query(true)
        // Addressing × decoding for the per-lane state rim, the answer to `LaneOrder::Random`
        // making the 15 non-drum lanes exchangeable (⇒ their per-lane rim blocks are 15 copies
        // of the same statistics): all 16 lanes write into and read out of ONE 128-wide
        // subspace of the state, and lane identity is only the address that picks a lane's
        // part out of it. Watch for under-fitting — this bottlenecks BOTH rims, so a whole
        // 16-lane tick is summed into 128 numbers before it enters the state. `None` is the
        // A/B control; 384 (= d_model) is the invertible case the assert rejects.
        .with_lane_address_rank(Some(256))
        // The rim copy: "the next tick repeats this one" is a fixed affine map of
        // the input, so holds and freezes are correct from training step 0 and the temporal
        // path owes only the changed ticks. Load-bearing — see the model docs.
        .with_rim_copy(true)
        .with_rim_copy_scale_init(6.0)
        .with_rim_copy_combiner(false)
        // The rectified veto, read off each lane's own query (see `IoArConfig::silence_veto`).
        .with_silence_veto(true)
        // The scheduler → content chain: a zero-init correction added to the logits of the ONE
        // slot `acting` × `change` names. The scheduler and the content heads are drawn off the
        // logits of one tick with nothing tying them together, so the content head answered a
        // marginal ("will finger f sound next tick?" — "it holds", 15 lanes in 16) where
        // generation reads a conditional ("given finger f is the change, what does it change
        // to?"). HAR-036 measured 88 of 248 teacher-forced change ticks decoding a named slot
        // that moves nothing. Same idiom as the octave / member chains, one level up; `false`
        // is the A/B control, which leaves the decode-time legality projection carrying it alone.
        .with_named_cond(true)
        .with_prev_to_out(false)
        // The seedless bootstrap: 4 learnable `d_model` start latents opening every sequence, below
        // `in_proj`. The last one's output predicts grid tick 0, so the song's opening is a
        // supervised target instead of a handed-over null tick, and a free-run starts from
        // exactly what training's first window starts from. `0` is the A/B control.
        .with_start_latents(4)
        // Per-layer SwiGLU feed-forward sub-block (burn-mamba's `GatedMlp`), off by default:
        // the mixer-only stack is what every result so far was measured on, so this is its own
        // A/B. `Some(d_ff)` costs `3 · d_model · d_ff` params per layer — at 12 layers /
        // d_model 384 the conventional `2 · d_model` would be ~13M, so check VRAM before
        // enabling.
        .with_mlp_dim(Some(768))
        // .with_residuals(ResidualsConfig::Standard)
        .with_multi_gate_streams(4)
        .with_clock(midi_gen::song::clock::ClockConfig::new().with_enabled(true))
}

/// The default training config.
pub fn training_config() -> TrainingConfig {
    let warmup = 50;
    // Learning-rate schedule: linear warmup → cosine decay. `total_training_steps` is in
    // training steps (one per window), a tunable decay horizon rather than an exact run length.
    let lr = Lr::CosineAnnealing(
        CosineAnnealingLr::new(400_000)
            .with_max_lr(2e-4)
            .with_min_lr(4e-5)
            .with_warmup_training_steps(warmup),
    );

    TrainingConfig::new(NoteSequenceConfig::new(), io(), adam_w())
        // Shared run-lifecycle knobs (see `RunConfig`). RAM-leak mitigation:
        // `max_runtime_secs` finalizes gracefully every 2h (right after a checkpoint) so an
        // outer `while` loop relaunches a fresh process; state resumes from the latest
        // checkpoint. `checkpoint_secs` must stay below it.
        .with_run(
            RunConfig::new()
                .with_num_epochs(N_SONGS * 10 * 8 * 3) // 99600
                .with_batch_size(1)
                .with_lr(lr)
                .with_randomize_seed(true)
                .with_checkpoint_secs(1200) // 20 min
                .with_max_runtime_secs(Some(7200)) // 2h
                // A file name in the `--corpus` directory.
                .with_sample_song_file(Some("runescape-harmony.mid".into())),
        )
        .with_window_ticks(256 + 128)
        .with_max_consecutive_windows(60)
        .with_frontier_threshold(0.90)
        // Up-weight note-carrying channel-ticks against the abundant silence (which is still
        // trained, just not dominant).
        .with_active_channel_loss_weight(1.)
        // …and count the tick a lane RELEASES on as note-carrying, so the end of a note is
        // weighted like its start (`4 × 10` either way) instead of falling to the silence
        // floor. It is the cell the rim copy argues against and `note_gate_pos_weight`
        // biases away from, it is what a stuck note in free-running generation looks like,
        // and it is where HAR-030's frontier sat pinned one lane-tick short. `false` is the
        // A/B control.
        .with_active_weight_covers_releases(true)
        // Redraw which lane slot each MIDI channel takes on every visit to a song (drums
        // stay pinned to lane 9 — the io layout keys drum-ness off that index alone).
        // `Sorted`, the previous behavior, ordered lanes by instrument program value, which
        // is exactly what the opening lead-in establishes per lane: lane index was a
        // monotone code for the answer the instrument head is supervised on, and silent
        // lanes clustered at the top. `Random` takes both shortcuts away, so the group /
        // register must come from the io. Free to run — the corpus is re-parsed each pass
        // anyway. `Sorted` is the A/B control.
        .with_lane_order(LaneOrder::Random)
        // Both counts are ticks of actual SONG: the opening lead-in's 16 establishment
        // ticks are teacher-forced on top of the seed, not taken out of it.
        .with_sample_seed_ticks(32) // real song ticks before the sample free-runs
        .with_sample_max_ticks(1024) // ticks generated after the seed
        .with_sample_teacher_forced(true)
}
