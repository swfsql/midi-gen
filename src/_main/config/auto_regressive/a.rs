//! The experiment config of the io autoregressor: a model config (`ar-model_config.json`)
//! and a training config (`ar-training_config.json`). The split matches the load-or-init flow
//! of the burn-mamba CLI.
//!
//! The **io layout is in the training config** ([`io`]). At launch, `ar_launch` copies it into
//! the layout fields of the model config, so the two cannot drift apart.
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

/// The number of songs in the corpus. The epoch count of [`training_config`] is a multiple of
/// it.
pub const N_SONGS: usize = 415;

/// The AdamW optimizer of the training: a cautious weight decay of 0.1, and a gradient clip by
/// norm.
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
        // The width of the state of each head. Even, because the rotation pairs its dimensions.
        .with_state_rank(224)
        // d_inner = expand · d_model = 384: no widening inside the block.
        .with_expand(1)
        // nheads = d_inner / per_head_dim = 384 / 32 = 12.
        .with_per_head_dim(32)
        // One B/C group, shared by all 12 heads.
        .with_ngroups(1)
        // MIMO: 4 parallel B/C rank channels for each head.
        .with_mimo_rank(4)
        // One micro-step for each tick (stock Mamba-3). More micro-steps multiply the cost of
        // the recurrence.
        .with_micro_steps(1)
        // The β tap of the trapezoid reads the previous tick: the stock lag-1 rule. At one
        // micro-step, each other pattern either equals it or disables the trapezoid.
        .with_tap_pattern(TapPattern::HorizontalCarryOver)
        // The decay of each head is a projection of the tick (stock Mamba-3), not the output
        // of a Kalman filter.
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
        // One unit of Δ may turn the state of a head by up to 2π (a full turn). Thus a half
        // turn sits inside the range of tanh, where it still has a gradient. At 1.0, the half
        // turn sits on the asymptote of tanh.
        .with_rotation_range(2.0)
        // The SISO kernels. No effect at mimo_rank 4: only the general MIMO branch runs.
        .with_siso_specialization(true)
        .with_siso_specialization_decode(true)
}

/// The io layout and the loss weights of the output heads: the source of truth of the data
/// side.
pub fn io() -> IoConfig {
    IoConfig::new()
        // The note gate and the chained which-note output heads. The positive weight of the
        // note gate (which detects the active fingers) holds the strength of the silence
        // suppression. At 1, the note-gate BCE is plain. The which-note factors train only on
        // the active fingers, at weight 1.
        .with_note_gate_pos_weight(1.)
        // …and spend that weight on CHANGE, not on ON. A falling edge (the finger sounded at
        // the last tick and rests now) also counts as a positive. Without it, the negatives of
        // the positive weight put the held rests (abundant, and free under the rim copy)
        // together with the releases. A release is rare and real work, and it is the one case
        // that the rim copy opposes. Then an onset carries `note_gate_pos_weight`× the
        // gradient of the release that mirrors it.
        //
        // In one window, 86 of the 181 changed lane ticks are falling edges, against 90
        // onsets. At `note_gate_pos_weight` 1, the two weights are equal, so this knob has no
        // effect. `false` is the A/B control.
        .with_note_gate_weight_covers_releases(true)
        // On the melodic lanes: `P(pitch class) · P(octave | pitch class)`. The sum of the two
        // `−log` terms is the joint key NLL, so equal weights keep that sum equal to the joint
        // NLL.
        .with_note_pc_loss_weight(1.)
        .with_note_octave_loss_weight(1.)
        // The flat vocabulary of the drum lane, in place of those two. A third of the note
        // events of the corpus are on this lane, and its keys name sounds, not pitches. So it
        // has its own knob.
        .with_note_drum_key_loss_weight(1.)
        // `P(group) · P(member | group)`, masked where the group is "no instrument".
        .with_instrument_member_loss_weight(1.)
        // Restrike: up-weight the rare restrike positives, so that the output head does not
        // collapse to all zeros. A collapse would merge repeated notes and drum rolls. Watch
        // the `recall` series of `bit/restrike`.
        .with_restrike_pos_weight(6.0)
        .with_restrike_loss_weight(1.0)
        // Stack bit: the same guard against the collapse. Its positives are only the
        // continuation ticks of a musical step with more than one change. Watch the `recall`
        // series of `bit/stack`.
        .with_stack_pos_weight(6.0)
        .with_stack_loss_weight(1.0)
        // The scheduler of the stacked grammar: `P(which lane moves next)`, chained with
        // `P(which of its change slots | that lane)`. The first is one 17-way categorical over
        // the `acting` columns of the 16 lanes and a "nothing moves" reference.
        //
        // Full weight, equal to the instrument group. Generation reads the first output head to
        // select the one lane that can change, and copies the other fifteen as they are. So a
        // miss there is not a wrong column: it gives the tick to the wrong lane. Watch the
        // `moving` series of `schedule/acc`. The `none` class dominates `all`, so `all` is high
        // for free.
        .with_acting_loss_weight(1.0)
        .with_change_loss_weight(1.0)
        .with_finger_layout(FingerLayout::MovingHand)
        // The lead-in: each lane names its instrument in its turn, one lane for each tick.
        // Thus the opening arrangement is an autoregressive chain, not 16 marginals from one
        // state. It costs `LANES` ticks for each song. The first tick is the target of the
        // start latents of the model (`start_latents`), not of the lead-in. `false` is the A/B
        // control.
        .with_opening_lead_in(true)
        // The changed-tick loss weight. Most ticks are holds, and the rim copy gives them for
        // free. So a uniform mean over the ticks would spend the gradient on solved ticks. 4×
        // moves the gradient to the onsets, releases, restrikes, changes inside a stack and
        // instrument changes. Each output head folds it into its weighted mean, so the total
        // loss scale stays the same. Only the shares of the ticks move.
        .with_changed_tick_loss_weight(4.0)
}

/// The default model config.
pub fn model_config() -> IoArConfig {
    IoArConfig::new(12, block_config())
        // The scan options of the training forward. The serial SSD path recomputes in the
        // backward, which saves memory. The single-SSD pathway takes about half the training
        // memory of the double-SSD one. These options change the speed and the VRAM. They
        // change the values and the gradients only by float rounding.
        //
        // The chunk length 96 is the optimum of an earlier burn-mamba pin for this block:
        // √(224 · 32) ≈ 84, rounded up to a multiple of 32. The fixed value keeps that
        // chunking for all runs.
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated)
                .with_chunk_len(Some(96))
                .with_pathway(Pathway::SingleSsd),
        )
        // At launch, `ar_launch` sets the layout again from the training config. This call
        // keeps the config valid before that.
        .with_io_layout(&io())
        // The finger alphabet: one coordinate alphabet for all 8 fingers AND all 16 lanes.
        // The model learns the pitch-class, octave and drum-key structure once from each
        // strike of the corpus, not 8 times. 48 of the 88 coordinate columns. The compression
        // IS the sharing, so the value must stay strictly below 88.
        //
        // Without it, the factored split still leaves 12 pitch classes and 11 octaves PER
        // FINGER. The register bands of MovingHand mean that finger 0 never sees a high octave
        // and finger 7 never sees a low one. Those cells stay near init.
        .with_finger_factor_dim(Some(48))
        // The interaction capacity of the two chained heads. It starts at zero, so training
        // starts at the plain independent product, and weight decay acts against each
        // departure from it. The rank caps the number of correction patterns that each chained
        // head can keep. The full rank is 132 for the octaves and 144 for the members, so these
        // are real caps. They are pure model knobs: the io is the same, byte for byte, at each
        // setting.
        .with_octave_cond_rank(Some(16))
        .with_member_cond_rank(Some(8))
        // The lane alphabet: one io alphabet for the 16 lanes, on both rims. The identity of a
        // lane stays in the per-lane columns of `in_proj` and `early_out_proj`. `None` is
        // dense (safer, about 4× the rim parameters), for when the bottleneck under-fits.
        .with_lane_factor_dim(Some(256))
        .with_lane_out_dim(Some(256))
        // ---- The weight ties. Each tie is its own A/B knob (see the `tie_*` docs). ----
        //
        // Tie the output map of each shared alphabet to its embedding. Thus a coordinate and
        // an io feature each have ONE direction, which each occurrence as an input AND as a
        // target trains. Only the weights tie. Each output map keeps its own bias and one
        // learnable output scale (the input side reads hard 0/1 io, and the output side gives
        // logits).
        .with_tie_finger_alphabet(true)
        .with_tie_lane_alphabet(true)
        // The state rim stays UNTIED. A tie of `early_out_proj` to `in_proj` ties the read and
        // write subspace of the state across the whole Mamba stack. That is a much stronger
        // claim than the tie of a vocabulary. It is its own A/B, so a regression has one cause.
        .with_tie_rims(false)
        // The rim gates read the query of each lane, not the shared state. One projection
        // serves the 16 lanes (about 5k params, against about 123k). Without it, each of the 16
        // lanes learns its own policy between the temporal path and the rim copy. The identity
        // of the lane still enters, through the query.
        .with_rim_gate_from_query(true)
        // Addressing × decoding for the per-lane state rim. `LaneOrder::Random` makes the 15
        // non-drum lanes exchangeable, so their per-lane rim blocks are 15 copies of the same
        // statistics. Here, all 16 lanes write into and read from ONE 256-wide subspace of the
        // state. The identity of a lane is only the address that selects its part of it.
        //
        // Watch for under-fitting: this is a bottleneck on BOTH rims. The model sums a whole
        // 16-lane tick into 256 numbers before it enters the state. `None` is the A/B control.
        // 384 (= d_model) is the invertible case, which the assert refuses.
        .with_lane_address_rank(Some(256))
        // The rim copy. "The next tick repeats this one" is a fixed affine map of the input.
        // So the holds and the frozen lanes are correct from the first training step, and the
        // temporal path must predict only the changed ticks. Load-bearing: see the model docs.
        .with_rim_copy(true)
        .with_rim_copy_scale_init(6.0)
        .with_rim_copy_combiner(false)
        // The rectified veto. Each lane reads it from its own query (see
        // `IoArConfig::silence_veto`).
        .with_silence_veto(true)
        // The chain from the scheduler to the content: a correction, zero at init, that adds
        // to the logits of the ONE named slot (`acting` × `change`). Without it, the scheduler
        // and the content output heads read the logits of one tick with no tie between them.
        // Then the content output head answers a marginal ("does finger f sound at the next
        // tick?": "it holds", for 15 lanes in 16). But generation reads a conditional ("finger
        // f is the change: what does it change to?").
        //
        // Without it, 88 of 248 teacher-forced changed ticks decoded a named slot that moves
        // nothing. It is the idiom of the octave and member chains, one level up. `false` is
        // the A/B control: then only the legality projection of the decode does this work.
        .with_named_cond(true)
        .with_prev_to_out(false)
        // The start latents: 4 learnable `d_model` vectors open each sequence, below
        // `in_proj`. The output at the last one predicts grid tick 0. Thus the first tick of the
        // song is a supervised target. A free run starts from the same start latents as the
        // first window of training. `0` is the A/B control.
        .with_start_latents(4)
        // The feed-forward part of each layer: a SwiGLU gated MLP (burn-stack's `GatedMlp`).
        // Its default is off (`None`), and the stack without it is the A/B control.
        // `Some(d_ff)` costs `3 · d_model · d_ff` params for each layer. At 12 layers and
        // d_model 384, the conventional `2 · d_model` (this value) is about 10.6M params, so
        // watch the VRAM.
        .with_mlp_dim(Some(768))
        // Multi-Gate Residuals over 4 streams (see `IoArConfig::residuals`). The plain
        // additive skip, `ResidualsConfig::Standard`, is the A/B control.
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
        // The shared knobs of the run lifecycle (see `RunConfig`). Against the RAM leak,
        // `max_runtime_secs` stops the run cleanly every 2h (right after a checkpoint). Then an
        // outer `while` loop starts a new process, and the state resumes from the latest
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
        // The loss weight of the note-carrying lane ticks, against the silent ones at weight 1.
        // The silence still trains. The weight only keeps it from dominating. At 1, the weight
        // is uniform, and the trainer applies no lane weight.
        .with_active_channel_loss_weight(1.)
        // …and count the tick on which a lane RELEASES as note-carrying. Thus the end of a note
        // has the weight of its start, not the weight of the silence. The rim copy opposes this
        // lane tick, and `note_gate_pos_weight` biases the note gate away from it. A stuck note
        // in a free run looks like a miss on it.
        //
        // A measured frontier stayed one lane tick short on such a tick. At
        // `active_channel_loss_weight` 1, this knob has no effect. `false` is the A/B control.
        .with_active_weight_covers_releases(true)
        // At each visit to a song, draw the lane of each MIDI channel again. Channel 9 stays in
        // lane 9, because the io layout tells the drums by that index alone.
        //
        // `Sorted` orders the lanes by the program of the instrument, which is what the lead-in
        // names for each lane. Under `Sorted`, the lane index is a monotone code for the target
        // of the instrument output head. Also, the lanes with no notes collect at the top.
        // `Random` removes both shortcuts, so the group and the register must come from the io.
        // It costs nothing, because each pass parses the corpus again. `Sorted` is the A/B
        // control.
        .with_lane_order(LaneOrder::Random)
        // Both counts are ticks of real SONG. The sample teacher-forces the 16 ticks of the
        // lead-in in addition to the prefix, not as a part of it.
        .with_sample_seed_ticks(32) // the real song ticks that the sample teacher-forces first
        .with_sample_max_ticks(1024) // the ticks that the free run generates after the prefix
        .with_sample_teacher_forced(true)
}
