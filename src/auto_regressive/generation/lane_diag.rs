//! **`--lane-diag`: the lane-identity dump.**
//!
//! Writes one teacher-forced span's raw per-lane logits and targets to disk so questions about
//! *lane identity* can be answered offline, in Python, without spending a CUDA run per
//! hypothesis. Read-only with respect to everything else: it loads a trained checkpoint and
//! writes four arrays, and touches no part of the model, the trainer or the render path.
//!
//! # What it answers
//!
//! `BACKLOG.md` open item 1: the per-lane read maps are converging on a shared component, which
//! should show up behaviourally as "several lanes predict the same thing" — the audible
//! symptom being several lanes' melodic content collapsing onto one. The static weight
//! coherence (`scripts/bpk_read.py`) is the *mechanism*; this is the *effect*.
//!
//! **Why the logits are enough, and no query dump is needed.** A lane's temporal content is
//! `y_c = expand_fingers(lane_out(q_c))` and BOTH maps are shared across lanes, so two similar
//! queries necessarily produce similar temporal logits — logit coherence is query coherence
//! pushed through one fixed linear map.
//!
//! **The catch, which the analysis has to handle.** The final logits also carry the structural
//! rim copy, `β ⊙ logit_view(io_t[c])`, which is a function of *lane c's own input io* and is
//! therefore strongly lane-specific whatever the queries do. Raw cross-lane logit similarity
//! would UNDERSTATE a collapse. The clean way around it needs no model change: compare lanes
//! whose **input io is identical at that tick** (any two lanes resting with no instrument —
//! abundant, since ~26% of lane slots never sound). There the copy term cancels exactly, so all
//! that is left in the difference is the temporal path. `scripts/lane_diag.py` does that.
//!
//! # Span, and what teacher-forcing can and cannot show
//!
//! Exactly the span the periodic renders use — `sample_seed_ticks + sample_max_ticks` ticks of
//! actual song, on the fixed sample song at `LaneOrder::Sorted` — so the dump explains the
//! `.mid` files already scored by `scripts/midi_stat.py`. It is one chunked forward
//! (`super::chunked_span`), the same call training makes over a window, with the timing taken
//! from the real grid: every input tick is real, so no decode is involved anywhere.
//!
//! **Teacher-forcing bounds what this can see, but not as tightly as it first appears.** The
//! audible symptom — lane A's melody migrating onto lane B and staying there — is a free-run
//! one: here every lane is handed its own correct input every tick, so no lane can *drift*
//! into another's part. What does survive is the **seed** of that drift, a single-tick leak,
//! and it is plainly measurable: on HAR-034 a holding lane's argmax false-positive rate is
//! `0.148%` on ticks where another lane onsets against **exactly `0.000%`** where none does,
//! and 82% of those leaked notes carry the pitch class the other lane just struck (chance
//! 10%). So this dump measures the per-tick **propensity**; the free-run renders show what
//! feedback then does with it.
//!
//! The **free-run dump** closes the gap and is written alongside it, into `lane-diag-free/`.
//! It is the same rollout the `generation-*.mid` renders use — captured from inside that loop
//! ([`super::RolloutCapture`](crate::auto_regressive::generation::RolloutCapture)) rather
//! than re-run, so it cannot disagree with them on timing, cleaning or the per-lane freeze. Its `targets.npy` is not the song: it holds the model's own
//! **committed** tick, which is what later ticks were actually conditioned on. Every question
//! the teacher-forced analysis asks then re-asks itself against the model's own timeline —
//! which is the only way to see a leak *persist*, since nothing corrects it there.
//!
//! # The chain tables ship with it
//!
//! The rim's octave and member segments are the chain's FIRST factor only
//! (`IoAr::output_logits` returns them unconditioned); the correction that finishes them is
//! selected by an outcome the forward does not have. That correction is not a rounding term —
//! it is where the REGISTER decision lives, so an octave argmax read off the raw segment
//! scores the octave *marginal* (measured at 53% against a true 100%). The whole correction
//! table therefore goes in the dump, and the analysis applies it exactly as `regression_loss`
//! and the sampler do.

use super::{GenerationConfig, build_aligned_seed_patches, chunked_span, real_grid_timing};
use crate::auto_regressive::model::{IoAr, IoArConfig, LANES};
use crate::auto_regressive::train::TrainingConfig;
use crate::cli::AppArgs;
use crate::song::corpus::{LaneOrder, smf_to_channels_notes};
use crate::song::io::IoConfig;
use burn::prelude::*;
use burn_mamba::burn_stack::utils::ClassCursors;
use midly::Smf;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Run the dump. Writes `lane-diag/{logits,targets,octave_cond,member_cond}.npy` +
/// `meta.json` under the artifacts dir.
pub fn lane_diag(
    model_config: IoArConfig,
    training_config: &TrainingConfig,
    device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let io = training_config.io.clone();
    let io_dim = io.io_dim();

    let song_file = training_config
        .run
        .sample_song_file
        .as_ref()
        .expect("lane-diag needs run.sample_song_file (the fixed sample song)");
    let song_file_path = app_args.corpus().join(song_file);
    let bytes = std::fs::read(&song_file_path)?;
    // The path as text, for `meta.json`.
    let song_path = &*song_file_path.to_string_lossy();
    let smf = Smf::parse(&bytes)?.make_static();
    // `Sorted`, like the periodic renders: reproducible without the run seed, so this dump is
    // comparable to the `.mid` files in the same artifacts dir. The rng is never drawn from at
    // this order.
    let song = smf_to_channels_notes(
        smf,
        &training_config.note_sequence_config,
        &io,
        LaneOrder::Sorted,
        &mut ChaCha8Rng::seed_from_u64(0),
    );

    let model: IoAr = app_args
        .load_model(&model_config, &device)
        .expect("no trained model found in the artifacts directory");
    log::info!("lane-diag: model loaded");

    // The render span, in ticks of actual song (the lead-in rides on top, as always).
    let ticks = training_config.sample_seed_ticks + training_config.sample_max_ticks;
    let real = build_aligned_seed_patches(&song, &io, ticks, &device);
    let total = real.len();
    assert!(total >= 2, "lane-diag needs at least one input tick");
    log::info!("lane-diag: {total} grid ticks ({ticks} song ticks + lead-in)");

    let gen_config = GenerationConfig::new(
        model_config.clone(),
        training_config.note_sequence_config.clone(),
        io.clone(),
    )
    .with_batch_size(1);

    // Timing from the real grid: every input tick is real, so the decoded stack bits are never
    // consulted and the clock is exactly the grid's own (see CLAUDE.md §Diagnostics).
    let change_idx = io_dim - io.change_bins();
    let acting_idx = change_idx - io.acting_width();
    let timing = real_grid_timing(&real, total, acting_idx - io.stack_width(), acting_idx);
    let mut cursors = ClassCursors::stream();
    let (logits, chain) = chunked_span(
        &model,
        &gen_config,
        &real,
        &timing.musical_step_pos,
        &mut cursors,
        &device,
    );

    // `chunked_span` flattens each `[LANES, 1, io_dim]` tick into one lane-major vector, so the
    // width index is `lane · io_dim + k` and this reshape is the layout, not a transpose.
    let logits_tli = logits.reshape([total, LANES, io_dim]);
    // Targets are the same real ticks: input `t` is answered at output `t`, and output 0 is the
    // primed prediction of grid tick 0.
    let targets_tli = Tensor::cat(real[..total].to_vec(), 1)
        .swap_dims(0, 1)
        .reshape([total, LANES, io_dim]);

    // The rim's logits are UNCONDITIONED: the octave and member segments are the chain's FIRST
    // factor only, and their second factor is finished by a correction that depends on an
    // outcome the forward does not have (see `IoAr::output_logits`). Reading an octave argmax
    // off the raw segment therefore reads the octave *marginal*, not the model's prediction —
    // measured at 53% against a true 100%, because the correction is where the register
    // decision actually lives. So the whole correction table ships with the dump and the
    // analysis applies it, exactly as the loss and the sampler do.
    // The same applies to the scheduler → content chain (`IoArConfig::named_cond`): the raw
    // logits carry only the marginal, and the delta that answers "given this slot is the one that
    // changes" is a separate term. It ships too — masked to nothing here, since the slot it
    // belongs to is whichever one the analysis is asking about.
    let (oct_tbl, mem_tbl, named_tbl) = model.cond_tables(&chain, total * LANES);
    let (f, pc, oct) = (io.note_on_fingers, io.key_pc_bins, io.key_octave_bins);
    let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);

    let out_dir = app_args.artifacts_path.join("lane-diag");
    std::fs::create_dir_all(&out_dir)?;
    write_npy(&out_dir.join("logits.npy"), logits_tli, &[total, LANES, io_dim])?;
    write_npy(
        &out_dir.join("targets.npy"),
        targets_tli,
        &[total, LANES, io_dim],
    )?;
    // `cond_tables` lane ticks are `(tick, lane)`-major, matching the reshape above.
    write_npy(
        &out_dir.join("octave_cond.npy"),
        oct_tbl.reshape([total * LANES * f * pc * oct]),
        &[total, LANES, f, pc, oct],
    )?;
    write_npy(
        &out_dir.join("member_cond.npy"),
        mem_tbl.reshape([total * LANES * groups * members]),
        &[total, LANES, groups, members],
    )?;
    if let Some(named) = named_tbl {
        write_npy(
            &out_dir.join("named_cond.npy"),
            named.reshape([total * LANES * io_dim]),
            &[total, LANES, io_dim],
        )?;
    }
    write_meta(&out_dir, &io, total, song_path, "teacher-forced")?;
    log::info!("lane-diag: wrote {out_dir:?}");

    free_run_dump(
        &model,
        &model_config,
        training_config,
        &song,
        &device,
        app_args,
        song_path,
    )
}

/// The **free-run** half: the same rollout the `generation-*.mid` renders use, captured from
/// inside it ([`super::RolloutCapture`]) so it cannot disagree with them.
///
/// Writes `lane-diag-free/` with the same `logits.npy` shape plus:
/// - `targets.npy` — **not the song**. It is the model's own CLEANED tick, which is what later
///   ticks were conditioned on and therefore the only thing a free-run analysis can compare
///   against; past the seed the song's timeline and the model's have diverged.
/// - `predicted.npy` `[ticks]` — `1.0` where the tick is the model's own, `0.0` over the
///   teacher-forced seed.
///
/// **No correction tables here, deliberately.** The chain is finished host-side by the sampler
/// during the rollout, so the *decoded* lane ticks already carry the conditioned outcome; the raw
/// logits' octave/member segments are still the unfinished first factor and must not be
/// argmax'd (see [`IoAr::output_logits`]). Every free-run question — does a leak happen, does it
/// persist, does a lane drain — is a question about the decoded lane ticks, and the one thing
/// read off the logits is the note-gate column, which the chain never touches.
#[allow(clippy::too_many_arguments)]
fn free_run_dump(
    model: &IoAr,
    model_config: &IoArConfig,
    training_config: &TrainingConfig,
    song: &crate::song::note_sequence::ChannelsNotes,
    device: &Device,
    app_args: &AppArgs,
    song_path: &str,
) -> crate::Result<()> {
    let io = training_config.io.clone();
    let io_dim = io.io_dim();
    // Exactly the render's shape: `sample_seed_ticks` of real song (plus the lead-in on top)
    // teacher-forced, then `sample_max_ticks` of free run.
    let seed = build_aligned_seed_patches(song, &io, training_config.sample_seed_ticks, device);
    let gen_config = GenerationConfig::new(
        model_config.clone(),
        training_config.note_sequence_config.clone(),
        io.clone(),
    )
    .with_batch_size(1)
    // ONE song: `items` defaults to 10 and `rollout` loops over it, which would concatenate ten
    // trajectories into the capture (and write ten `.mid`s).
    .with_items(1)
    .with_max_ticks(training_config.sample_max_ticks)
    .with_seed(training_config.run.seed);

    let total = seed.len() + training_config.sample_max_ticks;
    let mut capture = super::RolloutCapture::default();
    // One decode, sampled — the render a listener hears, and the one the symptom lives in.
    let outputs = [(crate::sampling::DecodeSource::Sampled, "generation")];
    let out_dir = app_args.artifacts_path.join("lane-diag-free");
    std::fs::create_dir_all(&out_dir)?;
    let mut rng = ChaCha8Rng::seed_from_u64(training_config.run.seed);
    super::rollout(
        Some(model),
        &gen_config,
        device,
        super::Rollout {
            real_ticks: &seed,
            feed_real: seed.len(),
            emit_real: seed.len(),
            total,
            outputs: &outputs,
        },
        &out_dir,
        &mut rng,
        Some(&mut capture),
    );

    assert_eq!(total, capture.predicted.len());
    assert_eq!(total * LANES * io_dim, capture.logits.len());
    assert_eq!(total * LANES * io_dim, capture.decoded.len());
    let host = |v: Vec<f32>, n: usize| -> Tensor<1> {
        Tensor::<1>::from_data(burn::tensor::TensorData::new(v, [n]), device)
    };
    write_npy(
        &out_dir.join("logits.npy"),
        host(capture.logits, total * LANES * io_dim),
        &[total, LANES, io_dim],
    )?;
    write_npy(
        &out_dir.join("targets.npy"),
        host(capture.decoded, total * LANES * io_dim),
        &[total, LANES, io_dim],
    )?;
    write_npy(
        &out_dir.join("predicted.npy"),
        host(capture.predicted, total),
        &[total],
    )?;
    write_meta(&out_dir, &io, total, song_path, "free-run")?;
    log::info!(
        "lane-diag: wrote {out_dir:?} ({} seed ticks + {} free-run)",
        seed.len(),
        training_config.sample_max_ticks
    );
    Ok(())
}

/// The layout sidecar both dumps carry, so the analysis never has to guess an offset.
fn write_meta(
    out_dir: &std::path::Path,
    io: &IoConfig,
    ticks: usize,
    song_path: &str,
    mode: &str,
) -> crate::Result<()> {
    let [pc, oct, drum] = [io.key_pc_bins, io.key_octave_bins, io.drum_key_bins];
    let meta = format!(
        "{{\n  \"mode\": \"{mode}\",\n  \"ticks\": {ticks},\n  \"lanes\": {LANES},\n  \
         \"io_dim\": {},\n  \"fingers\": {},\n  \"finger_width\": {},\n  \
         \"key_pc_bins\": {pc},\n  \"key_octave_bins\": {oct},\n  \"drum_key_bins\": {drum},\n  \
         \"instrument_group_bins\": {},\n  \"instrument_member_bins\": {},\n  \
         \"stack_width\": {},\n  \"acting_width\": {},\n  \"change_bins\": {},\n  \
         \"drum_lane\": {},\n  \"lane_order\": \"Sorted\",\n  \
         \"song\": \"{song_path}\"\n}}\n",
        io.io_dim(),
        io.note_on_fingers,
        io.note_on_finger_width(),
        io.instrument_group_bins,
        io.instrument_member_bins,
        io.stack_width(),
        io.acting_width(),
        io.change_bins(),
        crate::song::instruments::DRUM_LANE,
    );
    std::fs::write(out_dir.join("meta.json"), meta)?;
    Ok(())
}

/// Write an f32 tensor as a `.npy` (v1.0) under the given logical `shape`, so `numpy.load`
/// reads it directly. The tensor's own rank is free — only its element count and C order
/// matter — which lets a rank-4 correction table land as the rank-5 array it logically is.
///
/// The header is a padded ASCII dict; the 10-byte preamble plus it must be a multiple of 64,
/// and the whole thing ends in `\n`. That is the entire format for a C-contiguous dense array.
fn write_npy<const D: usize>(
    path: &std::path::Path,
    t: Tensor<D>,
    shape: &[usize],
) -> crate::Result<()> {
    let values: Vec<f32> = t.into_data().iter::<f32>().collect();
    assert_eq!(
        shape.iter().product::<usize>(),
        values.len(),
        "declared shape {shape:?} does not match the tensor's element count"
    );

    // numpy's own spelling: `(2,)` at rank 1, `(2, 3, 2)` above it — the trailing comma is what
    // keeps a 1-D shape a tuple rather than a parenthesised int.
    let dims = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let dims = if shape.len() == 1 {
        format!("{dims},")
    } else {
        dims
    };
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    let unpadded = 10 + dict.len() + 1; // preamble + dict + trailing '\n'
    let pad = (64 - unpadded % 64) % 64;
    let header = format!("{dict}{}\n", " ".repeat(pad));

    let mut out: Vec<u8> = Vec::with_capacity(10 + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in &values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out)?;
    log::info!("lane-diag: {path:?} {shape:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `.npy` contract, which fails silently in `numpy.load` if the padding is wrong:
    /// magic + version, a `u16` header length, and `10 + header` a multiple of 64.
    #[test]
    fn the_npy_writer_emits_a_loadable_header_and_c_order_payload() {
        let device = Device::default();
        let values: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let t = Tensor::<1>::from_data(
            burn::tensor::TensorData::new(values.clone(), [12]),
            &device,
        )
        .reshape([2, 3, 2]);

        let path = std::env::temp_dir().join("midi_gen_lane_diag_npy_test.npy");
        write_npy(&path, t, &[2, 3, 2]).unwrap();
        let bytes = std::fs::read(&path).unwrap();

        assert_eq!(b"\x93NUMPY\x01\x00", &bytes[..8]);
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!(0, (10 + header_len) % 64, "header must pad to a 64-byte boundary");
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
        assert!(header.starts_with("{'descr': '<f4', 'fortran_order': False, "));
        assert!(header.contains("'shape': (2, 3, 2)"));
        assert!(header.ends_with('\n'), "the header is newline-terminated");

        // C-order payload: `into_data` iterates row-major, so the values come back in order.
        let payload = &bytes[10 + header_len..];
        assert_eq!(12 * 4, payload.len());
        let read: Vec<f32> = payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, read);
    }
}
