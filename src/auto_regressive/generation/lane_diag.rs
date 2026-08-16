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
//! rim copy, `β ⊙ logit_view(io_t[c])`, which is a function of *lane c's own input row* and is
//! therefore strongly lane-specific whatever the queries do. Raw cross-lane logit similarity
//! would UNDERSTATE a collapse. The clean way around it needs no model change: compare lanes
//! whose **input rows are identical at that tick** (any two lanes resting with no instrument —
//! abundant, since ~26% of lane slots never sound). There the copy term cancels exactly, so all
//! that is left in the difference is the temporal path. `scripts/lane_diag.py` does that.
//!
//! # Span, and what teacher-forcing can and cannot show
//!
//! Exactly the span the periodic renders use — `sample_seed_ticks + sample_max_steps` ticks of
//! actual song, on the fixed sample song at `LaneOrder::Sorted` — so the dump explains the
//! `.mid` files already scored by `scripts/midi_stat.py`. It is one chunked forward
//! ([`super::chunked_span`]), the same call training makes over a window, with the timing taken
//! from the real grid: every input tick is real, so no decode is involved anywhere.
//!
//! **The audible symptom is a FREE-RUN one, and teacher-forcing cannot reproduce it by
//! construction.** "Lane A's melody migrating onto lane B" was heard in `generation-*.mid`, not
//! in `teacher-forced-*.mid`: under teacher-forcing every lane is handed its own correct input
//! every tick, so no lane can drift into another's part however confused the readout is. So
//! this dump measures the **per-tick distribution**, not the collapse itself, and the two
//! answer different halves of the question:
//!
//! - lane-confused *here* ⇒ the readout is the problem, and free-run only amplifies it;
//! - clean *here* but collapsed in the free run ⇒ the distribution is fine and the collapse is
//!   a **feedback** effect, which is a different bug with a different fix.
//!
//! Either outcome is informative, but neither is the whole answer. A free-run variant of this
//! dump — same arrays, decoded ticks fed back — is the missing half; see `BACKLOG.md` item 1.
//!
//! # The chain tables ship with it
//!
//! The rim's octave and member segments are the chain's FIRST factor only
//! ([`IoAr::output_logits`] returns them unconditioned); the correction that finishes them is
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
use burn::prelude::*;
use burn_mamba::utils::ClassCursors;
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

    let song_path = training_config
        .run
        .sample_song_path
        .as_ref()
        .expect("lane-diag needs run.sample_song_path (the fixed sample song)");
    let bytes = std::fs::read(song_path)?;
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
    let ticks = training_config.sample_seed_ticks + training_config.sample_max_steps;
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
    let timing = real_grid_timing(&real, total, io_dim - io.stack_width());
    let mut cursors = ClassCursors::stream();
    let (logits, chain) = chunked_span(
        &model,
        &gen_config,
        &real,
        &timing.step_pos,
        &mut cursors,
        &device,
    );

    // `chunked_span` flattens each `[LANES, 1, io_dim]` tick into one lane-major row, so the
    // width index is `lane · io_dim + k` and this reshape is the layout, not a transpose.
    let logits_tli = logits.reshape([total, LANES, io_dim]);
    // Targets are the same real ticks: input `t` is answered at output `t`, and output 0 is the
    // primed row's answer to grid tick 0.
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
    let (oct_tbl, mem_tbl) = model.cond_tables(&chain, total * LANES);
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
    // `cond_tables` rows are `(tick, lane)`-major, matching the reshape above.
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

    let [pc, oct, drum] = [io.key_pc_bins, io.key_octave_bins, io.drum_key_bins];
    let meta = format!(
        "{{\n  \"ticks\": {total},\n  \"lanes\": {LANES},\n  \"io_dim\": {io_dim},\n  \
         \"fingers\": {},\n  \"finger_width\": {},\n  \"key_pc_bins\": {pc},\n  \
         \"key_octave_bins\": {oct},\n  \"drum_key_bins\": {drum},\n  \
         \"instrument_group_bins\": {},\n  \"instrument_member_bins\": {},\n  \
         \"stack_width\": {},\n  \"drum_lane\": {},\n  \"lane_order\": \"Sorted\",\n  \
         \"song\": \"{song_path}\"\n}}\n",
        io.note_on_fingers,
        io.note_on_finger_width(),
        io.instrument_group_bins,
        io.instrument_member_bins,
        io.stack_width(),
        crate::song::instruments::DRUM_LANE,
    );
    std::fs::write(out_dir.join("meta.json"), meta)?;
    log::info!("lane-diag: wrote {out_dir:?}");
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
