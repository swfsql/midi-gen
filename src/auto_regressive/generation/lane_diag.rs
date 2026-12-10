//! **`--lane-diag`: the lane-identity dump.**
//!
//! Write one teacher-forced span's raw per-lane logits and targets to disk for offline Python
//! analysis. This diagnostic loads a trained checkpoint, writes four or five arrays, and touches
//! no part of the model, the trainer, or the render path.
//!
//! # What it answers
//!
//! If the per-lane read maps converge on a shared component, several lanes predict similar
//! temporal outputs and melodies collapse onto one lane. Static weight coherence
//! (`scripts/bpk_read.py`) shows the mechanism, and this dump measures the effect.
//!
//! **Why the logits suffice without a query dump.** Each lane computes temporal content as
//! `y_c = expand_fingers(lane_output_map(q_c))`. Because all lanes share both maps, similar
//! queries produce similar temporal-path logits.
//!
//! **How the analysis isolates the temporal path.** The final logits add the rim copy
//! `β ⊙ logit_view(io_t[c])`, which depends on lane `c`'s input io. Raw cross-lane similarity
//! understates a collapse. To cancel the rim copy, `scripts/lane_diag.py` compares lanes whose
//! input io is identical at that tick (for example, lanes resting with no instrument). The
//! difference then contains only the temporal path.
//!
//! # Span and teacher forcing
//!
//! The dump covers `sample_seed_ticks + sample_max_ticks` song ticks (plus lead-in) on the
//! sample song under `LaneOrder::Sorted`. It runs one chunked forward (`super::chunked_span`)
//! with real grid timing, so no decode occurs. That matches the span of the renders that
//! `scripts/midi_stat.py` scores.
//!
//! Under teacher forcing, every lane receives its correct input at every tick, so no lane can
//! drift into another lane's part. What appears instead is a single-tick leak when another lane
//! strikes a note. That measures per-tick propensity, while the free-run dump shows persistence.
//!
//! The **free-run dump** in `lane-diag-free/` captures the same rollout as `generation-*.mid`
//! via [`RolloutCapture`]. Because it captures from inside the rollout loop, its timing, legality projection, and lane freeze
//! match the renders. Its `targets.npy` holds the model's committed io ticks rather than the
//! real song. Analyzing against the model's own timeline shows whether a leak persists across
//! ticks.
//!
//! # Chained correction tables
//!
//! The rim's octave and member columns hold only the first factor of each chained head
//! (`IoAr::output_logits`). The chained correction selects the register and member given the
//! first factor's outcome. Because an argmax on the raw octave columns reads only the marginal
//! (53% vs 100% conditioned), the dump writes the full correction tables. The Python script
//! applies them just as `regression_loss` and the sampler do.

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

/// Run the lane-identity dump and write `lane-diag/` and `lane-diag-free/` under artifacts.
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
        .expect("lane-diag requires run.sample_song_file.");
    let song_file_path = app_args.corpus().join(song_file);
    let bytes = std::fs::read(&song_file_path)?;
    // Store the song path string for `meta.json`.
    let song_path = &*song_file_path.to_string_lossy();
    let smf = Smf::parse(&bytes)?.make_static();
    // Use `Sorted` lane order without RNG draws so this dump matches the periodic renders.
    let song = smf_to_channels_notes(
        smf,
        &training_config.note_sequence_config,
        &io,
        LaneOrder::Sorted,
        &mut ChaCha8Rng::seed_from_u64(0),
    );

    let model: IoAr = app_args
        .load_model(&model_config, &device)
        .expect("No trained model exists in the artifacts directory.");
    log::info!("lane-diag: model loaded");

    // Span length in song ticks (lead-in ticks prepend onto this span).
    let ticks = training_config.sample_seed_ticks + training_config.sample_max_ticks;
    let real = build_aligned_seed_patches(&song, &io, ticks, &device);
    let total = real.len();
    assert!(total >= 2, "lane-diag requires at least one input tick.");
    log::info!("lane-diag: {total} grid ticks ({ticks} song ticks + lead-in)");

    let gen_config = GenerationConfig::new(
        model_config.clone(),
        training_config.note_sequence_config.clone(),
        io.clone(),
    )
    .with_batch_size(1);

    // Take timing from the real grid because every input tick is real
    // (`Rollout::timing_from_real_grid`).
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

    // `chunked_span` flattens each `[LANES, 1, io_dim]` tick into `[lane * io_dim + k]`.
    // Reshaping restores `[total, LANES, io_dim]` without transposing.
    let logits_tli = logits.reshape([total, LANES, io_dim]);
    // Input `t` predicts output `t`, and output 0 is the primed prediction of grid tick 0.
    let targets_tli = Tensor::cat(real[..total].to_vec(), 1)
        .swap_dims(0, 1)
        .reshape([total, LANES, io_dim]);

    // Write the full octave, member, and named-slot correction tables alongside the raw logits.
    // Raw logits hold only the first factor of each chained head (`IoAr::output_logits`), so
    // offline analysis applies the tables just as the loss and sampler do.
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
    // `cond_tables` uses `(tick, lane)`-major order, matching the reshape above.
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

/// Write the free-run dump to `lane-diag-free/` via [`super::RolloutCapture`].
///
/// Writes `logits.npy` with the same shape as `lane-diag/` plus two files:
/// - `targets.npy`: the model's committed io ticks, which later ticks depend on.
/// - `predicted.npy` `[ticks]`: `1.0` on model predictions and `0.0` on the teacher-forced prefix.
///
/// This dump omits correction tables because the sampler resolves chained heads host-side
/// during the rollout. Analysis reads decoded lane ticks directly from `targets.npy` and reads
/// unchained note-gate logits from `logits.npy`. Do not read argmax off raw octave or member
/// columns (`IoAr::output_logits`).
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
    // Match the render span: `sample_seed_ticks` of real song (plus lead-in), then
    // `sample_max_ticks` of free run.
    let seed = build_aligned_seed_patches(song, &io, training_config.sample_seed_ticks, device);
    let gen_config = GenerationConfig::new(
        model_config.clone(),
        training_config.note_sequence_config.clone(),
        io.clone(),
    )
    .with_batch_size(1)
    // Generate one song so capture records one trajectory and writes one `.mid` file.
    .with_items(1)
    .with_max_ticks(training_config.sample_max_ticks)
    .with_seed(training_config.run.seed);

    let total = seed.len() + training_config.sample_max_ticks;
    let mut capture = super::RolloutCapture::default();
    // Capture the sampled decode, matching the primary `generation-*.mid` render.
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

/// Write the `meta.json` layout sidecar for offline Python scripts.
fn write_meta(
    out_dir: &std::path::Path,
    io: &IoConfig,
    ticks: usize,
    song_path: &str,
    mode: &str,
) -> crate::Result<()> {
    let [pc, oct, drum] = [io.key_pc_bins, io.key_octave_bins, io.drum_key_bins];
    let lines = [
        "{".to_string(),
        format!("  \"mode\": \"{mode}\","),
        format!("  \"ticks\": {ticks},"),
        format!("  \"lanes\": {LANES},"),
        format!("  \"io_dim\": {},", io.io_dim()),
        format!("  \"fingers\": {},", io.note_on_fingers),
        format!("  \"finger_width\": {},", io.note_on_finger_width()),
        format!("  \"key_pc_bins\": {pc},"),
        format!("  \"key_octave_bins\": {oct},"),
        format!("  \"drum_key_bins\": {drum},"),
        format!("  \"instrument_group_bins\": {},", io.instrument_group_bins),
        format!("  \"instrument_member_bins\": {},", io.instrument_member_bins),
        format!("  \"stack_width\": {},", io.stack_width()),
        format!("  \"acting_width\": {},", io.acting_width()),
        format!("  \"change_bins\": {},", io.change_bins()),
        format!("  \"drum_lane\": {},", crate::song::instruments::DRUM_LANE),
        "  \"lane_order\": \"Sorted\",".to_string(),
        format!("  \"song\": \"{song_path}\""),
        "}\n".to_string(),
    ];
    std::fs::write(out_dir.join("meta.json"), lines.join("\n"))?;
    Ok(())
}

/// Write an `f32` tensor as `.npy` (v1.0) under the logical `shape` for `numpy.load`.
///
/// Only the element count and C-order layout matter, so a rank-4 table can write as rank-5.
/// The 10-byte preamble plus padded ASCII dict must total a multiple of 64 bytes and end in `\n`.
fn write_npy<const D: usize>(
    path: &std::path::Path,
    t: Tensor<D>,
    shape: &[usize],
) -> crate::Result<()> {
    let values: Vec<f32> = t.into_data().iter::<f32>().collect();
    assert_eq!(
        shape.iter().product::<usize>(),
        values.len(),
        "Declared shape {shape:?} mismatches tensor element count."
    );

    // Format a 1-D tuple with a trailing comma (`(2,)`) so Python parses a tuple.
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

    /// Verify the `.npy` v1.0 contract: magic, `u16` length, 64-byte header alignment, and C order.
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
        assert_eq!(
            0,
            (10 + header_len) % 64,
            "Header must pad to 64 bytes."
        );
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
        assert!(header.starts_with("{'descr': '<f4', 'fortran_order': False, "));
        assert!(header.contains("'shape': (2, 3, 2)"));
        assert!(header.ends_with('\n'), "Header must end with newline.");

        // Read the C-order payload and verify `into_data` preserves row-major order.
        let payload = &bytes[10 + header_len..];
        assert_eq!(12 * 4, payload.len());
        let read: Vec<f32> = payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, read);
    }
}
