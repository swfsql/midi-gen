//! Corpus-wide polyphony diagnostic: how many note-on "fingers" do we need?
//!
//! Scans every MIDI file in the corpus directory (`--corpus`). For each file, it builds the
//! quantized note sequence for the given configs, and counts the simultaneous note-on keys
//! per quantized tick (per lane). It then reports the maximum and a coverage table so you
//! can pick `IoConfig::note_on_fingers` that captures (almost) all ticks without
//! over-provisioning — analogous to the quantization sanity check. (The restrike head
//! reuses the same `note_on_fingers`, so it needs no separate sizing.) No model, no
//! tensors, read-only.

use crate::song::corpus::corpus_files;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{NoteSequenceConfig, notes_sequence};
use midly::Smf;
use std::path::Path;

/// Count, per tick per lane across the whole corpus, the simultaneous note-on and
/// note-off keys, then report how many fingers are needed. See the module docs.
pub async fn finger_count(
    corpus: &Path,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> crate::Result<()> {
    // hist[k] = number of ticks (over all lanes and songs) with exactly `k`
    // simultaneous note-on keys.
    let mut on_hist: Vec<u64> = vec![];
    let mut song_count = 0usize;

    let () = tokio::task::block_in_place(|| -> crate::Result<()> {
        for entry in corpus_files(corpus)? {
            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?.make_static();
            let channels = notes_sequence(smf, note_sequence_config, io_config);
            song_count += 1;

            let mut song_max_on = 0usize;
            for channel in channels.channels.iter() {
                for tick in channel.notes.iter() {
                    // skip(1): index 0 is the "no note" rest sentinel.
                    let on = tick.note_on.iter().skip(1).filter(|v| **v != 0.).count();
                    if on >= on_hist.len() {
                        on_hist.resize(on + 1, 0);
                    }
                    on_hist[on] += 1;
                    song_max_on = song_max_on.max(on);
                }
            }
            log::info!("song {song_count} {filename}: max simultaneous on={song_max_on}");
        }
        Ok(())
    })?;

    log::info!("scanned {song_count} songs");
    report("note_on", &on_hist, io_config.note_on_fingers);
    Ok(())
}

/// Pretty-print the simultaneity histogram for one note head: max, the per-finger
/// coverage table (active-tick and note coverage), and suggested finger counts.
fn report(name: &str, hist: &[u64], current_fingers: usize) {
    let total: u64 = hist.iter().sum();
    // ticks with at least one note of this kind (index 0 is "rest"/none).
    let active: u64 = hist.iter().skip(1).sum();
    let max = hist.len().saturating_sub(1);
    let total_notes: u64 = hist.iter().enumerate().map(|(k, c)| k as u64 * c).sum();

    log::info!("=== {name} simultaneity ===");
    log::info!(
        "ticks total={total}, active (>=1)={active}, max simultaneous={max}, total notes={total_notes}"
    );

    // coverage table: for F fingers, the fraction of active ticks fully captured
    // (count <= F) and the fraction of all notes captured (min(count, F) per tick).
    // Capped to a readable number of rows; the max is always reported via the
    // suggestions below.
    let table_max = max.min(24);
    let mut cum_ticks: u64 = 0;
    for f in 1..=table_max {
        cum_ticks += hist[f];
        let tick_cov = cum_ticks as f64 / active.max(1) as f64 * 100.;
        let notes_cap: u64 = hist
            .iter()
            .enumerate()
            .map(|(k, c)| k.min(f) as u64 * c)
            .sum();
        let notes_cov = notes_cap as f64 / total_notes.max(1) as f64 * 100.;
        log::info!(
            "  fingers={f:>3}: {tick_cov:7.3}% of active ticks fully covered, {notes_cov:7.3}% of notes kept"
        );
    }

    // smallest finger count whose cumulative active-tick coverage reaches `pct`.
    let suggest = |pct: f64| -> usize {
        let target = (active as f64 * pct / 100.).ceil() as u64;
        let mut cum: u64 = 0;
        for (f, count) in hist.iter().enumerate().take(max + 1).skip(1) {
            cum += count;
            if cum >= target {
                return f;
            }
        }
        max
    };
    log::info!(
        "suggested {name}_fingers: p99={}, p99.9={}, p100(max)={} (current config: {current_fingers})",
        suggest(99.),
        suggest(99.9),
        max,
    );
}
