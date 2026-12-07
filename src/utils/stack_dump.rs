//! Stack-grammar sanity dump (read-only, one song): eyeball the always-on event
//! serialization before a CUDA run.
//!
//! Parses the first corpus MIDI file, builds the musical-step note sequence, expands one
//! note-bearing channel through [`expand_lane`] (the V2 stack representation), and prints the
//! first `MAX_TICKS` expanded ticks: the frozen-clock position, the stack bit, each
//! finger's applied key + Phase-B held key, the restrike bits, and the instrument. A blank
//! line separates musical steps (a run sharing one clock value), so multi-finger stacks
//! are visible as `stack_bit` runs under a held clock. No model, no tensors.

use crate::song::clock::ClockCursor;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{NoteSequenceConfig, expand_lane, notes_sequence};
use midly::Smf;

const MAX_TICKS: usize = 80;

/// Dump the stacked grammar of the first note-bearing channel of the first song in the corpus
/// directory `corpus`.
pub async fn stack_dump(
    corpus: &std::path::Path,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> crate::Result<()> {
    tokio::task::block_in_place(|| -> crate::Result<()> {
        let entry = crate::song::corpus::corpus_files(corpus)?
            .next()
            .ok_or_else(|| crate::Error::from(std::io::Error::other("no MIDI files matched")))??;
        let filename = entry.file_name().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(&entry)?;
        let smf = Smf::parse(&bytes)?.make_static();
        let channels = notes_sequence(smf, note_sequence_config, io_config);

        // first channel that sounds at least one note.
        let channel_idx = (0..16)
            .find(|&c| channels.channels[c].notes.iter().any(|t| t.has_any_note()))
            .unwrap_or(0);
        let musical_steps = &channels.channels[channel_idx].notes;
        let expanded = expand_lane(musical_steps, io_config, false);
        let positions = ClockCursor::default().positions_ticks(&expanded);

        let fingers = io_config.note_on_fingers;
        log::info!(
            "=== stack grammar: {filename} channel {channel_idx} | {} musical steps → {} expanded ticks (showing {}) ===",
            musical_steps.len(),
            expanded.len(),
            expanded.len().min(MAX_TICKS),
        );
        log::info!("(key class: 0=rest, k=MIDI key k-1; held=Phase-B last-struck; *=restrike)");

        let mut prev_clk: Option<usize> = None;
        for (i, (tick, &clk)) in expanded.iter().zip(positions.iter()).enumerate() {
            if i >= MAX_TICKS {
                break;
            }
            // blank line between distinct musical steps (clock values).
            if prev_clk.is_some_and(|p| p != clk) {
                log::info!("");
            }
            prev_clk = Some(clk);

            let slots = tick.note_on_finger_slots.as_ref();
            let held = tick.note_on_finger_held.as_ref();
            let mut fstr = String::new();
            for f in 0..fingers {
                let s = slots.map(|v| v[f]).unwrap_or(0);
                let restrike = s != 0 && tick.note_off_after.get(s).copied().unwrap_or(0.) != 0.;
                if s != 0 {
                    fstr.push_str(&format!(" {s}{}", if restrike { "*" } else { "" }));
                } else {
                    // rest finger: show its held (last-struck) key in parens, or `.`.
                    match held.map(|v| v[f]).unwrap_or(0) {
                        0 => fstr.push_str(" ."),
                        h => fstr.push_str(&format!(" ({h})")),
                    }
                }
            }
            let instr = tick
                .get_instrument()
                .map(|i| i.0.to_string())
                .unwrap_or_else(|| "-".into());
            log::info!(
                "t{i:>4} clk={clk:>4} S={} instr={instr:>3} |{fstr}",
                if tick.stack_bit { 1 } else { 0 },
            );
        }
        Ok(())
    })
}
