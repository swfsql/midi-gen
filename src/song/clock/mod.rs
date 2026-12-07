//! Synthetic positional **clock** conditioning.
//!
//! A content-free, deterministically-reproducible positional signal fed to the AE
//! encoder/decoder (and, independently, to the AR), so the models get metrical
//! position *without* the codebook having to carry it. Each enabled period `p`
//! contributes a `[sin, cos]` pair of the integer phase `(t mod p)/p`, where `t`
//! is the **musical step index** — the null and instrument-change ticks
//! (the MIDI-transparent instrument-(re)set protocol) do NOT advance `t`, mirroring
//! generation's `inc_delta` skip. The bank of (co-prime, geometrically spread)
//! periods lets the per-song SSM state lock onto whichever frequencies match that
//! song's tempo. The grid is fixed wall-clock, so the length of a beat in musical steps
//! changes from song to song.
//!
//! The AE and AR each own an independent [`ClockConfig`] (so `{AE on, AR off}` and
//! `{AE off, AR on}` are both valid). The integer `t mod p` is reduced *before* the
//! float divide, so the phase never accumulates error over long songs / many patches.

use super::io::IoConfig;
use super::note_sequence::SingleTickNotes;
use burn::config::Config;
use burn::prelude::*;

fn default_periods() -> Vec<usize> {
    vec![
        // Resonance — consecutive integers 2…12
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, // Bar→phrase — coprime geometric
        13, 17, 23, 31, 43, 59, 79, 107, 149,
        // Section — 199, 263, 349. 8–16-bar sections (~20–35 s wall-clock)
        199, 263, 349,
    ]
}

/// On/off + period-bank knob for the synthetic positional clock. Independent per
/// stage (AE vs AR). Disabled ⇒ [`Self::dim`] is `0` and nothing is concatenated,
/// so the projection widths and behavior are identical to a no-clock build.
#[derive(Config, Debug, PartialEq)]
pub struct ClockConfig {
    #[config(default = false)]
    pub enabled: bool,
    /// Periods (in musical steps) of the sin/cos bank. The default is a geometric prime
    /// ladder from sub-beat to phrase (~2..160 musical steps). It starts with the first four
    /// primes (fine resolution for fast tempos), then grows by ~1.65× from one period to the
    /// next.
    #[config(default = "default_periods()")]
    pub periods: Vec<usize>,
}

impl ClockConfig {
    /// Extra input features when enabled: `sin + cos` per period (else `0`).
    pub fn dim(&self) -> usize {
        if self.enabled {
            2 * self.periods.len()
        } else {
            0
        }
    }
}

/// Integer-phase sin/cos clock for a sequence of per-tick absolute positions.
///
/// `positions[i]` is the musical step index of tick `i` (transparent
/// null/instrument ticks repeat the previous position — see [`ClockCursor`]).
/// Returns `[1, positions.len(), 2*periods.len()]`, broadcast-concatenated over the
/// batch by the caller. Phase is `(t mod p)` (integer) then divided, so it stays in
/// `[0, 2π)` with no float drift.
pub fn clock_signals(periods: &[usize], positions: &[usize], device: &Device) -> Tensor<3> {
    let k = periods.len();
    let seq = positions.len();
    let mut data = Vec::with_capacity(seq * 2 * k);
    for &t in positions {
        for &p in periods {
            let ang = core::f32::consts::TAU * (t % p) as f32 / p as f32;
            data.push(ang.sin());
            data.push(ang.cos());
        }
    }
    Tensor::<1>::from_floats(data.as_slice(), device).reshape([1, seq, 2 * k])
}

/// Concatenate a `[1, seq, k]` clock onto a `[b, seq, *]` tensor's feature dim,
/// broadcasting over the batch. `None` ⇒ returned unchanged.
pub fn cat_clock3(x: Tensor<3>, clock: &Option<Tensor<3>>) -> Tensor<3> {
    match clock {
        Some(c) => {
            let [b, seq, _] = x.dims();
            let [_, _, k] = c.dims();
            let dt = x.dtype();
            Tensor::cat(vec![x, c.clone().cast(dt).expand([b, seq, k])], 2)
        }
        None => x,
    }
}

/// Rank-2 (single-tick) variant of [`cat_clock3`]: `[1, k]`/`[b, k]` onto `[b, *]`.
pub fn cat_clock2(x: Tensor<2>, clock: &Option<Tensor<2>>) -> Tensor<2> {
    match clock {
        Some(c) => {
            let [b, _] = x.dims();
            let [_, k] = c.dims();
            let dt = x.dtype();
            Tensor::cat(vec![x, c.clone().cast(dt).expand([b, k])], 1)
        }
        None => x,
    }
}

/// Carried clock cursor: the next musical step index, and whether the previous tick was
/// the null marker. In that case the current tick is the transparent instrument tick.
/// Mirrors generation's `inc_delta` skip + `prev_all_null`, so the
/// clock position means "musical steps elapsed," identical in training and
/// generation. Carried across patches (like the SSM caches) within one lane/song.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClockCursor {
    pub pos: usize,
    pub prev_null: bool,
    /// **V2 stack timing**: whether the PREVIOUS tick's stack bit said "more coming"
    /// (a continuation follows). The clock holds on a tick iff its previous tick set this
    /// (so the freeze is known one tick ahead). Carried across patches like [`Self::pos`].
    pub prev_more: bool,
}

impl ClockCursor {
    /// Clock position of the current tick given whether it is the null marker;
    /// advances the cursor past it **unless** it is transparent (the null tick, or
    /// the instrument tick immediately after a null). Returns this tick's position
    /// (transparent ticks share the upcoming real tick's position). In generation,
    /// the post-call [`Self::pos`] is the *next* tick's position (decoder `t` vs
    /// encoder `t-1`).
    pub fn advance(&mut self, is_null: bool) -> usize {
        let p = self.pos;
        let transparent = is_null || self.prev_null;
        if !transparent {
            self.pos += 1;
        }
        self.prev_null = is_null;
        p
    }

    /// Per-tick clock positions for a lane's **expanded** tick window (AE lane training).
    /// The clock advances once per musical step and **freezes** across a stack. With the
    /// look-ahead stack bit, a tick **holds** the clock iff the PREVIOUS tick said "more
    /// coming" ([`SingleTickNotes::stack_bit`] set), else it advances. [`Self::pos`] and
    /// [`Self::prev_more`] carry across patches (like the SSM caches), so a stack split
    /// over a patch boundary stays consistent. (Emits the same clock values as the old
    /// "this-tick-held" convention — only the derivation shifts by one.)
    pub fn positions_ticks(&mut self, ticks: &[SingleTickNotes]) -> Vec<usize> {
        ticks
            .iter()
            .map(|t| {
                let clk = if self.prev_more {
                    // previous said "more coming" → this tick continues the musical step
                    // (hold).
                    self.pos.saturating_sub(1)
                } else {
                    let p = self.pos;
                    self.pos += 1;
                    p
                };
                self.prev_more = t.stack_bit;
                clk
            })
            .collect()
    }
}

/// Per-batch "is this the all-channels null marker tick?" for a generation input
/// tick `[batch*16, 1, io_dim]`. A channel is null when it has no note-on beyond the
/// rest sentinel and the no-instrument class is selected; the marker is all 16
/// channels null (matches [`SingleTickNotes::is_empty`] / generation's `is_null`).
pub fn all_channels_null(input: Tensor<3>, batch_size: usize, io: &IoConfig) -> Vec<bool> {
    let [b16, one, _io] = input.dims();
    assert_eq!(one, 1);
    assert_eq!(b16, batch_size * 16);
    let [notes_on, _restrike, groups, _member, _stack, _acting, _change] = io.split(input);
    let f = io.note_on_fingers;
    let width = io.note_on_finger_width();
    // non-rest note-on mass per row: everything past the note-gate column of every finger —
    // pitch class + octave on a melodic lane, the drum-key slot on lane 9. A resting
    // finger leaves all of them zero (or carries only a Phase-B held key, which the
    // callers' null ticks never set), so one sum covers both lane kinds.
    let nonrest_mass = notes_on
        .reshape([b16, f, width])
        .narrow(2, 1, width - 1)
        .abs()
        .sum_dim(2)
        .sum_dim(1)
        .reshape([b16]);
    // mass on the no-instrument group (≈1 when the channel carries no instrument).
    let no_instr = groups
        .reshape([b16, io.instrument_group_bins])
        .narrow(1, 0, 1)
        .reshape([b16]);
    let nonrest = nonrest_mass.into_data().try_to_vec::<f32>().unwrap();
    let no_instr = no_instr.into_data().try_to_vec::<f32>().unwrap();
    (0..batch_size)
        .map(|b| (0..16).all(|c| nonrest[b * 16 + c] < 0.5 && no_instr[b * 16 + c] > 0.5))
        .collect()
}

#[cfg(test)]
mod tests;
