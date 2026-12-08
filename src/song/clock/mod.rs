//! The synthetic positional **clock**.
//!
//! The clock is a positional signal with no content. Its values come from the position only,
//! so each run gives the same values. The model concatenates the clock onto the input of
//! `in_proj`, so that it knows the metrical position. Each enabled period `p` gives a
//! `[sin, cos]` pair of the integer phase `(t mod p)/p`. Here `t` is the **musical step
//! index**, so the ticks of a stack do not advance `t` ([`ClockCursor::positions_ticks`]).
//!
//! The bank of periods lets the SSM state of each song align with the frequencies that match
//! the tempo of that song. A musical step has a fixed wall-clock length, so the length of a
//! beat in musical steps changes from song to song.
//!
//! [`ClockConfig`] turns the clock on or off. The code reduces the integer `t mod p` *before*
//! the float divide. Thus the phase accumulates no error over long songs and many windows.

use super::io::IoConfig;
use super::note_sequence::SingleTickNotes;
use burn::config::Config;
use burn::prelude::*;

fn default_periods() -> Vec<usize> {
    vec![
        // Resonance: the consecutive integers 2 to 12.
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, // Next line, bar to phrase: geometric primes.
        13, 17, 23, 31, 43, 59, 79, 107, 149,
        // Section: 8 to 16 bars (about 20 to 35 s of wall-clock time).
        199, 263, 349,
    ]
}

/// The switch and the period bank of the synthetic positional clock. When the clock is
/// disabled, [`Self::dim`] is `0` and the model concatenates nothing. Then the projection
/// widths and the behavior are the same as in a model with no clock.
#[derive(Config, Debug, PartialEq)]
pub struct ClockConfig {
    /// Whether the model concatenates the clock onto the input of `in_proj`.
    #[config(default = false)]
    pub enabled: bool,
    /// The periods of the sin/cos bank, in musical steps. The default is the integers 2 to 12,
    /// then 12 primes from 13 to 349. Each prime is about 1.35× the prime before it.
    #[config(default = "default_periods()")]
    pub periods: Vec<usize>,
}

impl ClockConfig {
    /// The number of extra input features: a `sin` and a `cos` for each period when the clock
    /// is enabled, else `0`.
    pub fn dim(&self) -> usize {
        if self.enabled {
            2 * self.periods.len()
        } else {
            0
        }
    }
}

/// The sin/cos clock with an integer phase, for the absolute position of each tick of a
/// sequence.
///
/// `positions[i]` is the musical step index of tick `i`. The ticks of one musical step repeat
/// one position (see [`ClockCursor`]). It returns `[1, positions.len(), 2*periods.len()]`. The
/// caller broadcasts it over the batch and concatenates it. The phase is the integer
/// `t mod p`, and the divide comes after it. Thus the angle stays in `[0, 2π)` with no float
/// drift.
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

/// Concatenates a `[1, seq, k]` clock onto the feature dim of a `[b, seq, *]` tensor, and
/// broadcasts the clock over the batch. With `None`, it returns `x` unchanged.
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

/// The rank-2 form of [`cat_clock3`], for one tick. It concatenates a `[1, k]` or `[b, k]`
/// clock onto a `[b, *]` tensor.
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

/// The carried clock cursor: the next musical step index, and the state of the previous tick.
/// Its rule matches the `inc_delta` skip and the `prev_all_null` flag of generation. Thus the
/// clock position counts the elapsed musical steps, the same in training and in generation.
/// The cursor carries across the windows of one lane or song, like the SSM caches.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClockCursor {
    /// The next musical step index. The next tick that advances the clock gets this position.
    pub pos: usize,
    /// Whether the previous tick of [`Self::advance`] was empty: each finger rests and no lane
    /// has an instrument, as in the pre-song io. Then the current tick is the transparent
    /// instrument tick.
    pub prev_null: bool,
    /// Whether the stack bit of the previous tick was 1, that is, more ticks of its musical
    /// step follow. A tick holds the clock if and only if this is set. Thus the cursor knows
    /// the freeze one tick ahead. It carries across windows, like [`Self::pos`].
    pub prev_more: bool,
}

impl ClockCursor {
    /// Gives the clock position of the current tick. `is_null` tells whether the tick is empty
    /// (see [`Self::prev_null`]). The cursor advances past the tick **unless** the tick is
    /// transparent: an empty tick, or the instrument tick right after an empty tick. A
    /// transparent tick shares the position of the next real tick. After the call,
    /// [`Self::pos`] is the position of the *next* tick.
    pub fn advance(&mut self, is_null: bool) -> usize {
        let p = self.pos;
        let transparent = is_null || self.prev_null;
        if !transparent {
            self.pos += 1;
        }
        self.prev_null = is_null;
        p
    }

    /// The clock position of each tick of the **expanded** ticks of one lane. The clock
    /// advances once for each musical step and **freezes** across a stack. A tick **holds**
    /// the clock if and only if the previous tick had its stack bit set
    /// ([`SingleTickNotes::stack_bit`]). Else the clock advances. [`Self::pos`] and
    /// [`Self::prev_more`] carry across windows, like the SSM caches. Thus a stack that a
    /// window boundary splits gets the same positions.
    pub fn positions_ticks(&mut self, ticks: &[SingleTickNotes]) -> Vec<usize> {
        ticks
            .iter()
            .map(|t| {
                let clk = if self.prev_more {
                    // The previous tick said that more ticks follow. This tick continues the
                    // musical step and holds the clock.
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

/// For each song of the batch, whether a generation input tick `[batch*16, 1, io_dim]` is the
/// empty marker tick. A lane is empty when it has no note-on past the rest sentinel and its
/// instrument is the no-instrument group. The marker tick has 16 empty lanes. This matches
/// [`SingleTickNotes::is_empty`] and the `is_null` of generation.
pub fn all_channels_null(input: Tensor<3>, batch_size: usize, io: &IoConfig) -> Vec<bool> {
    let [b16, one, _io] = input.dims();
    assert_eq!(one, 1);
    assert_eq!(b16, batch_size * 16);
    let [notes_on, _restrike, groups, _member, _stack, _acting, _change] = io.split(input);
    let f = io.note_on_fingers;
    let width = io.note_on_finger_width();
    // The note-on mass of each lane tick past the note-gate column of each finger. It is the
    // pitch class and the octave on a melodic lane, and the drum key on lane 9. A resting
    // finger leaves all of them zero, or it carries a held key. The empty ticks of the
    // callers never set a held key. Thus one sum covers both lane kinds.
    let nonrest_mass = notes_on
        .reshape([b16, f, width])
        .narrow(2, 1, width - 1)
        .abs()
        .sum_dim(2)
        .sum_dim(1)
        .reshape([b16]);
    // The mass on the no-instrument group: about 1 when the lane has no instrument.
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
