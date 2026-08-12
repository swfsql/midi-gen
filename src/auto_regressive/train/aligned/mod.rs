//! One song's **globally-aligned grid** — the AR's training data.
//!
//! Each of the 16 lanes is stack-expanded independently (`song::note_sequence::expand_lane`),
//! which makes them *ragged*: a musical step where lane `i` changes `cᵢ` fingers serializes
//! into `cᵢ` ticks. The AR reads all 16 lanes at once, so the lanes are laid onto one shared
//! grid where musical step `s` spans `D(s) = max(1, maxᵢ cᵢ(s))` ticks: a lane lays down its
//! `cᵢ` change-ticks and then **freezes** — repeating its settled tick — until the step ends.
//! A frozen lane is literally static, which is exactly what the model's rim copy predicts for
//! free, and it is the same freeze generation performs per lane.
//!
//! ```text
//! step s:        |<--------------- D(s) = 3 ---------------->|
//! lane 0 (c=3):   change      change      change(settled)
//! lane 1 (c=1):   change(settled) ─freeze─────────freeze─────
//! lane 2 (c=0):   ─freeze──────────freeze─────────freeze─────
//! ```
//!
//! The alignment is resolved **once** into [`AlignedGrid::locals`] — per global tick, which
//! expanded tick each lane shows — and every per-tick view (io rows, the active flags, the
//! collection masks, the clock) is then a pure gather off that one array, so they cannot
//! drift out of lockstep.
//!
//! **The opening lead-in** ([`IoConfig::opening_lead_in`]) rides that same freeze. It is one
//! synthetic musical step ahead of the song, `D(0) = LANES` ticks wide, in which lane `c`
//! holds null until tick `c`, establishes its instrument there, and freezes for the rest:
//!
//! ```text
//! lead-in:       |<--------- D(0) = 16 --------->|
//! lane 0:         instr(settled) ─freeze─────────
//! lane 1:         null   instr(settled) ─freeze──
//! lane 15:        null   null   …   instr(settled)
//! ```
//!
//! So the 16 instrument choices become an autoregressive chain instead of 16 marginals drawn
//! independently from zero state. Global tick 0 is a *target* like every other tick — the
//! model's start latents predict it (see
//! [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents)),
//! so no synthetic opening tick is spent and how a song opens is supervised.
//!
//! **Windows, not whole songs.** The io is `16 × io_dim` wide (~18.6k floats per tick at the
//! production layout), so a whole ~11.5k-tick curriculum prefix would be ~850 MB host-side.
//! [`AlignedSong::window_io`] materializes one training window (~14 MB at 192 ticks) as a
//! single host buffer for one upload.

use crate::auto_regressive::model::LANES;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, SingleTickNotes, expand_lane};

/// Segment a lane's **expanded** stream into musical steps: each step is the run
/// `[stack_bit=true…, stack_bit=false]` terminated by the settled tick. Returns
/// `(start, len)` per step; `len` = `cᵢ(s)`, the number of serialized changes.
pub(crate) fn segment_steps(expanded: &[SingleTickNotes]) -> Vec<(usize, usize)> {
    let mut steps = Vec::new();
    let mut i = 0;
    while i < expanded.len() {
        let start = i;
        // look-ahead stack bit: a step is a run of "more coming" (bit=1) ticks terminated by
        // the settled/last tick (bit=0). A normal single tick has bit=0 (a 1-tick step).
        while i < expanded.len() && expanded[i].stack_bit {
            i += 1;
        }
        if i < expanded.len() {
            i += 1; // consume the settled (bit=0) tick that ends the step
        }
        steps.push((start, i - start));
    }
    steps
}

/// One song's stack-expanded lanes and their musical-step segmentation — the host-side
/// skeleton of the grid, with no device involved.
pub(crate) struct ArGridPlan {
    /// Per lane, the stack-expanded tick stream.
    pub(crate) expanded: Vec<Vec<SingleTickNotes>>,
    /// Per lane, `(start, len)` per musical step (see [`segment_steps`]).
    pub(crate) steps: Vec<Vec<(usize, usize)>>,
    /// Per lane, per expanded tick, the settled-collection pitch-class bitmask (bit `p` =
    /// pitch class `p` is in the lane's running collection). **Metric-only** — it feeds the
    /// in-mask-mass readout and never the io or the loss (the standing V3 io principle:
    /// io carries codec-minimal MIDI-derivable content, never analyzer annotations).
    pub(crate) tick_masks: Vec<Vec<u16>>,
    pub(crate) n_steps: usize,
}

impl ArGridPlan {
    /// Expand + segment every lane. All 16 lanes must agree on the musical-step count (they
    /// are the same song's timeline).
    pub(crate) fn new(song: &ChannelsNotes, io: &IoConfig) -> Self {
        // `Some(c)` gives lane `c` its slice of the opening lead-in, which the alignment
        // below turns into "lane `c` establishes its instrument at global tick `c`".
        let expanded: Vec<Vec<SingleTickNotes>> = (0..LANES)
            .map(|c| expand_lane(&song.channels[c].notes, io, io.opening_lead_in.then_some(c)))
            .collect();
        let tick_masks: Vec<Vec<u16>> = (0..LANES)
            .map(|c| {
                // per-STEP masks are computed on the pre-expansion musical steps, then
                // mapped onto the expanded ticks (every tick inherits its step's mask).
                let mut step_masks = crate::utils::frame_analysis::settled_step_masks(
                    song.channels[c].notes.iter().map(|t| t.note_on.as_slice()),
                );
                // the lead-in is a synthetic step ahead of the song and sounds nothing, so
                // it takes a `0` ("no reference") mask and shifts the real steps by one.
                if io.opening_lead_in {
                    step_masks.insert(0, 0);
                }
                step_masks_to_ticks(&expanded[c], &step_masks)
            })
            .collect();
        let steps: Vec<Vec<(usize, usize)>> = expanded.iter().map(|e| segment_steps(e)).collect();
        let n_steps = steps[0].len();
        for lane in &steps[1..] {
            assert_eq!(n_steps, lane.len(), "lanes disagree on musical-step count");
        }
        Self {
            expanded,
            steps,
            tick_masks,
            n_steps,
        }
    }

    /// How many global ticks the **opening lead-in** spends before the song's first musical
    /// step — `D(0)` (= `LANES`: one instrument establishment per lane) when the lead-in is
    /// on, `0` when it is off. A tick budget that means "this much actual song" has to be
    /// widened by this. (The start latents cost no tick at all: they open the sequence below
    /// `in_proj` and their readout predicts grid tick 0, so they add no grid position.)
    pub(crate) fn lead_in_ticks(&self, io: &IoConfig) -> usize {
        if io.opening_lead_in && self.n_steps > 0 {
            self.d_of(0)
        } else {
            0
        }
    }

    /// `D(s)` — the grid's width at musical step `s`: the max serialized-change count over
    /// the 16 lanes (at least 1).
    pub(crate) fn d_of(&self, s: usize) -> usize {
        (0..LANES)
            .map(|c| self.steps[c][s].1)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// How many whole musical steps fit in the requested global-tick budget, and the exact
    /// tick count they span. Steps are never split, so the tick count **overshoots**
    /// `budget` up to the step boundary. `usize::MAX` ⇒ the whole song.
    pub(crate) fn ticks_for(&self, budget: usize) -> (usize, usize) {
        let mut needed_steps = 0usize;
        let mut acc = 0usize;
        while needed_steps < self.n_steps && acc < budget {
            acc += self.d_of(needed_steps);
            needed_steps += 1;
        }
        (needed_steps, acc)
    }

    /// Resolve the freeze/alignment recurrence into a flat per-(tick, lane) index.
    pub(crate) fn align(&self, budget: usize) -> AlignedGrid {
        let (needed_steps, ticks) = self.ticks_for(budget);
        let mut locals: Vec<u32> = Vec::with_capacity(ticks * LANES);
        let mut clock_positions: Vec<usize> = Vec::with_capacity(ticks);
        for s in 0..needed_steps {
            let d = self.d_of(s);
            for dd in 0..d {
                clock_positions.push(s);
                for c in 0..LANES {
                    let (start, len) = self.steps[c][s];
                    // serialize this lane's changes, then repeat its settled tick.
                    let local = if dd < len {
                        start + dd
                    } else {
                        start + len - 1
                    };
                    locals.push(local as u32);
                }
            }
        }
        AlignedGrid {
            t_global: ticks,
            locals,
            clock_positions,
        }
    }
}

/// Map per-STEP masks onto an expanded per-TICK stream: every expanded tick inherits its
/// musical step's mask. Alignment rides the stack grammar — a step's LAST tick has
/// `stack_bit == 0`, so the step index advances after each settled tick. Missing steps
/// (defensive) inherit `0` = "no reference".
fn step_masks_to_ticks(ticks: &[SingleTickNotes], step_masks: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(ticks.len());
    let mut step = 0usize;
    for tick in ticks {
        out.push(step_masks.get(step).copied().unwrap_or(0));
        if !tick.stack_bit {
            step += 1;
        }
    }
    out
}

/// The resolved alignment: for every global tick, which expanded tick each lane shows.
pub(crate) struct AlignedGrid {
    pub(crate) t_global: usize,
    /// `[t_global * 16]`, lane-major within a tick — the same order the model reads
    /// (`[t][ch][io]`).
    pub(crate) locals: Vec<u32>,
    /// `[t_global]` — the musical-step index of each global tick (the frozen clock value:
    /// every tick of a step shares it).
    pub(crate) clock_positions: Vec<usize>,
}

/// A song's plan plus its resolved grid — everything the trainer needs to slice windows.
pub(crate) struct AlignedSong {
    pub(crate) plan: ArGridPlan,
    pub(crate) grid: AlignedGrid,
}

impl AlignedSong {
    /// Expand, segment and align one song, covering at least `budget` global ticks (rounded
    /// up to the musical-step boundary). `usize::MAX` ⇒ the whole song.
    pub(crate) fn new(song: &ChannelsNotes, io: &IoConfig, budget: usize) -> Self {
        let plan = ArGridPlan::new(song, io);
        let grid = plan.align(budget);
        Self { plan, grid }
    }

    /// Like [`Self::new`], but `budget` counts ticks of **actual song**: the opening
    /// lead-in's establishment ticks ([`ArGridPlan::lead_in_ticks`]) are added on top, so a
    /// caller asking for `n` ticks always gets `n` ticks of music no matter how wide the
    /// opening is. Returns the grid and the lead-in offset that was prepended.
    pub(crate) fn new_after_lead_in(
        song: &ChannelsNotes,
        io: &IoConfig,
        budget: usize,
    ) -> (Self, usize) {
        let plan = ArGridPlan::new(song, io);
        let lead_in = plan.lead_in_ticks(io);
        let grid = plan.align(budget.saturating_add(lead_in));
        (Self { plan, grid }, lead_in)
    }

    pub(crate) fn t_global(&self) -> usize {
        self.grid.t_global
    }

    /// The expanded tick lane `c` shows at global tick `t`.
    fn tick_at(&self, t: usize, c: usize) -> &SingleTickNotes {
        &self.plan.expanded[c][self.grid.locals[t * LANES + c] as usize]
    }

    /// The window's io as one host buffer, `[len · 16 · io_dim]` in the model's
    /// `[tick][lane][io]` order — ready for a single upload.
    pub(crate) fn window_io(&self, start: usize, len: usize, io: &IoConfig) -> Vec<f32> {
        let io_dim = io.io_dim();
        let mut out = vec![0.0f32; len * LANES * io_dim];
        for t in 0..len {
            for c in 0..LANES {
                let at = (t * LANES + c) * io_dim;
                self.tick_at(start + t, c).write_io_row(
                    &mut out[at..at + io_dim],
                    io,
                    c == crate::song::instruments::DRUM_LANE,
                );
            }
        }
        out
    }

    /// `[len · 16]` — `1.0` where the lane bears a note at that global tick. The trainer's
    /// active-channel loss weight and its active-population metrics read this.
    pub(crate) fn window_active(&self, start: usize, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len * LANES);
        for t in 0..len {
            for c in 0..LANES {
                out.push(if self.tick_at(start + t, c).has_any_note() {
                    1.0
                } else {
                    0.0
                });
            }
        }
        out
    }

    /// `[len · 16 · 12]` — the settled-collection pitch-class masks per lane-tick, unpacked
    /// from the bitmask. Metric-only (see [`ArGridPlan::tick_masks`]).
    pub(crate) fn window_collection(&self, start: usize, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len * LANES * 12);
        for t in 0..len {
            for c in 0..LANES {
                let local = self.grid.locals[(start + t) * LANES + c] as usize;
                let mask = self.plan.tick_masks[c][local];
                for p in 0..12 {
                    out.push(if mask & (1 << p) != 0 { 1.0 } else { 0.0 });
                }
            }
        }
        out
    }

    /// The window's musical-step indices — the AR clock's positions (frozen across a stack).
    pub(crate) fn window_clock(&self, start: usize, len: usize) -> &[usize] {
        &self.grid.clock_positions[start..start + len]
    }

    /// [`Self::window_io`], **hold-padded** to exactly `len` ticks by repeating the last real
    /// tick — the freeze semantics again, so the JIT sees one window shape and the padding
    /// stays in-distribution. The padded target ticks are zero-weighted out of the loss and
    /// the metrics by the caller's validity mask, so they cost nothing but a fixed shape.
    pub(crate) fn window_io_padded(
        &self,
        start: usize,
        real: usize,
        len: usize,
        io: &IoConfig,
    ) -> Vec<f32> {
        let mut out = self.window_io(start, real, io);
        if real >= len {
            return out;
        }
        let row = LANES * io.io_dim();
        let last = out[(real - 1) * row..real * row].to_vec();
        for _ in real..len {
            out.extend_from_slice(&last);
        }
        out
    }

    /// [`Self::window_active`], zero-padded to `len` ticks: a padded tick is neither active
    /// nor a transition, so every masked metric excludes it automatically.
    pub(crate) fn window_active_padded(&self, start: usize, real: usize, len: usize) -> Vec<f32> {
        let mut out = self.window_active(start, real);
        out.resize(len * LANES, 0.0);
        out
    }

    /// [`Self::window_collection`], zero-padded to `len` ticks (an all-zero mask reads as "no
    /// reference here" and is excluded from the in-mask readout).
    pub(crate) fn window_collection_padded(
        &self,
        start: usize,
        real: usize,
        len: usize,
    ) -> Vec<f32> {
        let mut out = self.window_collection(start, real);
        out.resize(len * LANES * 12, 0.0);
        out
    }

    /// [`Self::window_clock`], padded to `len` ticks by repeating the last real position (the
    /// padding is a hold, and a hold does not advance the clock).
    pub(crate) fn window_clock_padded(&self, start: usize, real: usize, len: usize) -> Vec<usize> {
        let mut out = self.window_clock(start, real).to_vec();
        let last = out.last().copied().unwrap_or(0);
        out.resize(len, last);
        out
    }

    /// Whether any lane bears a note anywhere in the aligned prefix. A song that is pure
    /// silence over the curriculum window teaches only rests, which the set phase and the
    /// abundant real rests already cover.
    pub(crate) fn has_any_note(&self) -> bool {
        (0..self.grid.t_global).any(|t| (0..LANES).any(|c| self.tick_at(t, c).has_any_note()))
    }
}

#[cfg(test)]
mod tests;
