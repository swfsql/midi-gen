//! The **grid** of one song: the training data of the autoregressor.
//!
//! The stack expansion (`song::note_sequence::expand_lane`) runs on each of the 16 lanes
//! independently. Thus the lanes have different lengths. A musical step in which lane `i`
//! changes `cᵢ` change slots becomes `cᵢ` ticks, with one named change in each tick.
//!
//! The model reads all 16 lanes at once, so the grid also serializes the lanes **against each
//! other**. Musical step `s` spans `D(s) = max(1, Σᵢ cᵢ(s))` ticks. In these ticks, the lanes
//! take their turns in ascending lane index. Each lane does these steps:
//!
//! 1. It shows its **waiting** tick until its turn.
//! 2. It applies its `cᵢ` change ticks, one for each global tick.
//! 3. It **freezes** on its settled tick until the musical step ends.
//!
//! ```text
//! musical step s: |<----------------- D(s) = 4 ------------------>|
//! lane 0 (c=3):    change   change   change(settled) ─freeze──────
//! lane 1 (c=0):    ─freeze──────────────freeze──────────freeze────
//! lane 2 (c=1):    ─wait────────wait────────wait────  change(settled)
//! ```
//!
//! **Thus the grid carries one change, of one lane, in each tick** (ADR-0001). Each other lane
//! does not change, and the rim copy of the model predicts that for free. The io also tells
//! which lane changes (its `acting` column) and which change slot (the `change` one-hot). A
//! leak across lanes can only *displace* a real change. It cannot add a change next to a real
//! change. That is the reason for the serialization of the lanes.
//!
//! The serialization makes the grid longer. Over the corpus, `Σ` against `max` is ~1.96× for
//! the full songs, and ~1.65× over the prefix that a run reaches.
//!
//! The alignment runs **once**, into [`AlignedGrid::locals`]: for each global tick, the
//! expanded tick that each lane shows. Each view of a tick is a gather from that one array:
//! the io, the sound flags, the collection masks and the clock. Thus the views always agree.
//!
//! Two columns are the exception: `acting` and the global stack bit. They belong to the
//! *global* tick, not to the gathered lane tick. A waiting or frozen lane shows a lane tick
//! that named a change at its own time. Thus the grid calculates the two columns again and
//! writes them over the lane tick (see [`LaneTickOverlay`]). The overlay also removes the old
//! restrike bits of a waiting lane ([`LaneTickOverlay::waiting`]).
//!
//! **The lead-in** ([`IoConfig::opening_lead_in`]) is the same rule, applied to musical step
//! 0. The expanded stream of each lane starts with a pre-turn lane tick and one change that
//! names the instrument. Thus `Σᵢ cᵢ(0) = LANES`, and lane `c` names its instrument at global
//! tick `c`:
//!
//! ```text
//! lead-in:       |<--------- D(0) = 16 --------->|
//! lane 0:         instr(settled) ─freeze─────────
//! lane 1:         wait   instr(settled) ─freeze──
//! lane 15:        wait   wait   …   instr(settled)
//! ```
//!
//! Thus the 16 instrument choices are an autoregressive chain, not 16 independent draws from
//! a zero state. Global tick 0 is a *target*, as each other tick is. The start latents of the
//! model predict it (see
//! [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents)).
//! Thus the grid uses no synthetic first tick, and the loss supervises the start of a song.
//!
//! **Windows, not full songs.** The io of a tick is `16 × io_dim` wide (~12.1k floats at the
//! default layout). A full curriculum prefix of ~11.5k ticks is thus ~560 MB on the host.
//! [`AlignedSong::window_io`] writes one training window (~9 MB at 192 ticks) into one host
//! buffer, for one upload.
//!
//! One song has one grid, and its length differs from the length of each other song. So a
//! batch holds one song (`batch_size = 1`).

use crate::auto_regressive::model::LANES;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, LaneTickOverlay, SingleTickNotes, expand_lane};

/// The slice of one musical step in the expanded stream of one lane.
///
/// A lane gives `changes` global ticks to the musical step, and it is **frozen** for the
/// other ticks. The change ticks are the *last* `changes` ticks of the slice. In the lead-in,
/// the pre-turn lane tick comes before them. In each later musical step, each tick of the
/// slice is a change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MusicalStepSpan {
    /// The first expanded tick of the musical step.
    pub(crate) start: usize,
    /// The number of expanded ticks of the musical step in the stream of this lane.
    pub(crate) len: usize,
    /// The number of those ticks that **name a change**: `cᵢ(s)`, the part of this lane in the
    /// width of the global musical step. It is `0` on a musical step of holds. There, the lane
    /// is frozen at each tick and adds no tick to the grid.
    pub(crate) changes: usize,
}

impl MusicalStepSpan {
    /// The settled tick of the lane: the full musical step. The lane freezes on it after its
    /// turn.
    pub(crate) const fn settled(&self) -> usize {
        self.start + self.len - 1
    }

    /// The tick that the lane shows while it is **waiting** for its turn: the tick before its
    /// first change. In each musical step after the first, this is the settled tick of the
    /// previous musical step. At musical step 0, it is the pre-turn lane tick of the lead-in,
    /// which exists only for this use. A lane with no changes does not wait, and it shows
    /// its own settled tick.
    ///
    /// The saturation covers the one case with no previous tick: musical step 0 with the
    /// lead-in *off* (its A/B control). There, the lane shows its own first tick too early.
    /// No better tick exists, because the lead-in is the part that supplies that tick, and
    /// the knob disables it.
    pub(crate) const fn waiting(&self) -> usize {
        self.change(0).saturating_sub(1)
    }

    /// The `j`-th change tick of this lane (`j < changes`). The change ticks are the *last*
    /// `changes` ticks of the slice. Each tick before them is the pre-turn lane tick of the
    /// lead-in.
    pub(crate) const fn change(&self, j: usize) -> usize {
        self.start + self.len - self.changes + j
    }
}

/// Cuts the **expanded** stream of a lane into musical steps. Each musical step is the run
/// `[stack_bit=true…, stack_bit=false]` that its settled tick ends. Each musical step also
/// counts its ticks that name a change (see [`MusicalStepSpan`]).
pub(crate) fn segment_musical_steps(expanded: &[SingleTickNotes]) -> Vec<MusicalStepSpan> {
    let mut musical_steps = Vec::new();
    let mut i = 0;
    while i < expanded.len() {
        let start = i;
        // The stack bit looks ahead. A musical step is a run of "more ticks follow" (bit=1)
        // ticks, and its settled tick (bit=0) ends it. A musical step of one tick is one tick
        // with bit=0.
        while i < expanded.len() && expanded[i].stack_bit {
            i += 1;
        }
        if i < expanded.len() {
            i += 1; // Take the settled (bit=0) tick that ends the musical step.
        }
        let changes = expanded[start..i].iter().filter(|t| t.change.is_some()).count();
        musical_steps.push(MusicalStepSpan {
            start,
            len: i - start,
            changes,
        });
    }
    musical_steps
}

/// The expanded lanes of one song and their musical steps: the host skeleton of the grid,
/// with no device.
pub(crate) struct ArGridPlan {
    /// For each lane, the expanded tick stream.
    pub(crate) expanded: Vec<Vec<SingleTickNotes>>,
    /// For each lane, its slice of each musical step (see [`segment_musical_steps`]).
    pub(crate) musical_steps: Vec<Vec<MusicalStepSpan>>,
    /// For each lane and each expanded tick, the pitch-class bitmask of the settled
    /// collection. Bit `p` is 1 when pitch class `p` is in the running collection of the lane.
    /// **Only the metrics use it.** It feeds the `note_on/in_mask` metric, and never the io
    /// or the loss. The io carries only content that comes from the MIDI, never an analyzer
    /// annotation.
    pub(crate) tick_masks: Vec<Vec<u16>>,
    /// The number of musical steps of the song (the same for each lane).
    pub(crate) n_musical_steps: usize,
}

impl ArGridPlan {
    /// Expands each lane and cuts it into musical steps. All 16 lanes must have the same
    /// number of musical steps, because they are the musical time of one song.
    pub(crate) fn new(song: &ChannelsNotes, io: &IoConfig) -> Self {
        // Each lane gets the same lead-in slice of two ticks. The alignment (`align`) makes
        // it "lane `c` names its instrument at global tick `c`". It serializes the 16
        // instrument changes, one for each global tick, as for each other musical step.
        let expanded: Vec<Vec<SingleTickNotes>> = (0..LANES)
            .map(|c| expand_lane(&song.channels[c].notes, io, io.opening_lead_in))
            .collect();
        let tick_masks: Vec<Vec<u16>> = (0..LANES)
            .map(|c| {
                // Calculate one mask for each MUSICAL STEP, before the expansion. Then map the
                // masks to the expanded ticks (each tick gets the mask of its musical step).
                let mut musical_step_masks =
                    crate::utils::frame_analysis::settled_musical_step_masks(
                        song.channels[c].notes.iter().map(|t| t.note_on.as_slice()),
                    );
                // The lead-in is a synthetic musical step before the song, and it does not
                // sound. It gets a `0` ("no reference") mask, which moves the real musical
                // steps by one.
                if io.opening_lead_in {
                    musical_step_masks.insert(0, 0);
                }
                musical_step_masks_to_ticks(&expanded[c], &musical_step_masks)
            })
            .collect();
        let musical_steps: Vec<Vec<MusicalStepSpan>> =
            expanded.iter().map(|e| segment_musical_steps(e)).collect();
        let n_musical_steps = musical_steps[0].len();
        for lane in &musical_steps[1..] {
            assert_eq!(n_musical_steps, lane.len(), "lanes disagree on musical-step count");
        }
        Self {
            expanded,
            musical_steps,
            tick_masks,
            n_musical_steps,
        }
    }

    /// The number of global ticks of the **lead-in**, before the first musical step of the
    /// song. It is `D(0)` (= `LANES`: one instrument change for each lane) when the lead-in is
    /// on, and `0` when it is off. A tick budget that counts "ticks of the song itself" must
    /// add this number. The start latents use no tick. They start the sequence below
    /// `in_proj`, and the output at the last start latent predicts grid tick 0. Thus they add
    /// no grid position.
    pub(crate) fn lead_in_ticks(&self, io: &IoConfig) -> usize {
        if io.opening_lead_in && self.n_musical_steps > 0 {
            self.d_of(0)
        } else {
            0
        }
    }

    /// `D(s)`: the width of the grid at musical step `s`. It is the **sum** of the change
    /// counts of the 16 lanes, and at least 1. Thus a musical step with no change still
    /// takes one tick and keeps its duration.
    ///
    /// The sum, not the max, makes the grammar global: a tick holds at most one change of one
    /// lane. A musical step with no change takes one tick with both rules. Thus only the
    /// musical steps with changes get longer.
    pub(crate) fn d_of(&self, s: usize) -> usize {
        (0..LANES)
            .map(|c| self.musical_steps[c][s].changes)
            .sum::<usize>()
            .max(1)
    }

    /// The number of full musical steps for a budget of `budget` global ticks, and the exact
    /// tick count of those musical steps. The method never splits a musical step, so the tick
    /// count can **go past** `budget`, up to the end of a musical step. `usize::MAX` ⇒ the
    /// full song.
    pub(crate) fn ticks_for(&self, budget: usize) -> (usize, usize) {
        let mut needed_musical_steps = 0usize;
        let mut acc = 0usize;
        while needed_musical_steps < self.n_musical_steps && acc < budget {
            acc += self.d_of(needed_musical_steps);
            needed_musical_steps += 1;
        }
        (needed_musical_steps, acc)
    }

    /// Calculates the alignment: a flat index for each (tick, lane), and the two columns that
    /// the gather cannot supply (see [`LaneTickOverlay`]).
    ///
    /// In a musical step, the lanes take their turns in **ascending lane index**. The fingers
    /// of a lane use the same order. A lane shows its waiting tick until its turn. Then it
    /// applies its changes, one for each global tick. Then it freezes on its settled tick.
    ///
    /// `LaneOrder::Random` draws a new channel→lane map at each parse. Thus the ascending
    /// index gives a new musical order at each pass, and the position tells nothing.
    pub(crate) fn align(&self, budget: usize) -> AlignedGrid {
        let (needed_musical_steps, ticks) = self.ticks_for(budget);
        let mut locals: Vec<u32> = Vec::with_capacity(ticks * LANES);
        let mut clock_positions: Vec<usize> = Vec::with_capacity(ticks);
        let mut acting: Vec<Option<u8>> = Vec::with_capacity(ticks);
        let mut musical_step_more: Vec<bool> = Vec::with_capacity(ticks);
        let mut waiting: Vec<bool> = Vec::with_capacity(ticks * LANES);
        for s in 0..needed_musical_steps {
            let d = self.d_of(s);
            // The start of the turn of each lane in the musical step: the running sum of the
            // change counts of the lanes before it.
            let mut offsets = [0usize; LANES];
            let mut acc = 0usize;
            for (c, offset) in offsets.iter_mut().enumerate() {
                *offset = acc;
                acc += self.musical_steps[c][s].changes;
            }
            for dd in 0..d {
                clock_positions.push(s);
                musical_step_more.push(dd + 1 < d);
                let mut actor = None;
                for (c, &offset) in offsets.iter().enumerate() {
                    let span = self.musical_steps[c][s];
                    let changes = span.changes;
                    waiting.push(dd < offset);
                    let local = if dd < offset {
                        span.waiting() // Before its turn.
                    } else if dd < offset + changes {
                        actor = Some(c as u8);
                        span.change(dd - offset) // Its turn: one named change in each tick.
                    } else {
                        span.settled() // After its turn: frozen until the musical step ends.
                    };
                    locals.push(local as u32);
                }
                acting.push(actor);
            }
        }
        AlignedGrid {
            t_global: ticks,
            locals,
            clock_positions,
            acting,
            musical_step_more,
            waiting,
        }
    }
}

/// Maps the masks of the MUSICAL STEPS to the expanded stream of TICKS: each expanded tick
/// gets the mask of its musical step. The map follows the stack grammar. The LAST tick of a
/// musical step has `stack_bit == 0`, so the musical-step index increases after each settled
/// tick. A musical step with no mask (a defensive case) gets `0` = "no reference".
fn musical_step_masks_to_ticks(
    ticks: &[SingleTickNotes],
    musical_step_masks: &[u16],
) -> Vec<u16> {
    let mut out = Vec::with_capacity(ticks.len());
    let mut musical_step = 0usize;
    for tick in ticks {
        out.push(musical_step_masks.get(musical_step).copied().unwrap_or(0));
        if !tick.stack_bit {
            musical_step += 1;
        }
    }
    out
}

/// The alignment: for each global tick, the expanded tick that each lane shows.
pub(crate) struct AlignedGrid {
    /// The number of global ticks of the grid.
    pub(crate) t_global: usize,
    /// `[t_global * 16]`, lane-major in a tick. This is the order that the model reads
    /// (`[t][lane][io]`).
    pub(crate) locals: Vec<u32>,
    /// `[t_global]`: the musical-step index of each global tick. This is the frozen clock
    /// value: each tick of a musical step has the same value.
    pub(crate) clock_positions: Vec<usize>,
    /// `[t_global]`: the lane that changes at this tick, or `None` on a musical step with no
    /// change. It is the `acting` one-hot of the io across the lanes, with `None` as the 17th
    /// outcome.
    pub(crate) acting: Vec<Option<u8>>,
    /// `[t_global]`: the **global** stack bit. It is 1 when more ticks of this musical step
    /// follow. The overlay writes it into the stack column of each lane (see
    /// [`LaneTickOverlay`]).
    pub(crate) musical_step_more: Vec<bool>,
    /// `[t_global * 16]`, lane-major: `true` when the lane is WAITING for its turn, thus
    /// when it shows a lane tick of an earlier musical step. Its restrike pulse is then old
    /// (see [`LaneTickOverlay::waiting`]).
    pub(crate) waiting: Vec<bool>,
}

impl AlignedGrid {
    /// The overlay for one `(tick, lane)`: the columns that belong to the global tick, not
    /// to the gathered lane tick.
    pub(crate) fn overlay(&self, t: usize, c: usize) -> LaneTickOverlay {
        LaneTickOverlay {
            acting: self.acting[t] == Some(c as u8),
            stack_bit: self.musical_step_more[t],
            waiting: self.waiting[t * LANES + c],
        }
    }
}

/// The plan of a song and its alignment: all that the trainer needs to cut windows.
pub(crate) struct AlignedSong {
    /// The expanded lanes and their musical steps.
    pub(crate) plan: ArGridPlan,
    /// The alignment of the lanes on the grid.
    pub(crate) grid: AlignedGrid,
}

impl AlignedSong {
    /// Expands one song, cuts it into musical steps and aligns it. The grid covers at least
    /// `budget` global ticks (up to the end of a musical step). `usize::MAX` ⇒ the full song.
    pub(crate) fn new(song: &ChannelsNotes, io: &IoConfig, budget: usize) -> Self {
        let plan = ArGridPlan::new(song, io);
        let grid = plan.align(budget);
        Self { plan, grid }
    }

    /// As [`Self::new`], but `budget` counts ticks of **the song itself**. The method adds
    /// the ticks of the lead-in ([`ArGridPlan::lead_in_ticks`]) to the budget. Thus a caller
    /// that asks for `n` ticks always gets `n` ticks of music, for each width of the lead-in.
    /// Returns the grid and the number of lead-in ticks before the song.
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

    /// The number of global ticks of the grid.
    pub(crate) fn t_global(&self) -> usize {
        self.grid.t_global
    }

    /// The expanded tick that lane `c` shows at global tick `t`.
    fn tick_at(&self, t: usize, c: usize) -> &SingleTickNotes {
        &self.plan.expanded[c][self.grid.locals[t * LANES + c] as usize]
    }

    /// The io of the window as one host buffer, `[len · 16 · io_dim]`, in the
    /// `[tick][lane][io]` order of the model. One upload sends it to the device.
    pub(crate) fn window_io(&self, start: usize, len: usize, io: &IoConfig) -> Vec<f32> {
        let io_dim = io.io_dim();
        let mut out = vec![0.0f32; len * LANES * io_dim];
        for t in 0..len {
            for c in 0..LANES {
                let at = (t * LANES + c) * io_dim;
                self.tick_at(start + t, c).write_io_with(
                    &mut out[at..at + io_dim],
                    io,
                    c == crate::song::instruments::DRUM_LANE,
                    self.grid.overlay(start + t, c),
                );
            }
        }
        out
    }

    /// `[len · 16]`: `1.0` where the lane sounds at that global tick. The loss weight of the
    /// lane ticks that sound (`active_channel_loss_weight`) and the metrics of the voiced
    /// population read it.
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

    /// `[len · 16 · 12]`: the pitch-class mask of the settled collection for each lane tick,
    /// unpacked from the bitmask. Only the metrics use it (see [`ArGridPlan::tick_masks`]).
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

    /// The musical-step indices of the window: the positions of the clock of the model (frozen
    /// across a stack).
    pub(crate) fn window_clock(&self, start: usize, len: usize) -> &[usize] {
        &self.grid.clock_positions[start..start + len]
    }

    /// [`Self::window_io`], completed to exactly `len` ticks by a **tail fill**. The tail fill
    /// repeats the last real tick, as a freeze does. Thus the JIT sees one window shape, and
    /// the tail fill stays in the training distribution. The validity mask of the caller gives
    /// the target ticks of the tail fill zero weight in the loss and the metrics. Their only
    /// cost is the fixed shape.
    pub(crate) fn window_io_filled(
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
        let tick_width = LANES * io.io_dim();
        let last = out[(real - 1) * tick_width..real * tick_width].to_vec();
        for _ in real..len {
            out.extend_from_slice(&last);
        }
        out
    }

    /// [`Self::window_active`], completed to `len` ticks by a tail fill of zeros. A tick of the
    /// tail fill does not sound and is not a changed tick. Thus each masked metric excludes it.
    pub(crate) fn window_active_filled(&self, start: usize, real: usize, len: usize) -> Vec<f32> {
        let mut out = self.window_active(start, real);
        out.resize(len * LANES, 0.0);
        out
    }

    /// [`Self::window_collection`], completed to `len` ticks by a tail fill of zeros. A mask of
    /// all zeros means "no reference here", and the in-mask metric excludes it.
    pub(crate) fn window_collection_filled(
        &self,
        start: usize,
        real: usize,
        len: usize,
    ) -> Vec<f32> {
        let mut out = self.window_collection(start, real);
        out.resize(len * LANES * 12, 0.0);
        out
    }

    /// [`Self::window_clock`], completed to `len` ticks by a tail fill. The tail fill repeats
    /// the last real position, because it is a hold, and a hold does not move the clock.
    pub(crate) fn window_clock_filled(&self, start: usize, real: usize, len: usize) -> Vec<usize> {
        let mut out = self.window_clock(start, real).to_vec();
        let last = out.last().copied().unwrap_or(0);
        out.resize(len, last);
        out
    }

    /// Whether a lane sounds at one or more ticks of the aligned prefix. A song with no note
    /// in the curriculum prefix teaches only rests, and the many real rests of the corpus
    /// already teach them.
    pub(crate) fn has_any_note(&self) -> bool {
        (0..self.grid.t_global).any(|t| (0..LANES).any(|c| self.tick_at(t, c).has_any_note()))
    }
}

#[cfg(test)]
mod tests;
