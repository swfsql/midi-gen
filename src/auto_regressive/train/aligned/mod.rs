//! One song's **globally-aligned grid** — the AR's training data.
//!
//! Each of the 16 lanes is stack-expanded independently (`song::note_sequence::expand_lane`),
//! which makes them *ragged*: a musical step where lane `i` changes `cᵢ` slots serializes
//! into `cᵢ` ticks, one named change each. The AR reads all 16 lanes at once, and the lanes
//! are serialized **against each other** too: musical step `s` spans
//! `D(s) = max(1, Σᵢ cᵢ(s))` ticks, in which the lanes take their turns in ascending index
//! order. A lane holds its **waiting** tick until its turn, lays down its `cᵢ` change-ticks
//! one per global tick, then **freezes** on its settled tick until the musical step ends.
//!
//! ```text
//! musical step s: |<----------------- D(s) = 4 ------------------>|
//! lane 0 (c=3):    change   change   change(settled) ─freeze──────
//! lane 1 (c=0):    ─freeze──────────────freeze──────────freeze────
//! lane 2 (c=1):    ─wait────────wait────────wait────  change(settled)
//! ```
//!
//! **So the grid carries one change, of one lane, per tick.** Every other lane is literally
//! static — exactly what the model's rim copy predicts for free — and the io says outright
//! which lane is moving (its `acting` column) and which of its slots (the `change` one-hot).
//! A cross-lane leak can then only *displace* a real event, never ride alongside one, which
//! is the whole reason the lanes are serialized. It costs width: measured over the corpus,
//! `Σ` against `max` is ~1.96× pooled and ~1.65× over the prefix a run actually reaches.
//!
//! The alignment is resolved **once** into [`AlignedGrid::locals`] — per global tick, which
//! expanded tick each lane shows — and every per-tick view (the io, the active flags, the
//! collection masks, the clock) is then a pure gather off that one array, so they cannot
//! drift out of lockstep. The two columns that are a property of the *global* tick rather
//! than of the gathered lane tick — `acting`, and the global stack bit — are the
//! exception: a waiting or frozen lane shows a lane tick that named a change when it was
//! current, so the grid recomputes both and overlays them (see [`LaneTickOverlay`]). The
//! overlay also drops the stale restrike bits of a waiting lane
//! ([`LaneTickOverlay::waiting`]).
//!
//! **The opening lead-in** ([`IoConfig::opening_lead_in`]) is this same rule applied to
//! musical step 0. Every lane's expanded
//! stream opens with a pre-turn lane tick and one instrument-establishing change, so
//! `Σᵢ cᵢ(0) = LANES` and lane `c` establishes at global tick `c`:
//!
//! ```text
//! lead-in:       |<--------- D(0) = 16 --------->|
//! lane 0:         instr(settled) ─freeze─────────
//! lane 1:         wait   instr(settled) ─freeze──
//! lane 15:        wait   wait   …   instr(settled)
//! ```
//!
//! So the 16 instrument choices are an autoregressive chain instead of 16 marginals drawn
//! independently from zero state. Global tick 0 is a *target* like every other tick — the
//! model's start latents predict it (see
//! [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents)),
//! so no synthetic opening tick is spent and how a song opens is supervised.
//!
//! **Windows, not whole songs.** The io is `16 × io_dim` wide (~12.1k floats per tick at the
//! production layout), so a whole ~11.5k-tick curriculum prefix would be ~560 MB host-side.
//! [`AlignedSong::window_io`] materializes one training window (~9 MB at 192 ticks) as a
//! single host buffer for one upload.
//!
//! One song has one grid, and its length differs from the length of each other song. So a
//! batch holds one song (`batch_size = 1`).

use crate::auto_regressive::model::LANES;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, LaneTickOverlay, SingleTickNotes, expand_lane};

/// One lane's slice of one musical step, in its own expanded stream.
///
/// A lane contributes `changes` global ticks to the musical step and is **frozen** for the
/// rest of it. The change ticks are the *last* `changes` of the slice: the lead-in's pre-turn
/// lane tick sits ahead of them, and the slice of every later musical step is all changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MusicalStepSpan {
    /// First expanded tick of the musical step.
    pub(crate) start: usize,
    /// How many expanded ticks the musical step spans in this lane's own stream.
    pub(crate) len: usize,
    /// How many of them **name a change** — `cᵢ(s)`, this lane's contribution to the width of
    /// the global musical step. `0` on a hold musical step, where the lane is frozen
    /// throughout and costs the grid nothing.
    pub(crate) changes: usize,
}

impl MusicalStepSpan {
    /// The lane's settled tick — the full musical step, and what it freezes on once its turn
    /// is over.
    pub(crate) const fn settled(&self) -> usize {
        self.start + self.len - 1
    }

    /// The tick the lane shows while **waiting** its turn: the tick before its first change.
    /// For every musical step but the first that is the settled tick of the previous musical
    /// step; at musical step 0 it is the opening lead-in's pre-turn lane tick, which exists for
    /// exactly this reason. A lane with no changes waits for nothing and reads its own settled
    /// tick.
    ///
    /// The saturation covers the one case with no predecessor at all — musical step 0 with
    /// the lead-in *off* (its A/B control), where the lane degrades to showing its own first
    /// tick early. There is nothing better to show: the construction that supplies that tick
    /// is the very thing that knob turns off.
    pub(crate) const fn waiting(&self) -> usize {
        self.change(0).saturating_sub(1)
    }

    /// This lane's `j`-th change tick (`j < changes`). The change ticks are the *last*
    /// `changes` of the slice — everything before them is the lead-in's pre-turn lane tick.
    pub(crate) const fn change(&self, j: usize) -> usize {
        self.start + self.len - self.changes + j
    }
}

/// Segment a lane's **expanded** stream into musical steps: each musical step is the run
/// `[stack_bit=true…, stack_bit=false]` terminated by the settled tick, and each musical step
/// counts how many of its ticks name a change (see [`MusicalStepSpan`]).
pub(crate) fn segment_musical_steps(expanded: &[SingleTickNotes]) -> Vec<MusicalStepSpan> {
    let mut musical_steps = Vec::new();
    let mut i = 0;
    while i < expanded.len() {
        let start = i;
        // look-ahead stack bit: a musical step is a run of "more coming" (bit=1) ticks
        // terminated by the settled/last tick (bit=0). A normal single tick has bit=0 (a
        // 1-tick musical step).
        while i < expanded.len() && expanded[i].stack_bit {
            i += 1;
        }
        if i < expanded.len() {
            i += 1; // consume the settled (bit=0) tick that ends the musical step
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

/// One song's stack-expanded lanes and their musical-step segmentation — the host-side
/// skeleton of the grid, with no device involved.
pub(crate) struct ArGridPlan {
    /// Per lane, the stack-expanded tick stream.
    pub(crate) expanded: Vec<Vec<SingleTickNotes>>,
    /// Per lane, its slice of each musical step (see [`segment_musical_steps`]).
    pub(crate) musical_steps: Vec<Vec<MusicalStepSpan>>,
    /// Per lane, per expanded tick, the settled-collection pitch-class bitmask (bit `p` =
    /// pitch class `p` is in the lane's running collection). **Metric-only** — it feeds the
    /// in-mask-mass metric and never the io or the loss (the standing V3 io principle:
    /// io carries codec-minimal MIDI-derivable content, never analyzer annotations).
    pub(crate) tick_masks: Vec<Vec<u16>>,
    pub(crate) n_musical_steps: usize,
}

impl ArGridPlan {
    /// Expand + segment every lane. All 16 lanes must agree on the musical-step count (they
    /// are the same song's timeline).
    pub(crate) fn new(song: &ChannelsNotes, io: &IoConfig) -> Self {
        // Every lane gets the same two-tick lead-in slice; the alignment below is what turns
        // it into "lane `c` establishes its instrument at global tick `c`", by serializing
        // the 16 establishments one per global tick like the changes of any other musical
        // step.
        let expanded: Vec<Vec<SingleTickNotes>> = (0..LANES)
            .map(|c| expand_lane(&song.channels[c].notes, io, io.opening_lead_in))
            .collect();
        let tick_masks: Vec<Vec<u16>> = (0..LANES)
            .map(|c| {
                // per-MUSICAL-STEP masks are computed on the pre-expansion musical steps, then
                // mapped onto the expanded ticks (every tick inherits the mask of its musical
                // step).
                let mut musical_step_masks =
                    crate::utils::frame_analysis::settled_musical_step_masks(
                        song.channels[c].notes.iter().map(|t| t.note_on.as_slice()),
                    );
                // the lead-in is a synthetic musical step ahead of the song and sounds nothing,
                // so it takes a `0` ("no reference") mask and shifts the real musical steps by
                // one.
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

    /// How many global ticks the **opening lead-in** spends before the song's first musical
    /// step — `D(0)` (= `LANES`: one instrument establishment per lane) when the lead-in is
    /// on, `0` when it is off. A tick budget that means "this much actual song" has to be
    /// widened by this. (The start latents cost no tick at all. They open the sequence below
    /// `in_proj`, and the output at the last one predicts grid tick 0, so they add no grid
    /// position.)
    pub(crate) fn lead_in_ticks(&self, io: &IoConfig) -> usize {
        if io.opening_lead_in && self.n_musical_steps > 0 {
            self.d_of(0)
        } else {
            0
        }
    }

    /// `D(s)` — the grid's width at musical step `s`: the **sum** of the 16 lanes'
    /// serialized-change counts (at least 1, so a musical step where nothing changes still
    /// occupies one tick and carries its duration).
    ///
    /// The sum, not the max, is what makes the grammar global: a tick holds at most one
    /// change of one lane. A musical step where nothing changes costs one tick either way, so
    /// the widening lands entirely on event musical steps.
    pub(crate) fn d_of(&self, s: usize) -> usize {
        (0..LANES)
            .map(|c| self.musical_steps[c][s].changes)
            .sum::<usize>()
            .max(1)
    }

    /// How many whole musical steps fit in the requested global-tick budget, and the exact
    /// tick count they span. Musical steps are never split, so the tick count
    /// **overshoots** `budget` up to the musical step boundary. `usize::MAX` ⇒ the whole song.
    pub(crate) fn ticks_for(&self, budget: usize) -> (usize, usize) {
        let mut needed_musical_steps = 0usize;
        let mut acc = 0usize;
        while needed_musical_steps < self.n_musical_steps && acc < budget {
            acc += self.d_of(needed_musical_steps);
            needed_musical_steps += 1;
        }
        (needed_musical_steps, acc)
    }

    /// Resolve the freeze/alignment recurrence into a flat per-(tick, lane) index, plus the
    /// two columns the gather cannot supply (see [`LaneTickOverlay`]).
    ///
    /// Within a musical step the lanes take their turns in **ascending lane index**, the same
    /// order the fingers already take inside a lane. A lane holds its waiting tick until its turn,
    /// lays down its changes one per global tick, then freezes on its settled tick.
    /// `LaneOrder::Random` redraws the channel→lane map per parse, so ascending index is a
    /// fresh musical order every pass and nothing can be read off the position.
    pub(crate) fn align(&self, budget: usize) -> AlignedGrid {
        let (needed_musical_steps, ticks) = self.ticks_for(budget);
        let mut locals: Vec<u32> = Vec::with_capacity(ticks * LANES);
        let mut clock_positions: Vec<usize> = Vec::with_capacity(ticks);
        let mut acting: Vec<Option<u8>> = Vec::with_capacity(ticks);
        let mut musical_step_more: Vec<bool> = Vec::with_capacity(ticks);
        let mut waiting: Vec<bool> = Vec::with_capacity(ticks * LANES);
        for s in 0..needed_musical_steps {
            let d = self.d_of(s);
            // where each lane's turn starts inside the musical step: the running sum of the
            // earlier lanes' change counts.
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
                        span.waiting() // still waiting its turn
                    } else if dd < offset + changes {
                        actor = Some(c as u8);
                        span.change(dd - offset) // its turn: one named change per tick
                    } else {
                        span.settled() // done, frozen for the rest of the musical step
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

/// Map per-MUSICAL-STEP masks onto an expanded per-TICK stream: every expanded tick inherits
/// the mask of its musical step. Alignment rides the stack grammar — the LAST tick of a
/// musical step has `stack_bit == 0`, so the musical step index advances after each settled
/// tick. Missing musical steps (defensive) inherit `0` = "no reference".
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

/// The resolved alignment: for every global tick, which expanded tick each lane shows.
pub(crate) struct AlignedGrid {
    pub(crate) t_global: usize,
    /// `[t_global * 16]`, lane-major within a tick — the same order the model reads
    /// (`[t][ch][io]`).
    pub(crate) locals: Vec<u32>,
    /// `[t_global]` — the musical-step index of each global tick (the frozen clock value:
    /// every tick of a musical step shares it).
    pub(crate) clock_positions: Vec<usize>,
    /// `[t_global]` — which lane changes at this tick, `None` on a musical step where nothing
    /// changes anywhere. The io's `acting` one-hot across the lanes, and the 17th outcome.
    pub(crate) acting: Vec<Option<u8>>,
    /// `[t_global]` — the **global** stack bit: do more ticks of this musical step follow?
    /// Overlaid onto every lane's stack column (see [`LaneTickOverlay`]).
    pub(crate) musical_step_more: Vec<bool>,
    /// `[t_global * 16]`, lane-major — is this lane still WAITING its turn, i.e. showing a lane
    /// tick from an earlier musical step? Its restrike pulse is then stale (see
    /// [`LaneTickOverlay::waiting`]).
    pub(crate) waiting: Vec<bool>,
}

impl AlignedGrid {
    /// The overlay for one `(tick, lane)` — the two columns that are a property of the
    /// global tick rather than of the gathered lane tick.
    pub(crate) fn overlay(&self, t: usize, c: usize) -> LaneTickOverlay {
        LaneTickOverlay {
            acting: self.acting[t] == Some(c as u8),
            stack_bit: self.musical_step_more[t],
            waiting: self.waiting[t * LANES + c],
        }
    }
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

    /// [`Self::window_io`], completed to exactly `len` ticks by a **tail fill** that repeats the
    /// last real tick — the freeze semantics again, so the JIT sees one window shape and the
    /// tail fill stays in-distribution. The caller's validity mask gives the tail-fill target
    /// ticks zero weight in the loss and the metrics, so they cost nothing but a fixed shape.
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

    /// [`Self::window_active`], completed to `len` ticks by a tail fill of zeros: a tail-fill
    /// tick is neither active nor a changed tick, so every masked metric excludes it
    /// automatically.
    pub(crate) fn window_active_filled(&self, start: usize, real: usize, len: usize) -> Vec<f32> {
        let mut out = self.window_active(start, real);
        out.resize(len * LANES, 0.0);
        out
    }

    /// [`Self::window_collection`], completed to `len` ticks by a tail fill of zeros (an
    /// all-zero mask reads as "no reference here" and is excluded from the in-mask metric).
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

    /// [`Self::window_clock`], completed to `len` ticks by a tail fill that repeats the last
    /// real position (the tail fill is a hold, and a hold does not advance the clock).
    pub(crate) fn window_clock_filled(&self, start: usize, real: usize, len: usize) -> Vec<usize> {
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
