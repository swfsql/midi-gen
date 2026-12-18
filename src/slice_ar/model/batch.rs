//! Plain-device tensor batches for [`super::SliceAr`].
//!
//! [`SliceBatch`] packs a batch of right-padded step sequences into integer index tensors and a
//! float context tensor. Every tensor in [`SliceBatch`] lives on the plain device so it enters
//! the tracked forward pass as a constant without adding graph steps.
//!
//! A song is a sequence of **steps**. Step `0` is the roster step, which declares the
//! [`Roster`]. Step `i >= 1` is slice `i - 1`. A batch whose window starts at step `0` holds the
//! roster step at position `0` ([`SliceBatch::roster_step`]). Every batch also holds the roster of
//! each row, because the voice output head scores the declared voices of the row.

use crate::song::instruments::{MELODIC_GROUPS, NUM_MELODIC_INSTRUMENTS};
use crate::song::slice::{
    Event, EventKind, MAX_VOICES, PITCH_CLASS_BINS, Roster, SLICE_CONTEXT_DIM, Slice,
    SliceContextTracker, SliceSong,
};
use burn::prelude::*;
use burn::tensor::TensorData;

/// The roster output class that ends the roster (one past the last instrument index).
pub const ROSTER_END_CLASS: usize = NUM_MELODIC_INSTRUMENTS;

/// The number of roster output classes: every instrument index plus [`ROSTER_END_CLASS`].
pub const ROSTER_CLASSES: usize = NUM_MELODIC_INSTRUMENTS + 1;

/// One row of a [`SliceBatch`]: the roster of a song, a window of its slices, and an optional
/// style tier.
#[derive(Clone, Copy, Debug)]
pub struct BatchRow<'a> {
    /// The roster of the song.
    pub roster: &'a Roster,
    /// The slices of the window. A batch with a roster step puts the roster step before them.
    pub slices: &'a [Slice],
    /// The causal context snapshot before each slice (`slices.len()` entries).
    pub context: &'a [[f32; SLICE_CONTEXT_DIM]],
    /// Optional style tier (`0..num_style_tiers`), or `None` for unconditioned.
    pub style_tier: Option<u8>,
}

impl<'a> BatchRow<'a> {
    /// Return the row for steps `start..end` of `song`, with `context` from
    /// [`SliceSong::causal_context`].
    ///
    /// Step `0` is the roster step and step `i >= 1` is slice `i - 1`. The caller sets
    /// `roster_step = (start == 0)` on the batch. A range past the song end gives an empty row.
    pub fn window(
        song: &'a SliceSong,
        context: &'a [[f32; SLICE_CONTEXT_DIM]],
        start: usize,
        end: usize,
    ) -> Self {
        assert_eq!(song.len(), context.len());
        let len = song.len();
        let lo = start.saturating_sub(1).min(len);
        let hi = end.saturating_sub(1).min(len).max(lo);
        Self {
            roster: &song.roster,
            slices: &song.slices[lo..hi],
            context: &context[lo..hi],
            style_tier: None,
        }
    }

    /// Attach an optional style tier to this row.
    pub fn with_style_tier(mut self, style_tier: Option<u8>) -> Self {
        self.style_tier = style_tier;
        self
    }
}

/// Convert an optional style tier into its embedding index (`0` = unconditioned, `t + 1` = tier `t`).
pub fn style_tier_index(tier: Option<u8>) -> i32 {
    tier.map_or(0, |t| t as i32 + 1)
}

/// A batch of step windows on a plain device.
///
/// Tensor shape suffixes: `b` batch, `m` steps, `k` event slots (`max_events`), `s` causal
/// musical context width ([`SLICE_CONTEXT_DIM`]), `v` voices ([`MAX_VOICES`]).
#[derive(Clone, Debug)]
pub struct SliceBatch {
    /// Number of songs in the batch.
    pub batch_size: usize,
    /// Number of step positions in the batch.
    pub seq_len: usize,
    /// Number of event slots per slice.
    pub max_events: usize,
    /// `true` when position `0` of every row is the roster step.
    ///
    /// The roster step holds no slice. Its slice tensors hold an empty slice with `delta = 0`.
    pub roster_step: bool,
    /// `true` when at least one step position in the batch is right-padded.
    pub has_padding: bool,
    /// Right-padding mask, `[b, m]`, `true` on padded steps past a song end.
    pub slice_pad_bm: Tensor<2, Bool>,
    /// Delta-time class index (`0..DELTA_BINS`), `[b, m]`.
    pub delta_bm: Tensor<2, Int>,
    /// Event kind index (`0..EVENT_KIND_BINS`, `0` = empty/End), `[b, m, k]`.
    pub ev_kind_bmk: Tensor<3, Int>,
    /// Melodic voice index (`0..MAX_VOICES`), `[b, m, k]`.
    pub ev_voice_bmk: Tensor<3, Int>,
    /// Melodic instrument index of the voice (`0..NUM_MELODIC_INSTRUMENTS`), `[b, m, k]`.
    pub ev_instr_bmk: Tensor<3, Int>,
    /// Melodic General MIDI family index of the voice (`0..NUM_MELODIC_GROUPS`), `[b, m, k]`.
    pub ev_group_bmk: Tensor<3, Int>,
    /// Melodic MIDI pitch (`0..128`), `[b, m, k]`.
    pub ev_pitch_bmk: Tensor<3, Int>,
    /// Melodic pitch class (`0..12`), `[b, m, k]`.
    pub ev_pc_bmk: Tensor<3, Int>,
    /// Melodic octave (`0..11`), `[b, m, k]`.
    pub ev_oct_bmk: Tensor<3, Int>,
    /// Drum key index (`0..NUM_DRUM_KEYS`), `[b, m, k]`.
    pub ev_drum_bmk: Tensor<3, Int>,
    /// Quantized duration bin (`0..DURATION_BINS`), `[b, m, k]`.
    pub ev_dur_bmk: Tensor<3, Int>,
    /// Quantized tempo bin (`0..TEMPO_BINS`), `[b, m, k]`.
    pub ev_tempo_bmk: Tensor<3, Int>,
    /// Drum kit index (`0..NUM_DRUM_KITS`), `[b, m, k]`.
    pub ev_kit_bmk: Tensor<3, Int>,
    /// Deterministic causal context snapshot before each step, `[b, m, SLICE_CONTEXT_DIM]`.
    pub context_bms: Tensor<3>,
    /// Instrument index of each roster voice (`0` on an inactive voice), `[b, v]`.
    pub roster_instr_bv: Tensor<2, Int>,
    /// General MIDI family index of each roster voice (`0` on an inactive voice), `[b, v]`.
    pub roster_group_bv: Tensor<2, Int>,
    /// `true` on each active roster voice, `[b, v]`.
    pub roster_active_bv: Tensor<2, Bool>,
    /// Roster output target at each roster decoder position (`0..ROSTER_CLASSES`), `[b, v]`.
    ///
    /// Position `j` holds the instrument of voice `j`, or [`ROSTER_END_CLASS`] after the last
    /// active voice.
    pub roster_target_bv: Tensor<2, Int>,
    /// `true` on each supervised roster decoder position, `[b, v]`.
    ///
    /// The positions of the active voices and the one `End` position after them are supervised.
    /// A roster of [`MAX_VOICES`] voices has no `End` position.
    pub roster_valid_bv: Tensor<2, Bool>,
    /// Style tier embedding index per row (`0` = unconditioned, `t + 1` = tier `t`), `[b]`.
    pub style_tier_b: Tensor<1, Int>,
}

impl SliceBatch {
    /// Pack variable-length rows into one right-padded [`SliceBatch`] on `device`.
    ///
    /// `device` must be a plain device (`!device.is_autodiff()`).
    pub fn from_rows(
        rows: &[BatchRow<'_>],
        roster_step: bool,
        max_events: usize,
        device: &Device,
    ) -> Self {
        Self::from_rows_padded(rows, roster_step, max_events, 0, device)
    }

    /// Pack rows into one right-padded [`SliceBatch`] of at least `min_seq_len` steps.
    ///
    /// When `roster_step` is `true`, each row gets the roster step at position `0` before its
    /// slices. Setting `min_seq_len = max_window_slices` keeps every training step at a fixed
    /// tensor shape so the GPU memory pool avoids allocator fragmentation across songs.
    pub fn from_rows_padded(
        rows: &[BatchRow<'_>],
        roster_step: bool,
        max_events: usize,
        min_seq_len: usize,
        device: &Device,
    ) -> Self {
        assert!(!rows.is_empty(), "batch must hold at least one row");
        assert!(max_events > 0, "max_events must be positive");
        assert!(
            !device.is_autodiff(),
            "SliceBatch tensors must be created on a plain device"
        );

        let b = rows.len();
        let lead = usize::from(roster_step);
        let row_len = |r: &BatchRow<'_>| r.slices.len() + lead;
        let max_real = rows.iter().map(row_len).max().unwrap_or(0);
        let m = max_real.max(min_seq_len);
        assert!(m > 0, "batch must hold at least one step");
        let k = max_events;
        let v = MAX_VOICES;
        let has_padding = rows.iter().any(|r| row_len(r) < m);

        let bm = b * m;
        let bmk = b * m * k;

        let mut pad_host = vec![true; bm];
        let mut delta_host = vec![0i32; bm];
        let mut kind_host = vec![0i32; bmk];
        let mut voice_host = vec![0i32; bmk];
        let mut instr_host = vec![0i32; bmk];
        let mut group_host = vec![0i32; bmk];
        let mut pitch_host = vec![0i32; bmk];
        let mut pc_host = vec![0i32; bmk];
        let mut oct_host = vec![0i32; bmk];
        let mut drum_host = vec![0i32; bmk];
        let mut dur_host = vec![0i32; bmk];
        let mut tempo_host = vec![0i32; bmk];
        let mut kit_host = vec![0i32; bmk];
        let mut context_host = vec![0.0f32; bm * SLICE_CONTEXT_DIM];
        let mut r_instr_host = vec![0i32; b * v];
        let mut r_group_host = vec![0i32; b * v];
        let mut r_active_host = vec![false; b * v];
        let mut r_target_host = vec![ROSTER_END_CLASS as i32; b * v];
        let mut r_valid_host = vec![false; b * v];
        let mut style_host = vec![0i32; b];

        // The roster step sees the context of an empty song at beat tick 0.
        let start_context = SliceContextTracker::new().snapshot();

        for (row, r) in rows.iter().enumerate() {
            assert_eq!(r.slices.len(), r.context.len());
            assert!(r.roster.is_prefix(), "the active roster voices must form a prefix");
            style_host[row] = style_tier_index(r.style_tier);
            let count = r.roster.active_count();
            for voice in 0..v {
                let idx = row * v + voice;
                if let Some(p) = r.roster.programs[voice] {
                    r_instr_host[idx] = p as i32;
                    r_group_host[idx] = MELODIC_GROUPS[p as usize] as i32;
                    r_active_host[idx] = true;
                    r_target_host[idx] = p as i32;
                }
                r_valid_host[idx] = voice <= count;
            }

            if roster_step {
                let bm_idx = row * m;
                pad_host[bm_idx] = false;
                let c_off = bm_idx * SLICE_CONTEXT_DIM;
                context_host[c_off..c_off + SLICE_CONTEXT_DIM].copy_from_slice(&start_context);
            }

            for (t, slice) in r.slices.iter().enumerate() {
                let bm_idx = row * m + lead + t;
                pad_host[bm_idx] = false;
                delta_host[bm_idx] = slice.delta as i32;

                let c_off = bm_idx * SLICE_CONTEXT_DIM;
                context_host[c_off..c_off + SLICE_CONTEXT_DIM].copy_from_slice(&r.context[t]);

                for (slot, &ev) in slice.events.iter().take(k).enumerate() {
                    let idx = bm_idx * k + slot;
                    kind_host[idx] = ev.kind() as i32;
                    match ev {
                        Event::Melodic {
                            voice,
                            pitch,
                            duration,
                        } => {
                            let instrument = r
                                .roster
                                .program(voice)
                                .expect("a melodic event must name an active roster voice");
                            let p_usize = pitch as usize;
                            voice_host[idx] = voice as i32;
                            instr_host[idx] = instrument as i32;
                            group_host[idx] = MELODIC_GROUPS[instrument as usize] as i32;
                            pitch_host[idx] = pitch as i32;
                            pc_host[idx] = (p_usize % PITCH_CLASS_BINS) as i32;
                            oct_host[idx] = (p_usize / PITCH_CLASS_BINS) as i32;
                            dur_host[idx] = duration as i32;
                        }
                        Event::Drum { key } => {
                            drum_host[idx] = key as i32;
                        }
                        Event::Tempo { bin } => {
                            tempo_host[idx] = bin as i32;
                        }
                        Event::DrumKit { kit } => {
                            kit_host[idx] = kit as i32;
                        }
                    }
                }
            }
        }

        let make_i2 = |v: Vec<i32>| -> Tensor<2, Int> {
            Tensor::<2, Int>::from_data(TensorData::new(v, [b, m]), device)
        };
        let make_i3 = |v: Vec<i32>| -> Tensor<3, Int> {
            Tensor::<3, Int>::from_data(TensorData::new(v, [b, m, k]), device)
        };
        let make_bv = |x: Vec<i32>| -> Tensor<2, Int> {
            Tensor::<2, Int>::from_data(TensorData::new(x, [b, v]), device)
        };
        let make_bv_bool = |x: Vec<bool>| -> Tensor<2, Bool> {
            Tensor::<2, Bool>::from_data(TensorData::new(x, [b, v]), device)
        };

        Self {
            batch_size: b,
            seq_len: m,
            max_events: k,
            roster_step,
            has_padding,
            slice_pad_bm: Tensor::<2, Bool>::from_data(TensorData::new(pad_host, [b, m]), device),
            delta_bm: make_i2(delta_host),
            ev_kind_bmk: make_i3(kind_host),
            ev_voice_bmk: make_i3(voice_host),
            ev_instr_bmk: make_i3(instr_host),
            ev_group_bmk: make_i3(group_host),
            ev_pitch_bmk: make_i3(pitch_host),
            ev_pc_bmk: make_i3(pc_host),
            ev_oct_bmk: make_i3(oct_host),
            ev_drum_bmk: make_i3(drum_host),
            ev_dur_bmk: make_i3(dur_host),
            ev_tempo_bmk: make_i3(tempo_host),
            ev_kit_bmk: make_i3(kit_host),
            context_bms: Tensor::<3>::from_data(
                TensorData::new(context_host, [b, m, SLICE_CONTEXT_DIM]),
                device,
            )
            .cast(crate::PRECISION_D_TYPE),
            roster_instr_bv: make_bv(r_instr_host),
            roster_group_bv: make_bv(r_group_host),
            roster_active_bv: make_bv_bool(r_active_host),
            roster_target_bv: make_bv(r_target_host),
            roster_valid_bv: make_bv_bool(r_valid_host),
            style_tier_b: Tensor::<1, Int>::from_data(TensorData::new(style_host, [b]), device),
        }
    }

    /// Pack whole [`SliceSong`] values, each with its roster step, into one [`SliceBatch`].
    pub fn from_songs(songs: &[&SliceSong], max_events: usize, device: &Device) -> Self {
        let contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>> =
            songs.iter().map(|s| s.causal_context()).collect();
        let rows: Vec<BatchRow<'_>> = songs
            .iter()
            .zip(&contexts)
            .map(|(s, c)| BatchRow {
                roster: &s.roster,
                slices: &s.slices,
                context: c,
                style_tier: None,
            })
            .collect();
        Self::from_rows(&rows, true, max_events, device)
    }

    /// Pack whole [`SliceSong`] values with per-song style tiers into one [`SliceBatch`].
    pub fn from_songs_with_tiers(
        songs: &[(&SliceSong, Option<u8>)],
        max_events: usize,
        device: &Device,
    ) -> Self {
        let contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>> =
            songs.iter().map(|(s, _)| s.causal_context()).collect();
        let rows: Vec<BatchRow<'_>> = songs
            .iter()
            .zip(&contexts)
            .map(|((s, tier), c)| BatchRow {
                roster: &s.roster,
                slices: &s.slices,
                context: c,
                style_tier: *tier,
            })
            .collect();
        Self::from_rows(&rows, true, max_events, device)
    }

    /// Return a step sub-window along the sequence axis (`start..start + len`).
    ///
    /// The sub-window keeps the roster step only when it starts at position `0`.
    pub fn narrow_slices(&self, start: usize, len: usize) -> Self {
        Self {
            batch_size: self.batch_size,
            seq_len: len,
            max_events: self.max_events,
            roster_step: self.roster_step && start == 0,
            has_padding: self.has_padding,
            slice_pad_bm: self.slice_pad_bm.clone().narrow(1, start, len),
            delta_bm: self.delta_bm.clone().narrow(1, start, len),
            ev_kind_bmk: self.ev_kind_bmk.clone().narrow(1, start, len),
            ev_voice_bmk: self.ev_voice_bmk.clone().narrow(1, start, len),
            ev_instr_bmk: self.ev_instr_bmk.clone().narrow(1, start, len),
            ev_group_bmk: self.ev_group_bmk.clone().narrow(1, start, len),
            ev_pitch_bmk: self.ev_pitch_bmk.clone().narrow(1, start, len),
            ev_pc_bmk: self.ev_pc_bmk.clone().narrow(1, start, len),
            ev_oct_bmk: self.ev_oct_bmk.clone().narrow(1, start, len),
            ev_drum_bmk: self.ev_drum_bmk.clone().narrow(1, start, len),
            ev_dur_bmk: self.ev_dur_bmk.clone().narrow(1, start, len),
            ev_tempo_bmk: self.ev_tempo_bmk.clone().narrow(1, start, len),
            ev_kit_bmk: self.ev_kit_bmk.clone().narrow(1, start, len),
            context_bms: self.context_bms.clone().narrow(1, start, len),
            roster_instr_bv: self.roster_instr_bv.clone(),
            roster_group_bv: self.roster_group_bv.clone(),
            roster_active_bv: self.roster_active_bv.clone(),
            roster_target_bv: self.roster_target_bv.clone(),
            roster_valid_bv: self.roster_valid_bv.clone(),
            style_tier_b: self.style_tier_b.clone(),
        }
    }

    /// Return the event-slot target tensors with one trailing `End` slot appended (`k + 1` slots).
    ///
    /// A full slice of `k` real events still gets a terminating `End` target at slot `k`. The
    /// roster step supervises no slice slot. It supervises the roster targets instead.
    pub fn decoder_targets_with_end(&self) -> DecoderTargets {
        let b = self.batch_size;
        let m = self.seq_len;
        let k = self.max_events;
        let device = self.ev_kind_bmk.device();
        let zero_bm1 = Tensor::<3, Int>::zeros([b, m, 1], &device);

        // A slice is supervised on real steps that are not the roster step.
        let mut not_roster_host = vec![true; b * m];
        if self.roster_step {
            for row in 0..b {
                not_roster_host[row * m] = false;
            }
        }
        let not_roster_bm =
            Tensor::<2, Bool>::from_data(TensorData::new(not_roster_host, [b, m]), &device);
        let slice_valid_bm = self.slice_pad_bm.clone().bool_not().bool_and(not_roster_bm);

        // Slot j is valid on real slices when j == 0 or slot j-1 held a real event.
        // Thus every real event and the first End slot are supervised.
        let prev_is_event_bmk = self
            .ev_kind_bmk
            .clone()
            .not_equal_elem(EventKind::End as i64);
        let first_valid_bm1 = Tensor::<3, Bool>::from_data(
            TensorData::new(vec![true; b * m], [b, m, 1]),
            &device,
        );
        let slot_valid_bm_k1 = Tensor::cat(vec![first_valid_bm1, prev_is_event_bmk], 2);
        let slice_valid_bm1 = slice_valid_bm
            .clone()
            .reshape([b, m, 1])
            .expand([b, m, k + 1]);
        let valid_slot_bm_k1 = slot_valid_bm_k1.bool_and(slice_valid_bm1);

        let roster = self.roster_step.then(|| RosterTargets {
            target_bv: self.roster_target_bv.clone(),
            valid_bv: self.roster_valid_bv.clone(),
        });

        DecoderTargets {
            slice_valid_bm,
            slot_valid_bml: valid_slot_bm_k1,
            delta_bm: self.delta_bm.clone(),
            kind_bml: Tensor::cat(vec![self.ev_kind_bmk.clone(), zero_bm1.clone()], 2),
            voice_bml: Tensor::cat(vec![self.ev_voice_bmk.clone(), zero_bm1.clone()], 2),
            instr_bml: Tensor::cat(vec![self.ev_instr_bmk.clone(), zero_bm1.clone()], 2),
            group_bml: Tensor::cat(vec![self.ev_group_bmk.clone(), zero_bm1.clone()], 2),
            pitch_bml: Tensor::cat(vec![self.ev_pitch_bmk.clone(), zero_bm1.clone()], 2),
            pc_bml: Tensor::cat(vec![self.ev_pc_bmk.clone(), zero_bm1.clone()], 2),
            oct_bml: Tensor::cat(vec![self.ev_oct_bmk.clone(), zero_bm1.clone()], 2),
            drum_bml: Tensor::cat(vec![self.ev_drum_bmk.clone(), zero_bm1.clone()], 2),
            dur_bml: Tensor::cat(vec![self.ev_dur_bmk.clone(), zero_bm1.clone()], 2),
            tempo_bml: Tensor::cat(vec![self.ev_tempo_bmk.clone(), zero_bm1.clone()], 2),
            kit_bml: Tensor::cat(vec![self.ev_kit_bmk.clone(), zero_bm1], 2),
            roster,
        }
    }
}

/// Target tensors of the roster decoder (one roster for each row).
#[derive(Clone, Debug)]
pub struct RosterTargets {
    /// `[b, v]`, roster output target at each roster decoder position (`0..ROSTER_CLASSES`).
    pub target_bv: Tensor<2, Int>,
    /// `[b, v]`, `true` on each supervised roster decoder position.
    pub valid_bv: Tensor<2, Bool>,
}

/// Target tensors for the delta head and the `max_events + 1` decoder slots (`l = k + 1`).
#[derive(Clone, Debug)]
pub struct DecoderTargets {
    /// `[b, m]`, `true` on real slices (not padding and not the roster step).
    pub slice_valid_bm: Tensor<2, Bool>,
    /// `[b, m, l]`, `true` on real event slots and the terminating `End` slot of each real slice.
    pub slot_valid_bml: Tensor<3, Bool>,
    /// `[b, m]`, target delta class.
    pub delta_bm: Tensor<2, Int>,
    /// `[b, m, l]`, target event kind (`0..EVENT_KIND_BINS`).
    pub kind_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic voice (`0..MAX_VOICES`).
    pub voice_bml: Tensor<3, Int>,
    /// `[b, m, l]`, instrument of the target melodic voice (`0..NUM_MELODIC_INSTRUMENTS`).
    pub instr_bml: Tensor<3, Int>,
    /// `[b, m, l]`, GM group of the target melodic voice (`0..NUM_MELODIC_GROUPS`).
    pub group_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic MIDI pitch (`0..128`).
    pub pitch_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic pitch class (`0..12`).
    pub pc_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic octave (`0..11`).
    pub oct_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target drum key (`0..NUM_DRUM_KEYS`).
    pub drum_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target duration bin (`0..DURATION_BINS`).
    pub dur_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target tempo bin (`0..TEMPO_BINS`).
    pub tempo_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target drum kit (`0..NUM_DRUM_KITS`).
    pub kit_bml: Tensor<3, Int>,
    /// Roster targets when position `0` is the roster step, else `None`.
    pub roster: Option<RosterTargets>,
}
