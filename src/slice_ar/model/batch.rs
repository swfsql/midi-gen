//! Plain-device tensor batches for [`super::SliceAr`].
//!
//! [`SliceBatch`] packs a batch of right-padded slice sequences into integer index tensors and a
//! float active-harmony tensor. Every tensor in [`SliceBatch`] lives on the plain device so it
//! enters the tracked forward pass as a constant without adding graph steps.

use crate::song::instruments::MELODIC_GROUPS;
use crate::song::slice::{
    Event, EventKind, PITCH_CLASS_BINS, SLICE_CONTEXT_DIM, Slice, SliceSong,
};
use burn::prelude::*;
use burn::tensor::TensorData;

/// A batch of slice windows on a plain device.
///
/// Tensor shape suffixes: `b` batch, `m` slices, `k` event slots (`max_events`), `s` causal
/// musical context width ([`SLICE_CONTEXT_DIM`]).
#[derive(Clone, Debug)]
pub struct SliceBatch {
    /// Number of songs in the batch.
    pub batch_size: usize,
    /// Number of slice positions in the batch.
    pub seq_len: usize,
    /// Number of event slots per slice.
    pub max_events: usize,
    /// `true` when at least one slice position in the batch is right-padded.
    pub has_padding: bool,
    /// Right-padding mask, `[b, m]`, `true` on padded slices past a song end.
    pub slice_pad_bm: Tensor<2, Bool>,
    /// Delta-time class index (`0..DELTA_BINS`), `[b, m]`.
    pub delta_bm: Tensor<2, Int>,
    /// Event kind index (`0..EVENT_KIND_BINS`, `0` = empty/End), `[b, m, k]`.
    pub ev_kind_bmk: Tensor<3, Int>,
    /// Melodic instrument index (`0..NUM_MELODIC_INSTRUMENTS`), `[b, m, k]`.
    pub ev_instr_bmk: Tensor<3, Int>,
    /// Melodic General MIDI family index (`0..NUM_MELODIC_GROUPS`), `[b, m, k]`.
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
    /// Deterministic causal context snapshot before each slice, `[b, m, SLICE_CONTEXT_DIM]`.
    pub context_bms: Tensor<3>,
}

impl SliceBatch {
    /// Pack variable-length slice windows into one right-padded [`SliceBatch`] on `device`.
    ///
    /// `device` must be a plain device (`!device.is_autodiff()`).
    pub fn from_windows(
        slices_per_row: &[&[Slice]],
        context_per_row: &[&[[f32; SLICE_CONTEXT_DIM]]],
        max_events: usize,
        device: &Device,
    ) -> Self {
        Self::from_windows_padded(slices_per_row, context_per_row, max_events, 0, device)
    }

    /// Pack slice windows into one right-padded [`SliceBatch`] of length at least `min_seq_len`.
    ///
    /// Setting `min_seq_len = max_window_slices` keeps every training step at a fixed tensor shape
    /// so the GPU memory pool avoids allocator fragmentation across variable-length songs.
    pub fn from_windows_padded(
        slices_per_row: &[&[Slice]],
        context_per_row: &[&[[f32; SLICE_CONTEXT_DIM]]],
        max_events: usize,
        min_seq_len: usize,
        device: &Device,
    ) -> Self {
        assert!(!slices_per_row.is_empty(), "batch must hold at least one row");
        assert_eq!(slices_per_row.len(), context_per_row.len());
        assert!(max_events > 0, "max_events must be positive");
        assert!(
            !device.is_autodiff(),
            "SliceBatch tensors must be created on a plain device"
        );

        let b = slices_per_row.len();
        let max_real = slices_per_row
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0);
        let m = max_real.max(min_seq_len);
        assert!(m > 0, "batch must hold at least one slice");
        let k = max_events;
        let has_padding = slices_per_row.iter().any(|s| s.len() < m);

        let bm = b * m;
        let bmk = b * m * k;

        let mut pad_host = vec![true; bm];
        let mut delta_host = vec![0i32; bm];
        let mut kind_host = vec![0i32; bmk];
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

        for row in 0..b {
            let slices = slices_per_row[row];
            let context = context_per_row[row];
            assert_eq!(slices.len(), context.len());
            for (t, slice) in slices.iter().enumerate() {
                let bm_idx = row * m + t;
                pad_host[bm_idx] = false;
                delta_host[bm_idx] = slice.delta as i32;

                let c_off = bm_idx * SLICE_CONTEXT_DIM;
                context_host[c_off..c_off + SLICE_CONTEXT_DIM].copy_from_slice(&context[t]);

                for (slot, &ev) in slice.events.iter().take(k).enumerate() {
                    let idx = bm_idx * k + slot;
                    kind_host[idx] = ev.kind() as i32;
                    match ev {
                        Event::Melodic {
                            instrument,
                            pitch,
                            duration,
                        } => {
                            let i_usize = instrument as usize;
                            let p_usize = pitch as usize;
                            instr_host[idx] = instrument as i32;
                            group_host[idx] = MELODIC_GROUPS[i_usize] as i32;
                            pitch_host[idx] = pitch as i32;
                            pc_host[idx] = (p_usize % PITCH_CLASS_BINS) as i32;
                            oct_host[idx] = (p_usize / PITCH_CLASS_BINS) as i32;
                            dur_host[idx] = duration as i32;
                        }
                        Event::Drum { key, duration } => {
                            drum_host[idx] = key as i32;
                            dur_host[idx] = duration as i32;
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

        Self {
            batch_size: b,
            seq_len: m,
            max_events: k,
            has_padding,
            slice_pad_bm: Tensor::<2, Bool>::from_data(TensorData::new(pad_host, [b, m]), device),
            delta_bm: make_i2(delta_host),
            ev_kind_bmk: make_i3(kind_host),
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
        }
    }

    /// Pack whole [`SliceSong`] values into one right-padded [`SliceBatch`].
    pub fn from_songs(songs: &[&SliceSong], max_events: usize, device: &Device) -> Self {
        let contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>> =
            songs.iter().map(|s| s.causal_context()).collect();
        let slice_refs: Vec<&[Slice]> = songs.iter().map(|s| s.slices.as_slice()).collect();
        let ctx_refs: Vec<&[[f32; SLICE_CONTEXT_DIM]]> =
            contexts.iter().map(|c| c.as_slice()).collect();
        Self::from_windows(&slice_refs, &ctx_refs, max_events, device)
    }

    /// Return a slice sub-window along the sequence axis (`start..start + len`).
    pub fn narrow_slices(&self, start: usize, len: usize) -> Self {
        Self {
            batch_size: self.batch_size,
            seq_len: len,
            max_events: self.max_events,
            has_padding: self.has_padding,
            slice_pad_bm: self.slice_pad_bm.clone().narrow(1, start, len),
            delta_bm: self.delta_bm.clone().narrow(1, start, len),
            ev_kind_bmk: self.ev_kind_bmk.clone().narrow(1, start, len),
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
        }
    }

    /// Return the event-slot target tensors with one trailing `End` slot appended (`k + 1` slots).
    ///
    /// A full slice of `k` real events still gets a terminating `End` target at slot `k`.
    pub fn decoder_targets_with_end(&self) -> DecoderTargets {
        let b = self.batch_size;
        let m = self.seq_len;
        let k = self.max_events;
        let device = self.ev_kind_bmk.device();
        let zero_bm1 = Tensor::<3, Int>::zeros([b, m, 1], &device);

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
        let slice_valid_bm1 = self
            .slice_pad_bm
            .clone()
            .bool_not()
            .reshape([b, m, 1])
            .expand([b, m, k + 1]);
        let valid_slot_bm_k1 = slot_valid_bm_k1.bool_and(slice_valid_bm1);

        DecoderTargets {
            slice_valid_bm: self.slice_pad_bm.clone().bool_not(),
            slot_valid_bml: valid_slot_bm_k1,
            delta_bm: self.delta_bm.clone(),
            kind_bml: Tensor::cat(vec![self.ev_kind_bmk.clone(), zero_bm1.clone()], 2),
            instr_bml: Tensor::cat(vec![self.ev_instr_bmk.clone(), zero_bm1.clone()], 2),
            group_bml: Tensor::cat(vec![self.ev_group_bmk.clone(), zero_bm1.clone()], 2),
            pitch_bml: Tensor::cat(vec![self.ev_pitch_bmk.clone(), zero_bm1.clone()], 2),
            pc_bml: Tensor::cat(vec![self.ev_pc_bmk.clone(), zero_bm1.clone()], 2),
            oct_bml: Tensor::cat(vec![self.ev_oct_bmk.clone(), zero_bm1.clone()], 2),
            drum_bml: Tensor::cat(vec![self.ev_drum_bmk.clone(), zero_bm1.clone()], 2),
            dur_bml: Tensor::cat(vec![self.ev_dur_bmk.clone(), zero_bm1.clone()], 2),
            tempo_bml: Tensor::cat(vec![self.ev_tempo_bmk.clone(), zero_bm1.clone()], 2),
            kit_bml: Tensor::cat(vec![self.ev_kit_bmk.clone(), zero_bm1], 2),
        }
    }
}

/// Target tensors for the delta head and the `max_events + 1` decoder slots (`l = k + 1`).
#[derive(Clone, Debug)]
pub struct DecoderTargets {
    /// `[b, m]`, `true` on real slices.
    pub slice_valid_bm: Tensor<2, Bool>,
    /// `[b, m, l]`, `true` on real event slots and the terminating `End` slot of each real slice.
    pub slot_valid_bml: Tensor<3, Bool>,
    /// `[b, m]`, target delta class.
    pub delta_bm: Tensor<2, Int>,
    /// `[b, m, l]`, target event kind (`0..EVENT_KIND_BINS`).
    pub kind_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic instrument (`0..NUM_MELODIC_INSTRUMENTS`).
    pub instr_bml: Tensor<3, Int>,
    /// `[b, m, l]`, target melodic GM group (`0..NUM_MELODIC_GROUPS`).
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
}
