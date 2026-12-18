//! Beat-relative simultaneity slices: from a parsed MIDI file to [`SliceSong`] and back.
//!
//! Each song converts to a sequence of [`Slice`] records on a beat-relative grid of
//! [`SliceConfig::ppq`] ticks per quarter note (default `24`).
//! Each slice holds a delta time (`0..=48` ticks) and a canonically sorted list of [`Event`]
//! values that start at that beat tick.
//!
//! Melodic notes carry a quantized duration bin from [`DURATION_TICKS`].
//! Drum hits carry no duration, because General MIDI drum sounds are one-shot samples.
//! [`to_smf`] ends each drum hit after [`DRUM_EXPORT_TICKS`] or at the next hit on the same key.
//!
//! Each song has a [`Roster`]: the instrument of each melodic voice. A voice is one
//! `(channel, instrument)` pair of the source file, and [`parse_smf`] numbers the voices in
//! first-onset order. A melodic event names its voice, not its instrument, so a slice cannot add
//! an instrument that the roster does not declare. MIDI export assigns voices to channels `0..15`
//! while keeping channel `9` for drums.

use crate::song::instruments::{
    DRUM_KEYS, DRUM_LANE, DRUM_PROGRAMS, NON_DRUM_PROGRAMS, NUM_DRUM_KEYS, NUM_DRUM_KITS,
    NUM_MELODIC_INSTRUMENTS, drum_key_index, drum_kit_index, melodic_instrument_index,
};
use log::warn;
use burn::config::Config;
use midly::num::{u4, u7, u15, u24, u28};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};
use std::collections::{BTreeMap, HashMap};

/// The default beat-relative resolution: 24 ticks per quarter note.
pub const DEFAULT_PPQ: u32 = 24;

/// The maximum delta time stored in one slice: 48 ticks (two quarter notes at `PPQ = 24`).
pub const MAX_DELTA_TICKS: u32 = 48;

/// The number of categorical delta-time classes (`0..=MAX_DELTA_TICKS`).
pub const DELTA_BINS: usize = MAX_DELTA_TICKS as usize + 1;

/// The number of MIDI pitch classes (`0..128`).
pub const PITCH_BINS: usize = 128;

/// Beat-relative periods (in beat ticks at `PPQ = 24`) for sinusoidal beat-phase features.
///
/// Covers 8th, quarter, half, 3/4 bar, 4/4 bar, two 3/4 bars, two 4/4 bars, and a 4-bar phrase.
pub const BEAT_PHASE_PERIODS: [f64; 8] = [12.0, 24.0, 48.0, 72.0, 96.0, 144.0, 192.0, 384.0];

/// Number of sinusoidal beat-phase features (`2 * BEAT_PHASE_PERIODS.len()`).
pub const BEAT_PHASE_DIM: usize = BEAT_PHASE_PERIODS.len() * 2;

/// The maximum number of melodic voices in one [`Roster`].
///
/// The RuneScape corpus has at most `16` voices in one song (p50 `11`, p90 `14`).
pub const MAX_VOICES: usize = 16;

/// Number of active-voice context features: one flag for each voice that sounds.
pub const VOICE_CONTEXT_DIM: usize = MAX_VOICES;

/// Total width of the packed causal slice context vector (`harmony | voices | beat_phase`).
pub const SLICE_CONTEXT_DIM: usize = PITCH_BINS + VOICE_CONTEXT_DIM + BEAT_PHASE_DIM;

/// Start offset of the active-harmony segment inside [`SLICE_CONTEXT_DIM`].
pub const CTX_HARMONY_OFFSET: usize = 0;

/// Start offset of the active-voice segment inside [`SLICE_CONTEXT_DIM`].
pub const CTX_VOICE_OFFSET: usize = PITCH_BINS;

/// Start offset of the beat-phase segment inside [`SLICE_CONTEXT_DIM`].
pub const CTX_BEAT_OFFSET: usize = PITCH_BINS + VOICE_CONTEXT_DIM;

/// The number of chromatic pitch classes (`0..12`).
pub const PITCH_CLASS_BINS: usize = 12;

/// The number of MIDI octaves (`0..11`).
pub const OCTAVE_BINS: usize = 11;

/// The number of event kinds in [`EventKind`].
pub const EVENT_KIND_BINS: usize = 5;

/// The number of log-spaced tempo bins.
pub const TEMPO_BINS: usize = 48;

/// The minimum tempo represented by bin `0`, in BPM.
pub const TEMPO_MIN_BPM: f64 = 40.0;

/// The maximum tempo represented by bin `TEMPO_BINS - 1`, in BPM.
pub const TEMPO_MAX_BPM: f64 = 240.0;

/// The default initial MIDI tempo when a file has no tempo meta message, in BPM.
pub const DEFAULT_TEMPO_BPM: f64 = 120.0;

/// The default velocity written by [`to_smf`].
const EXPORT_VELOCITY: u8 = 96;

/// The drum hit length written by [`to_smf`], in beat ticks (two quarter notes).
///
/// A General MIDI synth plays a drum sample to its end, so this length is not audible there.
/// A synth that stops drum samples at note-off lets cymbals ring for this time.
pub const DRUM_EXPORT_TICKS: u32 = 48;

/// The tick multiplier used by [`to_smf`] (`24 * 20 = 480` TPQN).
const EXPORT_TICK_SCALE: u32 = 20;

/// Quantized note durations in beat ticks at `PPQ = 24`.
///
/// The table covers every binary, dotted, and triplet subdivision from one tick up to six whole
/// notes (`576` ticks).
pub const DURATION_TICKS: [u32; 40] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 27, 30, 32, 36, 40, 42, 48, 54,
    60, 64, 72, 84, 96, 108, 120, 144, 168, 192, 240, 288, 384, 576,
];

/// The number of quantized duration classes.
pub const DURATION_BINS: usize = DURATION_TICKS.len();

/// Configuration for parsing MIDI files into [`SliceSong`] and exporting them back.
#[derive(Config, Debug, PartialEq, Eq)]
pub struct SliceConfig {
    /// Beat-relative ticks per quarter note.
    #[config(default = "DEFAULT_PPQ")]
    pub ppq: u32,

    /// Maximum number of events stored in one slice.
    ///
    /// A timestamp with more events splits into consecutive slices with `delta = 0`.
    #[config(default = 16)]
    pub max_events_per_slice: usize,
}

/// The discriminant of an event slot in the model vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EventKind {
    /// Ends the event list of a slice, or marks a padded slot.
    End = 0,
    /// A melodic note onset with voice, pitch, and duration.
    Melodic = 1,
    /// A drum hit with a drum key.
    Drum = 2,
    /// A tempo setting or tempo change.
    Tempo = 3,
    /// A drum kit program setting or change on channel 9.
    DrumKit = 4,
}

impl EventKind {
    /// Convert a raw integer class (`0..EVENT_KIND_BINS`) to [`EventKind`].
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::End),
            1 => Some(Self::Melodic),
            2 => Some(Self::Drum),
            3 => Some(Self::Tempo),
            4 => Some(Self::DrumKit),
            _ => None,
        }
    }
}

/// One discrete musical event inside a [`Slice`].
///
/// The variant order defines the canonical sort order inside a slice:
/// `Tempo`, `DrumKit`, `Drum`, then `Melodic`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Event {
    /// Set the playback tempo to a quantized BPM bin (`0..TEMPO_BINS`).
    Tempo {
        /// Index in `0..TEMPO_BINS`.
        bin: u8,
    },
    /// Set the channel-9 drum kit (`0..NUM_DRUM_KITS`).
    DrumKit {
        /// Index in [`DRUM_PROGRAMS`].
        kit: u8,
    },
    /// Strike a one-shot percussion sound.
    Drum {
        /// Index in [`DRUM_KEYS`].
        key: u8,
    },
    /// Strike a melodic note with a quantized duration.
    Melodic {
        /// Voice index in `0..MAX_VOICES`. The song [`Roster`] gives its instrument.
        voice: u8,
        /// MIDI pitch in `0..128`.
        pitch: u8,
        /// Index in [`DURATION_TICKS`].
        duration: u8,
    },
}

impl Event {
    /// Return the [`EventKind`] of this event.
    pub const fn kind(&self) -> EventKind {
        match self {
            Self::Tempo { .. } => EventKind::Tempo,
            Self::DrumKit { .. } => EventKind::DrumKit,
            Self::Drum { .. } => EventKind::Drum,
            Self::Melodic { .. } => EventKind::Melodic,
        }
    }
}

/// One beat-relative simultaneity slice of a song.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slice {
    /// Elapsed beat ticks since the previous slice, in `0..=MAX_DELTA_TICKS`.
    pub delta: u8,
    /// Events starting at this slice, in canonical order.
    pub events: Vec<Event>,
}

/// The melodic ensemble of a song: the instrument of each voice.
///
/// Entry `v` holds the instrument index (in [`NON_DRUM_PROGRAMS`]) of voice `v`, or `None` when
/// voice `v` is inactive. [`parse_smf`] writes the active voices as a prefix `0..n` in
/// first-onset order. The model reads and writes only such prefix rosters
/// ([`Roster::is_prefix`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Roster {
    /// The instrument index of each voice, or `None` for an inactive voice.
    pub programs: [Option<u8>; MAX_VOICES],
}

impl Roster {
    /// Build a prefix roster that declares `programs[v]` for voice `v`.
    ///
    /// Panics when `programs` holds more than [`MAX_VOICES`] entries or an index outside
    /// [`NON_DRUM_PROGRAMS`].
    pub fn from_programs(programs: &[u8]) -> Self {
        assert!(
            programs.len() <= MAX_VOICES,
            "a roster holds at most MAX_VOICES voices"
        );
        let mut out = Self::default();
        for (v, &p) in programs.iter().enumerate() {
            assert!(
                (p as usize) < NUM_MELODIC_INSTRUMENTS,
                "a roster instrument index must be in NON_DRUM_PROGRAMS"
            );
            out.programs[v] = Some(p);
        }
        out
    }

    /// Return the instrument index of `voice`, or `None` when the voice is inactive.
    pub fn program(&self, voice: u8) -> Option<u8> {
        self.programs.get(voice as usize).copied().flatten()
    }

    /// Return `true` when `voice` holds an instrument.
    pub fn is_active(&self, voice: u8) -> bool {
        self.program(voice).is_some()
    }

    /// Return the number of active voices.
    pub fn active_count(&self) -> usize {
        self.programs.iter().filter(|p| p.is_some()).count()
    }

    /// Return `true` when the active voices form a prefix `0..active_count()`.
    pub fn is_prefix(&self) -> bool {
        let n = self.active_count();
        self.programs[..n].iter().all(Option::is_some)
    }
}

/// One song encoded as a [`Roster`] and a sequence of [`Slice`] records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceSong {
    /// Stable hash of the source file name (`0` for synthetic or generated songs).
    pub song_id: u64,
    /// The instrument of each melodic voice.
    pub roster: Roster,
    /// Ordered slices of the song.
    pub slices: Vec<Slice>,
}

impl SliceSong {
    /// Return the number of slices in the song.
    pub fn len(&self) -> usize {
        self.slices.len()
    }

    /// Return `true` when the song contains no slices.
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// Return the total number of events across all slices.
    pub fn event_count(&self) -> usize {
        self.slices.iter().map(|s| s.events.len()).sum()
    }

    /// Return the total number of melodic and drum notes across all slices.
    pub fn note_count(&self) -> usize {
        self.slices
            .iter()
            .flat_map(|s| s.events.iter())
            .filter(|e| matches!(e, Event::Melodic { .. } | Event::Drum { .. }))
            .count()
    }

    /// Compute the deterministic causal musical context vector before each slice.
    ///
    /// Entry `m` packs active melodic pitches (`128`), active voices (`16`), and sinusoidal beat
    /// phase (`16`) at beat tick `t_m`, using only slices `< m`.
    pub fn causal_context(&self) -> Vec<[f32; SLICE_CONTEXT_DIM]> {
        let mut tracker = SliceContextTracker::new();
        let mut out = Vec::with_capacity(self.slices.len());
        for slice in &self.slices {
            tracker.advance(slice.delta as u64);
            out.push(tracker.snapshot());
            tracker.apply_events(&slice.events);
        }
        out
    }

    /// Return the safe melodic transposition range `(lo, hi)` within `±max_shift` semitones.
    ///
    /// Every melodic pitch stays inside `0..=127` for any shift in `lo..=hi`.
    /// Songs with no melodic notes return `(0, 0)`.
    pub fn safe_transpose_range(&self, max_shift: u8) -> (i8, i8) {
        if max_shift == 0 {
            return (0, 0);
        }
        let mut min_p = u8::MAX;
        let mut max_p = u8::MIN;
        let mut has_melodic = false;
        for slice in &self.slices {
            for ev in &slice.events {
                if let Event::Melodic { pitch, .. } = *ev {
                    has_melodic = true;
                    min_p = min_p.min(pitch);
                    max_p = max_p.max(pitch);
                }
            }
        }
        if !has_melodic {
            return (0, 0);
        }
        let cap = max_shift.min(127) as i16;
        let lo = (-(min_p as i16)).max(-cap) as i8;
        let hi = (127 - max_p as i16).min(cap) as i8;
        (lo, hi)
    }

    /// Return a copy of this song with every melodic pitch shifted by `semitones`.
    ///
    /// Drums, tempo, drum kit, and roster stay unchanged.
    /// Shifted pitches clamp to `0..=127`.
    pub fn transposed(&self, semitones: i8) -> Self {
        if semitones == 0 {
            return self.clone();
        }
        let shift = semitones as i16;
        let slices = self
            .slices
            .iter()
            .map(|sl| {
                let events = sl
                    .events
                    .iter()
                    .map(|&ev| match ev {
                        Event::Melodic {
                            voice,
                            pitch,
                            duration,
                        } => Event::Melodic {
                            voice,
                            pitch: (pitch as i16 + shift).clamp(0, 127) as u8,
                            duration,
                        },
                        other => other,
                    })
                    .collect();
                Slice {
                    delta: sl.delta,
                    events,
                }
            })
            .collect();
        Self {
            song_id: self.song_id,
            roster: self.roster,
            slices,
        }
    }

    /// Return a copy of this song with active voice indices remapped by `perm`.
    ///
    /// `perm` maps each old active voice `v` (`0..active_count`) to its new voice index.
    /// Every slice sorts its events back into canonical order.
    pub fn permuted_voices(&self, perm: &[u8]) -> Self {
        let count = self.roster.active_count();
        assert_eq!(count, perm.len(), "perm length must match active voice count");
        let mut new_programs = [None; MAX_VOICES];
        for (old_v, &new_v) in perm.iter().enumerate() {
            let dst = new_v as usize;
            assert!(dst < count, "perm target must stay inside active voice count");
            assert!(new_programs[dst].is_none(), "perm must be a bijection");
            new_programs[dst] = self.roster.programs[old_v];
        }
        let roster = Roster {
            programs: new_programs,
        };
        let slices = self
            .slices
            .iter()
            .map(|sl| {
                let mut events: Vec<Event> = sl
                    .events
                    .iter()
                    .map(|&ev| match ev {
                        Event::Melodic {
                            voice,
                            pitch,
                            duration,
                        } => Event::Melodic {
                            voice: perm[voice as usize],
                            pitch,
                            duration,
                        },
                        other => other,
                    })
                    .collect();
                events.sort();
                Slice {
                    delta: sl.delta,
                    events,
                }
            })
            .collect();
        Self {
            song_id: self.song_id,
            roster,
            slices,
        }
    }
}

/// Causal tracker of sounding pitches, sounding voices, and beat phase.
///
/// Training and generation both call this tracker so encoder and decoder contexts match tick for
/// tick without leaking current-slice events. The tracker keeps no latch: a voice flag is set only
/// while a note of that voice sounds.
#[derive(Clone, Debug)]
pub struct SliceContextTracker {
    now_tick: u64,
    /// Exclusive end beat tick of the longest active melodic note on each MIDI pitch.
    pitch_end_tick: [u64; PITCH_BINS],
    /// Exclusive end beat tick of the longest active melodic note on each voice.
    voice_end_tick: [u64; MAX_VOICES],
}

impl Default for SliceContextTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SliceContextTracker {
    /// Create an empty tracker at beat tick `0`.
    pub fn new() -> Self {
        Self {
            now_tick: 0,
            pitch_end_tick: [0; PITCH_BINS],
            voice_end_tick: [0; MAX_VOICES],
        }
    }

    /// Advance the cumulative beat tick by `delta` ticks.
    pub fn advance(&mut self, delta: u64) {
        self.now_tick = self.now_tick.saturating_add(delta);
    }

    /// Return the packed [`SLICE_CONTEXT_DIM`] snapshot at `now_tick` before current-slice events.
    pub fn snapshot(&self) -> [f32; SLICE_CONTEXT_DIM] {
        let mut out = [0.0f32; SLICE_CONTEXT_DIM];
        for p in 0..PITCH_BINS {
            if self.pitch_end_tick[p] > self.now_tick {
                out[CTX_HARMONY_OFFSET + p] = 1.0;
            }
        }
        for v in 0..MAX_VOICES {
            if self.voice_end_tick[v] > self.now_tick {
                out[CTX_VOICE_OFFSET + v] = 1.0;
            }
        }
        let t = self.now_tick as f64;
        for (idx, &period) in BEAT_PHASE_PERIODS.iter().enumerate() {
            let angle = std::f64::consts::TAU * (t / period);
            out[CTX_BEAT_OFFSET + 2 * idx] = angle.sin() as f32;
            out[CTX_BEAT_OFFSET + 2 * idx + 1] = angle.cos() as f32;
        }
        out
    }

    /// Record the melodic notes of the current slice into the sounding state.
    pub fn apply_events(&mut self, events: &[Event]) {
        for &ev in events {
            if let Event::Melodic {
                voice,
                pitch,
                duration,
            } = ev
            {
                let end = self.now_tick + duration_bin_to_ticks(duration) as u64;
                let p = pitch as usize;
                if p < PITCH_BINS && end > self.pitch_end_tick[p] {
                    self.pitch_end_tick[p] = end;
                }
                let v = voice as usize;
                if v < MAX_VOICES && end > self.voice_end_tick[v] {
                    self.voice_end_tick[v] = end;
                }
            }
        }
    }
}

/// Quantize a duration in beat ticks (`>= 1`) to the nearest index in [`DURATION_TICKS`].
///
/// Distance is measured in log space so short and long notes keep uniform relative precision.
pub fn ticks_to_duration_bin(ticks: u32) -> u8 {
    let target = (ticks.max(1) as f64).ln();
    let mut best = 0usize;
    let mut best_dist = f64::INFINITY;
    for (i, &cand) in DURATION_TICKS.iter().enumerate() {
        let dist = ((cand as f64).ln() - target).abs();
        if dist < best_dist {
            best_dist = dist;
            best = i;
        }
    }
    best as u8
}

/// Convert a duration bin (`0..DURATION_BINS`) back to beat ticks.
pub fn duration_bin_to_ticks(bin: u8) -> u32 {
    DURATION_TICKS
        .get(bin as usize)
        .copied()
        .unwrap_or(DURATION_TICKS[DURATION_BINS - 1])
}

/// Quantize a tempo in BPM to the nearest log-spaced bin in `0..TEMPO_BINS`.
pub fn bpm_to_tempo_bin(bpm: f64) -> u8 {
    let clamped = bpm.clamp(TEMPO_MIN_BPM, TEMPO_MAX_BPM);
    let ratio = (clamped / TEMPO_MIN_BPM).ln() / (TEMPO_MAX_BPM / TEMPO_MIN_BPM).ln();
    let idx = (ratio * (TEMPO_BINS - 1) as f64).round() as usize;
    idx.min(TEMPO_BINS - 1) as u8
}

/// Convert a tempo bin (`0..TEMPO_BINS`) back to BPM.
pub fn tempo_bin_to_bpm(bin: u8) -> f64 {
    let clamped = (bin as usize).min(TEMPO_BINS - 1) as f64;
    let frac = clamped / (TEMPO_BINS - 1) as f64;
    TEMPO_MIN_BPM * (TEMPO_MAX_BPM / TEMPO_MIN_BPM).powf(frac)
}

/// Convert a tempo bin (`0..TEMPO_BINS`) to MIDI microseconds per quarter note.
pub fn tempo_bin_to_us_per_quarter(bin: u8) -> u32 {
    (60_000_000.0 / tempo_bin_to_bpm(bin)).round() as u32
}

/// Convert MIDI microseconds per quarter note to a tempo bin.
pub fn us_per_quarter_to_tempo_bin(us_per_quarter: u32) -> u8 {
    let us = us_per_quarter.max(1) as f64;
    bpm_to_tempo_bin(60_000_000.0 / us)
}

/// Event sort priority within the same absolute MIDI tick during parsing.
fn parse_priority(kind: &TrackEventKind<'_>) -> u8 {
    match kind {
        TrackEventKind::Meta(MetaMessage::Tempo(_)) => 0,
        TrackEventKind::Midi {
            message: MidiMessage::ProgramChange { .. },
            ..
        } => 1,
        TrackEventKind::Midi {
            message: MidiMessage::NoteOff { .. },
            ..
        } => 2,
        // MIDI 1.0 defines a NoteOn with velocity 0 as a NoteOff on every channel, drums included.
        TrackEventKind::Midi {
            message: MidiMessage::NoteOn { vel, .. },
            ..
        } if vel.as_int() == 0 => 2,
        TrackEventKind::Midi {
            message: MidiMessage::NoteOn { .. },
            ..
        } => 3,
        _ => 4,
    }
}

struct RawEvent<'a> {
    abs_tick: u64,
    priority: u8,
    track: usize,
    order: usize,
    kind: TrackEventKind<'a>,
}

struct RawNote {
    start_beat: u64,
    duration_beat: u64,
    is_drum: bool,
    voice: u8,
    key: u8,
}

/// The first-onset voice numbering of [`parse_smf`].
#[derive(Default)]
struct VoiceTable {
    /// The voice of each `(channel, instrument)` pair.
    by_key: HashMap<(u8, u8), u8>,
    /// The instrument of each voice, in first-onset order.
    programs: Vec<u8>,
    /// The number of notes dropped because the song has more than [`MAX_VOICES`] voices.
    dropped: usize,
}

impl VoiceTable {
    /// Return the voice of `(channel, instrument)`, and add a new voice at its first onset.
    ///
    /// When all [`MAX_VOICES`] voices are taken, a new pair uses the first voice with the same
    /// instrument. When no voice has that instrument, it returns `None` and the note drops.
    fn voice(&mut self, channel: u8, instrument: u8) -> Option<u8> {
        if let Some(&v) = self.by_key.get(&(channel, instrument)) {
            return Some(v);
        }
        let v = if self.programs.len() < MAX_VOICES {
            self.programs.push(instrument);
            (self.programs.len() - 1) as u8
        } else {
            self.programs.iter().position(|&p| p == instrument)? as u8
        };
        self.by_key.insert((channel, instrument), v);
        Some(v)
    }
}

/// Parse a `midly` [`Smf`] into a beat-relative [`SliceSong`].
///
/// Each melodic `(channel, instrument)` pair becomes one voice of the [`Roster`], numbered in
/// first-onset order.
pub fn parse_smf(smf: &Smf<'_>, config: &SliceConfig) -> SliceSong {
    assert!(config.ppq > 0, "ppq must be positive");
    assert!(
        config.max_events_per_slice > 0,
        "max_events_per_slice must be positive"
    );

    let mut merged: Vec<RawEvent<'_>> = Vec::new();
    for (track_idx, track) in smf.tracks.iter().enumerate() {
        let mut abs_tick = 0u64;
        for (order, ev) in track.iter().enumerate() {
            abs_tick += ev.delta.as_int() as u64;
            merged.push(RawEvent {
                abs_tick,
                priority: parse_priority(&ev.kind),
                track: track_idx,
                order,
                kind: ev.kind,
            });
        }
    }
    merged.sort_by_key(|e| (e.abs_tick, e.priority, e.track, e.order));

    let to_beat_tick = |abs_tick: u64| -> u64 {
        match smf.header.timing {
            Timing::Metrical(tpqn) => {
                let tpqn_f = tpqn.as_int().max(1) as f64;
                ((abs_tick as f64) * (config.ppq as f64) / tpqn_f).round() as u64
            }
            Timing::Timecode(fps, subframe) => {
                let ticks_per_sec = (fps.as_f32() as f64) * (subframe.max(1) as f64);
                let secs = abs_tick as f64 / ticks_per_sec.max(1.0);
                // Convert SMPTE seconds at 120 BPM (2 quarter notes per second).
                (secs * 2.0 * (config.ppq as f64)).round() as u64
            }
        }
    };

    let mut active_notes: HashMap<(u8, u8), usize> = HashMap::new();
    let mut raw_notes: Vec<RawNote> = Vec::new();
    let mut melodic_program: [u8; 16] = [0; 16];
    let mut voices = VoiceTable::default();
    let mut current_drum_kit: u8 = 0;
    let mut emitted_drum_kit: Option<u8> = None;

    let mut raw_tempos: BTreeMap<u64, u8> = BTreeMap::new();
    let mut raw_kits: BTreeMap<u64, u8> = BTreeMap::new();

    for ev in &merged {
        let beat = to_beat_tick(ev.abs_tick);
        match ev.kind {
            TrackEventKind::Meta(MetaMessage::Tempo(us)) => {
                raw_tempos.insert(beat, us_per_quarter_to_tempo_bin(us.as_int()));
            }
            TrackEventKind::Midi { channel, message } => {
                let ch = channel.as_int();
                let is_drum = ch as usize == DRUM_LANE;
                match message {
                    MidiMessage::ProgramChange { program } => {
                        if is_drum {
                            current_drum_kit = drum_kit_index(program.as_int()) as u8;
                        } else {
                            melodic_program[ch as usize] =
                                melodic_instrument_index(program.as_int()) as u8;
                        }
                    }
                    MidiMessage::NoteOff { key, .. } => {
                        let k = key.as_int();
                        if let Some(idx) = active_notes.remove(&(ch, k)) {
                            let dur = beat.saturating_sub(raw_notes[idx].start_beat).max(1);
                            raw_notes[idx].duration_beat = dur;
                        }
                    }
                    MidiMessage::NoteOn { key, vel } => {
                        let k = key.as_int();
                        // A velocity-0 NoteOn is a NoteOff on every channel (MIDI 1.0), drums
                        // included. It never starts a drum hit.
                        if vel.as_int() == 0 {
                            if let Some(idx) = active_notes.remove(&(ch, k)) {
                                let dur = beat.saturating_sub(raw_notes[idx].start_beat).max(1);
                                raw_notes[idx].duration_beat = dur;
                            }
                        } else if is_drum {
                            let Some(drum_idx) = drum_key_index(k) else {
                                continue;
                            };
                            if emitted_drum_kit != Some(current_drum_kit) {
                                raw_kits.insert(beat, current_drum_kit);
                                emitted_drum_kit = Some(current_drum_kit);
                            }
                            if let Some(prev_idx) = active_notes.remove(&(ch, k)) {
                                let dur =
                                    beat.saturating_sub(raw_notes[prev_idx].start_beat).max(1);
                                raw_notes[prev_idx].duration_beat = dur;
                            }
                            let idx = raw_notes.len();
                            raw_notes.push(RawNote {
                                start_beat: beat,
                                duration_beat: 1,
                                is_drum: true,
                                voice: 0,
                                key: drum_idx as u8,
                            });
                            active_notes.insert((ch, k), idx);
                        } else {
                            if let Some(prev_idx) = active_notes.remove(&(ch, k)) {
                                let dur =
                                    beat.saturating_sub(raw_notes[prev_idx].start_beat).max(1);
                                raw_notes[prev_idx].duration_beat = dur;
                            }
                            let Some(voice) = voices.voice(ch, melodic_program[ch as usize])
                            else {
                                voices.dropped += 1;
                                continue;
                            };
                            let idx = raw_notes.len();
                            raw_notes.push(RawNote {
                                start_beat: beat,
                                duration_beat: 1,
                                is_drum: false,
                                voice,
                                key: k,
                            });
                            active_notes.insert((ch, k), idx);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Group events by beat tick.
    let mut by_tick: BTreeMap<u64, Vec<Event>> = BTreeMap::new();

    // Always emit an initial tempo at tick 0, then emit only real bin changes.
    let init_tempo = raw_tempos
        .remove(&0)
        .unwrap_or_else(|| bpm_to_tempo_bin(DEFAULT_TEMPO_BPM));
    by_tick
        .entry(0)
        .or_default()
        .push(Event::Tempo { bin: init_tempo });
    let mut last_tempo = init_tempo;
    for (beat, bin) in raw_tempos {
        if bin != last_tempo {
            by_tick.entry(beat).or_default().push(Event::Tempo { bin });
            last_tempo = bin;
        }
    }

    for (beat, kit) in raw_kits {
        by_tick.entry(beat).or_default().push(Event::DrumKit { kit });
    }

    for note in raw_notes {
        let dur_bin = ticks_to_duration_bin(note.duration_beat.min(u32::MAX as u64) as u32);
        let event = if note.is_drum {
            Event::Drum { key: note.key }
        } else {
            Event::Melodic {
                voice: note.voice,
                pitch: note.key,
                duration: dur_bin,
            }
        };
        by_tick.entry(note.start_beat).or_default().push(event);
    }

    // Build delta-coded slices in canonical order, splitting large gaps and overflow slices.
    let mut slices: Vec<Slice> = Vec::with_capacity(by_tick.len());
    let mut prev_tick = 0u64;
    for (tick, mut events) in by_tick {
        events.sort();
        events.dedup();
        // Keep one melodic note per (voice, pitch): the longest, which sorts last.
        // Export plays both copies on one channel, so only one copy can sound.
        events.dedup_by(|cur, prev| {
            let same = matches!(
                (*prev, *cur),
                (
                    Event::Melodic { voice: v0, pitch: p0, .. },
                    Event::Melodic { voice: v1, pitch: p1, .. },
                ) if v0 == v1 && p0 == p1
            );
            if same {
                *prev = *cur;
            }
            same
        });

        let mut gap = tick.saturating_sub(prev_tick);
        while gap > MAX_DELTA_TICKS as u64 {
            slices.push(Slice {
                delta: MAX_DELTA_TICKS as u8,
                events: Vec::new(),
            });
            gap -= MAX_DELTA_TICKS as u64;
        }

        let mut first = true;
        for chunk in events.chunks(config.max_events_per_slice) {
            let delta = if first { gap as u8 } else { 0 };
            first = false;
            slices.push(Slice {
                delta,
                events: chunk.to_vec(),
            });
        }
        prev_tick = tick;
    }

    if voices.dropped > 0 {
        warn!(
            "Dropped {} melodic notes of voices past MAX_VOICES ({MAX_VOICES}).",
            voices.dropped
        );
    }
    SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&voices.programs),
        slices,
    }
}

/// Dynamic MIDI channel allocator for melodic voices during [`to_smf`].
///
/// Channels `0..=8` and `10..=15` carry melodic voices. Channel `9` stays reserved for drums.
/// A song with 16 voices shares one channel between two voices with a new `ProgramChange`.
struct ChannelAllocator {
    /// Current voice assigned to each melodic channel slot (`0..15`).
    slot_voice: [Option<u8>; 15],
    /// Last activity tick for LRU replacement when more than 15 voices appear.
    slot_last_used: [u64; 15],
    /// Latest scheduled note-off tick for each melodic channel slot.
    slot_busy_until: [u64; 15],
    /// Reverse lookup from voice index to melodic slot (`0..15`).
    voice_to_slot: HashMap<u8, usize>,
}

impl ChannelAllocator {
    fn new() -> Self {
        Self {
            slot_voice: [None; 15],
            slot_last_used: [0; 15],
            slot_busy_until: [0; 15],
            voice_to_slot: HashMap::new(),
        }
    }

    /// Map melodic slot `0..15` to MIDI channel `0..16` skipping [`DRUM_LANE`].
    const fn slot_to_channel(slot: usize) -> u8 {
        if slot < DRUM_LANE {
            slot as u8
        } else {
            (slot + 1) as u8
        }
    }

    /// Return `(midi_channel, program_change_needed)` for `voice` at `tick`.
    fn allocate(&mut self, voice: u8, tick: u64, end_tick: u64) -> (u8, bool) {
        if let Some(&slot) = self.voice_to_slot.get(&voice) {
            self.slot_last_used[slot] = tick;
            if end_tick > self.slot_busy_until[slot] {
                self.slot_busy_until[slot] = end_tick;
            }
            return (Self::slot_to_channel(slot), false);
        }

        // First look for an unused slot.
        let slot = if let Some(free) = self.slot_voice.iter().position(|s| s.is_none()) {
            free
        } else {
            // Prefer an idle slot (no sounding notes) with the oldest last-used tick.
            let idle = (0..15)
                .filter(|&s| self.slot_busy_until[s] <= tick)
                .min_by_key(|&s| self.slot_last_used[s]);
            idle.unwrap_or_else(|| {
                (0..15)
                    .min_by_key(|&s| (self.slot_busy_until[s], self.slot_last_used[s]))
                    .unwrap()
            })
        };

        if let Some(old_voice) = self.slot_voice[slot] {
            self.voice_to_slot.remove(&old_voice);
        }
        self.slot_voice[slot] = Some(voice);
        self.slot_last_used[slot] = tick;
        self.slot_busy_until[slot] = end_tick;
        self.voice_to_slot.insert(voice, slot);
        (Self::slot_to_channel(slot), true)
    }
}

struct ExportEvent {
    tick: u64,
    priority: u8,
    order: usize,
    kind: TrackEventKind<'static>,
}

/// Export a [`SliceSong`] to a standard single-track MIDI file (`midly::Smf`).
pub fn to_smf(song: &SliceSong, config: &SliceConfig) -> Smf<'static> {
    let tpqn = (config.ppq * EXPORT_TICK_SCALE).min(u15::max_value().as_int() as u32);
    let header = Header::new(Format::SingleTrack, Timing::Metrical(u15::new(tpqn as u16)));

    let mut allocator = ChannelAllocator::new();
    let mut events: Vec<ExportEvent> = Vec::new();
    // Track index in `events` of the pending NoteOff for each active `(channel, key)`.
    let mut pending_offs: HashMap<(u8, u8), usize> = HashMap::new();
    let mut order = 0usize;

    let mut has_tempo = false;
    let mut now_beat = 0u64;

    for slice in &song.slices {
        now_beat += slice.delta as u64;
        let start_tick = now_beat * EXPORT_TICK_SCALE as u64;

        for &ev in &slice.events {
            match ev {
                Event::Tempo { bin } => {
                    has_tempo = true;
                    let us = tempo_bin_to_us_per_quarter(bin);
                    events.push(ExportEvent {
                        tick: start_tick,
                        priority: 0,
                        order,
                        kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us))),
                    });
                    order += 1;
                }
                Event::DrumKit { kit } => {
                    let prog = DRUM_PROGRAMS
                        .get(kit as usize)
                        .copied()
                        .unwrap_or(DRUM_PROGRAMS[0]);
                    events.push(ExportEvent {
                        tick: start_tick,
                        priority: 1,
                        order,
                        kind: TrackEventKind::Midi {
                            channel: u4::new(DRUM_LANE as u8),
                            message: MidiMessage::ProgramChange {
                                program: u7::new(prog),
                            },
                        },
                    });
                    order += 1;
                }
                Event::Drum { key } => {
                    let Some(&midi_key) = DRUM_KEYS.get(key as usize) else {
                        continue;
                    };
                    let end_tick = start_tick + DRUM_EXPORT_TICKS as u64 * EXPORT_TICK_SCALE as u64;
                    let ch = DRUM_LANE as u8;
                    if let Some(&prev_off_idx) = pending_offs.get(&(ch, midi_key))
                        && events[prev_off_idx].tick > start_tick
                    {
                        events[prev_off_idx].tick = start_tick;
                    }
                    events.push(ExportEvent {
                        tick: start_tick,
                        priority: 3,
                        order,
                        kind: TrackEventKind::Midi {
                            channel: u4::new(ch),
                            message: MidiMessage::NoteOn {
                                key: u7::new(midi_key),
                                vel: u7::new(EXPORT_VELOCITY),
                            },
                        },
                    });
                    order += 1;
                    let off_idx = events.len();
                    events.push(ExportEvent {
                        tick: end_tick,
                        priority: 2,
                        order,
                        kind: TrackEventKind::Midi {
                            channel: u4::new(ch),
                            message: MidiMessage::NoteOff {
                                key: u7::new(midi_key),
                                vel: u7::new(0),
                            },
                        },
                    });
                    order += 1;
                    pending_offs.insert((ch, midi_key), off_idx);
                }
                Event::Melodic {
                    voice,
                    pitch,
                    duration,
                } => {
                    let Some(instrument) = song.roster.program(voice) else {
                        continue;
                    };
                    if (instrument as usize) >= NUM_MELODIC_INSTRUMENTS
                        || (pitch as usize) >= PITCH_BINS
                    {
                        continue;
                    }
                    let dur_ticks =
                        duration_bin_to_ticks(duration) as u64 * EXPORT_TICK_SCALE as u64;
                    let end_tick = start_tick + dur_ticks.max(1);
                    let (ch, needs_prog) = allocator.allocate(voice, start_tick, end_tick);
                    if needs_prog {
                        let prog = NON_DRUM_PROGRAMS[instrument as usize];
                        events.push(ExportEvent {
                            tick: start_tick,
                            priority: 1,
                            order,
                            kind: TrackEventKind::Midi {
                                channel: u4::new(ch),
                                message: MidiMessage::ProgramChange {
                                    program: u7::new(prog),
                                },
                            },
                        });
                        order += 1;
                    }
                    if let Some(&prev_off_idx) = pending_offs.get(&(ch, pitch))
                        && events[prev_off_idx].tick > start_tick
                    {
                        events[prev_off_idx].tick = start_tick;
                    }
                    events.push(ExportEvent {
                        tick: start_tick,
                        priority: 3,
                        order,
                        kind: TrackEventKind::Midi {
                            channel: u4::new(ch),
                            message: MidiMessage::NoteOn {
                                key: u7::new(pitch),
                                vel: u7::new(EXPORT_VELOCITY),
                            },
                        },
                    });
                    order += 1;
                    let off_idx = events.len();
                    events.push(ExportEvent {
                        tick: end_tick,
                        priority: 2,
                        order,
                        kind: TrackEventKind::Midi {
                            channel: u4::new(ch),
                            message: MidiMessage::NoteOff {
                                key: u7::new(pitch),
                                vel: u7::new(0),
                            },
                        },
                    });
                    order += 1;
                    pending_offs.insert((ch, pitch), off_idx);
                }
            }
        }
    }

    if !has_tempo {
        let us = (60_000_000.0 / DEFAULT_TEMPO_BPM).round() as u32;
        events.push(ExportEvent {
            tick: 0,
            priority: 0,
            order: 0,
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us))),
        });
    }

    events.sort_by_key(|e| (e.tick, e.priority, e.order));

    let mut track = Vec::with_capacity(events.len() + 1);
    let mut prev_tick = 0u64;
    for ev in events {
        let delta = ev
            .tick
            .saturating_sub(prev_tick)
            .min(u28::max_value().as_int() as u64) as u32;
        prev_tick = ev.tick;
        track.push(TrackEvent {
            delta: u28::new(delta),
            kind: ev.kind,
        });
    }
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });

    let mut smf = Smf::new(header);
    smf.tracks.push(track);
    smf
}

/// Return `true` when `next` can follow `prev` inside one slice in canonical order.
///
/// The order is `Tempo`, `DrumKit`, `Drum`, then `Melodic`, with at most one `Tempo` and one
/// `DrumKit`. Drum keys increase strictly. Melodic `(voice, pitch)` pairs increase strictly.
/// [`parse_smf`] writes every slice in this order, and generation masks with this rule.
pub fn canonical_after(prev: Option<Event>, next: Event) -> bool {
    let rank = |ev: Event| match ev {
        Event::Tempo { .. } => 0u8,
        Event::DrumKit { .. } => 1,
        Event::Drum { .. } => 2,
        Event::Melodic { .. } => 3,
    };
    let Some(prev) = prev else {
        return true;
    };
    match (prev, next) {
        (Event::Drum { key: k0 }, Event::Drum { key: k1 }) => k1 > k0,
        (
            Event::Melodic {
                voice: v0,
                pitch: p0,
                ..
            },
            Event::Melodic {
                voice: v1,
                pitch: p1,
                ..
            },
        ) => (v1, p1) > (v0, p0),
        _ => rank(next) > rank(prev),
    }
}

/// Check that an event carries only in-range vocabulary indices.
pub fn is_valid_event(ev: Event) -> bool {
    match ev {
        Event::Tempo { bin } => (bin as usize) < TEMPO_BINS,
        Event::DrumKit { kit } => (kit as usize) < NUM_DRUM_KITS,
        Event::Drum { key } => (key as usize) < NUM_DRUM_KEYS,
        Event::Melodic {
            voice,
            pitch,
            duration,
        } => {
            (voice as usize) < MAX_VOICES
                && (pitch as usize) < PITCH_BINS
                && (duration as usize) < DURATION_BINS
        }
    }
}

#[cfg(test)]
mod tests;
