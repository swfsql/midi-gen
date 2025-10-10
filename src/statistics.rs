use log::{debug, info};
use midly::Smf;
use midly::num::*;
use soundfont::raw::{
    ControllerPalette, GeneralPalette, GeneratorType, ModulatorSource, ModulatorTransform,
    SourceDirection, SourcePolarity, SourceType,
};
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::LazyLock;

/// Only 114 programs from the full non-drum program range (0..=127) are used.
///
/// Note that there are 16 instrument groups (full range):
/// - Piano: 0..=7
/// - Chromatic Percussion: 8..=15
/// - Organ: 16..=23
/// - Guitar: 24..=31
/// - Bass: 32..=39
/// - Strings: 40..=47
/// - Ensemble: 48..=55
/// - Brass: 56..=63
/// - Reed: 64..=71
/// - Pipe: 72..=79
/// - Synth Lead: 80..=87
/// - Synth Pad: 88..=95
/// - Synth Effects: 96..=103
/// - Ethnic: 104..=111
/// - Percursive: 112..=119
/// - Sound Effects: 120..=127
pub const NON_DRUM_PROGRAMS: [u8; 114] = [
    000u8, 001, 002, 004, 005, 006, 007, // Piano
    008, 009, 010, 011, 012, 013, 014, 015, // Chromatic Percussion
    016, 017, 018, 019, 020, 021, 022, 023, // Organ
    024, 025, 026, 027, 028, 030, // Guitar
    032, 033, 035, 036, 037, 038, 039, // Bass
    040, 041, 042, 043, 044, 045, 046, 047, // Strings
    048, 049, 050, 051, 052, 053, 054, 055, // Ensemble
    056, 057, 058, 059, 060, 061, 062, 063, // Brass
    065, 066, 067, 068, 069, 070, 071, // Reed
    072, 073, 074, 075, 076, 077, 078, 079, // Pipe
    081, 082, 083, 086, 087, // Synth Lead
    088, 089, 090, 091, 092, 093, 094, 095, // Synth Pad
    096, 097, 098, 099, 100, 101, 102, 103, // Synth Effects
    104, 106, 107, 108, 110, 111, // Ethnic
    112, 113, 114, 115, 116, 117, 118, 119, // Percursive
    121, 122, 123, 127, // Sound Effects
];
/// Only 7 programs are used.
pub const DRUM_PROGRAMS: [u8; 7] = [0, 8, 24, 25, 32, 40, 48];
/// From 0~127 ([`NON_DRUM_PROGRAMS`]) to 0..=113.
pub const NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> =
    LazyLock::new(|| {
        NON_DRUM_PROGRAMS
            .into_iter()
            .enumerate()
            .map(|(index, program)| (program, index))
            .collect()
    });
/// From 0~48 ([`DRUM_PROGRAMS`]) to 114..=120.
pub const DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> = LazyLock::new(|| {
    DRUM_PROGRAMS
        .into_iter()
        .enumerate()
        .map(|(index, program)| (program, index + NON_DRUM_PROGRAMS.len()))
        .collect()
});

/// First 114 values (0..=113) are for non-drum instruments. Last 7 values (114..=120) for drum instruments.
///
/// Check [`NON_DRUM_PROGRAMS`] and [`DRUM_PROGRAMS`] for more info.
#[derive(
    Default, Clone, Debug, PartialOrd, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize,
)]
pub struct InstrumentIndex(pub usize);
impl InstrumentIndex {
    /// `non_drum_program` expected to be one of [`NON_DRUM_PROGRAMS`]. Panics on a missing value.
    ///
    /// From 0~127 (assuming bank 0) to 0..=113.
    pub fn from_non_drum_program(non_drum_program: u7) -> Self {
        let non_drum_program = non_drum_program.as_int();
        Self(
            NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&non_drum_program)
                .cloned()
                .unwrap(),
        )
    }
    /// `drum_program` expected to be one of [`DRUM_PROGRAMS`]. Missing values are assumed to be the first drum.
    ///
    /// From 0~48 (assuming bank 128) to 114..=120.
    pub fn from_drum_program(drum_program: u7) -> Self {
        let drum_program = drum_program.as_int();
        Self(
            DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&drum_program)
                .cloned()
                .unwrap_or(NON_DRUM_PROGRAMS.len()),
        )
    }
    /// From 0..=113 to [`NON_DRUM_PROGRAMS`] (0~127, assuming bank 0).
    pub fn non_drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        match self.0 {
            0..=113 => Some(u7::new(NON_DRUM_PROGRAMS[self.0])),
            114..=120 => None,
            _ => panic!(),
        }
    }
    /// From 114..=120 to [`DRUM_PROGRAMS`] (0~48, assuming bank 128).
    pub fn drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        assert_eq!(DRUM_PROGRAMS.len(), 7);
        match self.0 {
            0..=113 => None,
            114..=120 => Some(u7::new(DRUM_PROGRAMS[self.0 - NON_DRUM_PROGRAMS.len()])),
            _ => panic!(),
        }
    }
    pub fn is_drum(&self) -> bool {
        self.drum_program().is_some()
    }
}

pub fn gen_sf2_statistics(sf2: &soundfont::SoundFont2) -> anyhow::Result<()> {
    let mut valid_bag_ids = HashSet::new();

    log::info!("{:?}", sf2.info);
    log::info!(
        "presets: {}; instruments: {}; samples: {}",
        sf2.presets.len(),
        sf2.instruments.len(),
        sf2.sample_headers.len()
    );
    for preset in sf2.presets.iter() {
        if preset.header.bank != 0 && preset.header.bank != 128 {
            // ignore non-zero and non-drum banks
            continue;
        }
        log::info!(
            " name: {}, preset: {}, bank: {}, bag_id: {}",
            preset.header.name,
            preset.header.preset,
            preset.header.bank,
            preset.header.bag_id
        );
        assert_eq!(preset.header.library, 0);
        assert_eq!(preset.header.genre, 0);
        assert_eq!(preset.header.morphology, 0);

        valid_bag_ids.insert(preset.header.bag_id);
    }

    log::info!("{:?}", valid_bag_ids);

    let _allowed_cc = [1, 6, 7, 10, 72, 73, 91, 93, 98, 99];

    for instrument in sf2.instruments.iter() {
        if !valid_bag_ids.contains(&instrument.header.bag_id) {
            // ignore invalid bag_ids
            continue;
        }
        log::info!("new instrument {:?}", instrument.header);
        for zone in instrument.zones.iter() {
            info!("new instrument zone");

            for generator in zone.gen_list.iter() {
                log::debug!("{:?}", generator);
            }
            for modulator in zone.mod_list.iter() {
                log::debug!(
                    "modulator src: idx-{} ctrl-{:?} polarity-{:?}; dest: {:?}; amount: {}",
                    modulator.src.index,
                    modulator.src.controller_palette,
                    modulator.src.polarity,
                    modulator.dest,
                    modulator.amount,
                );

                // common to all transforms
                assert_eq!(modulator.src.direction, SourceDirection::Positive);
                assert_eq!(modulator.src.ty, SourceType::Linear);
                assert_eq!(modulator.transform, ModulatorTransform::Linear);
                if modulator.dest == GeneratorType::ModLfoToPitch {
                    // not always set to zero
                    // note: also ChannelPressure (Channel Aftertouch) no longer changes the VibLfoToPitch
                }
                if modulator.dest == GeneratorType::Pan {
                    assert_eq!(modulator.amount, 1000);
                }
                if modulator.dest == GeneratorType::ReverbEffectsSend {
                    assert_eq!(modulator.amount, 1000);
                }
                if modulator.dest == GeneratorType::ChorusEffectsSend {
                    assert_eq!(modulator.amount, 1000);
                }
                match modulator.src.controller_palette {
                    ControllerPalette::General(general_palette) => {
                        assert_eq!(general_palette, GeneralPalette::ChannelPressure)
                    }
                    ControllerPalette::Midi(cc) => {
                        // modulation wheel || pan || reverb || chorus
                        assert!(cc == 1 || cc == 10 || cc == 91 || cc == 93);
                    }
                };

                // all amt_src are "empty" (no controller)
                assert_eq!(
                    modulator.amt_src,
                    ModulatorSource {
                        index: 0,
                        controller_palette: ControllerPalette::General(
                            GeneralPalette::NoController
                        ),
                        direction: SourceDirection::Positive,
                        polarity: SourcePolarity::Unipolar,
                        ty: SourceType::Linear,
                    }
                );
            }
        }
    }
    // for sample_header in sf.sample_headers.iter() {
    //     log::info!("{:?}", sample_header);
    // }
    Ok(())
}

pub fn gen_midi_statistics() -> anyhow::Result<()> {
    // [0, 415, 0]
    let mut headers = [0usize, 0, 0];
    // [415, 0]
    let mut timing = [0usize, 0];
    // 7-19
    let mut tracks_len = vec![];

    // actually either 480 or 960
    let mut metrical_vals = vec![];
    // should be ticks/beat, but tempo meta msgs should be checked

    // 0-587520
    let mut event_deltas = vec![];

    let mut non_drum_program_changes = HashSet::new();
    let mut drum_program_changes = HashSet::new();
    let mut controllers = HashSet::new();
    let mut note_on_deltas_by_track = HashSet::new();
    // TODO: note range by instrument

    let mut f = 0;
    // for entry in glob::glob("/shared/data/runescape_type0/*.mid")? {
    for entry in glob::glob("/shared/data/runescape/*.mid")? {
        f += 1;

        // if f != 395 {
        //     // way of the enchanter
        //     continue;
        // }

        let path = entry?;
        let filename = path.file_name().unwrap().to_string_lossy();
        let bytes = std::fs::read(&path)?;
        let midi = Smf::parse(&bytes)?;
        match midi.header.format {
            midly::Format::SingleTrack => headers[0] += 1,
            midly::Format::Parallel => headers[1] += 1,
            midly::Format::Sequential => headers[2] += 1,
        };

        // TODO: if header.format is parallel, check if first track is about the tempo

        match midi.header.timing {
            // 480 or 960
            midly::Timing::Metrical(u15) => {
                timing[0] += 1;
                metrical_vals.push(u15.as_int());
                log::info!("metrical timing¹: {u15} TPQN (Ticks Per Quarter Note)");
            }
            midly::Timing::Timecode(_fps, _) => timing[1] += 1,
        };

        info!("{f} new file ({filename})");
        for (t, track) in midi.tracks.iter().enumerate() {
            debug!("{f} {t} new track");
            let mut tempo = None;

            for (e, event) in track.iter().enumerate() {
                let delta = event.delta;
                event_deltas.push(delta);
                // debug!("{e}: {:?}", event.kind);
                match event.kind {
                    midly::TrackEventKind::Midi { channel, message } => {
                        let c = channel;

                        // all midi events are not on the first track
                        assert_ne!(t, 0); // for Type 1

                        // if c != 9 {
                        //     // drums
                        //     continue;
                        // }

                        match message {
                            midly::MidiMessage::NoteOff {
                                key: _key,
                                vel: _vel,
                            } => {
                                debug!("{f} {t} {e}: ch {c} delta {delta} midi note off");
                            }
                            midly::MidiMessage::NoteOn { key: _key, vel } => {
                                debug!("{f} {t} {e}: ch {c} delta {delta} midi note on");
                                // note: sometimes there is a note-on with a vel=0
                                // i.e. a note-off with a vel=0
                                if vel != 0 {
                                    note_on_deltas_by_track.insert(delta);
                                }
                            }
                            midly::MidiMessage::Controller { controller, value } => {
                                debug!(
                                    "{f} {t} {e}: ch {c} delta {delta} midi controller {controller} {value}"
                                );
                                // controller values: 1 6 7 10 72 73 91 93 98 99
                                controllers.insert((controller.as_int(), value.as_int()));
                                let controller = controller.as_int();
                                if controller != 1
                                    && controller != 7
                                    && controller != 10
                                    && controller != 91
                                    && controller != 93
                                {
                                    log::warn!(
                                        "{f}: controller: {controller}/ value: {value} ({filename})"
                                    );
                                }
                            }
                            midly::MidiMessage::ProgramChange { program } => {
                                debug!(
                                    "{f} {t} {e}: ch {c} delta {delta} midi program change {program}"
                                );
                                // this changes the instrument (u7)
                                // 0-127 bins
                                if channel == 9 {
                                    let drum_program = InstrumentIndex::from_drum_program(program);

                                    drum_program_changes.insert(drum_program);
                                } else {
                                    let non_drum_program =
                                        InstrumentIndex::from_non_drum_program(program);
                                    non_drum_program_changes.insert(non_drum_program);
                                }

                                // note: a channel that is set can be changed from it
                            }
                            midly::MidiMessage::ChannelAftertouch { vel: _vel } => {
                                debug!("{f} {t} {e}: ch {c} delta {delta} midi chanel after");
                                assert_eq!(delta, 0);
                            }
                            midly::MidiMessage::PitchBend { bend: _bend } => {
                                debug!("{f} {t} {e}: ch {c} delta {delta} midi pitch bend");
                            }
                            //
                            // doesn't have the below
                            //
                            midly::MidiMessage::Aftertouch {
                                key: _key,
                                vel: _vel,
                            } => {
                                panic!("Aftertouch")
                            }
                        }
                    }
                    //
                    // doesn't have the below
                    //
                    midly::TrackEventKind::SysEx(_items) => panic!("SysEx"),
                    midly::TrackEventKind::Escape(_items) => panic!("Escape"),

                    midly::TrackEventKind::Meta(meta_message) => {
                        match meta_message {
                            midly::MetaMessage::TrackName(items) => {
                                assert_eq!(e, 0); // for Type 1
                                assert_eq!(delta, 0);
                                debug!(
                                    "{f} {t} {e}: delta {delta} track name: {}",
                                    String::from_utf8_lossy(items)
                                );
                            }
                            midly::MetaMessage::EndOfTrack => {
                                debug!("{f} {t} {e}: delta {delta} end of track");
                                // sometimes delta != 0,
                                // i.e. account for it
                            }
                            //
                            // other meta events are for track == 0
                            //
                            midly::MetaMessage::Text(items) => {
                                debug!(
                                    "{f} {t} {e}: delta {delta} text: {}",
                                    String::from_utf8_lossy(items)
                                );
                                assert_eq!(t, 0); // for Type 1
                                assert_eq!(delta, 0);
                            }
                            midly::MetaMessage::Copyright(items) => {
                                debug!(
                                    "{f} {t} {e}: delta {delta} copyright: {}",
                                    String::from_utf8_lossy(items)
                                );
                                assert_eq!(t, 0); // for Type 1
                                assert_eq!(delta, 0);
                            }
                            midly::MetaMessage::Marker(items) => {
                                // random comments, ignore
                                info!(
                                    "{f} {t} {e}: delta {delta} marker: {}",
                                    String::from_utf8_lossy(items)
                                );
                                assert_eq!(t, 0); // for Type 1
                            }
                            midly::MetaMessage::Tempo(u24) => {
                                info!(
                                    "{f} {t} {e}: delta {delta} tempo²: {} us Per Quarter Note",
                                    u24.as_int()
                                );
                                assert_eq!(t, 0); // for Type 1
                                // note: sometimes delta == 0, sometimes delta != 0
                                // i.e. ignore

                                // a tempo that is set is never changed
                                let prev = tempo.replace(u24);

                                if prev != None && prev != Some(u24) {
                                    // log::warn!("tempo changed");
                                }
                            }
                            midly::MetaMessage::TimeSignature(
                                numerator,
                                denominator,
                                clocks_per_tick,
                                _32nd_notes_per_quarter,
                            ) => {
                                // doesn't affect absolute timing, ignore
                                info!(
                                    "{f} {t} {e}: delta {delta} time signature: {numerator}/{denominator} {clocks_per_tick} {_32nd_notes_per_quarter}"
                                );
                                assert_eq!(t, 0); // for Type 1
                                // assert_eq!(delta, 0); // may have a non-zero delta

                                let tuple = (
                                    numerator,
                                    denominator,
                                    clocks_per_tick,
                                    _32nd_notes_per_quarter,
                                );
                                assert!(
                                    tuple == (4, 2, 24, 8)
                                        || tuple == (3, 2, 24, 8)
                                        || tuple == (2, 2, 24, 8),
                                    "{tuple:?}"
                                );

                                // note: a time signature that is set can be changed
                            }
                            midly::MetaMessage::KeySignature(a, b) => {
                                info!("{f} {t} {e}: delta {delta} key signature: {a} {b:?}");
                                assert_eq!(t, 0); // for Type 1
                                assert_eq!(delta, 0);

                                // all the same, ignore
                                assert_eq!(a, 0);
                                assert_eq!(b, false);
                            }
                            //
                            // doesn't have the below
                            //
                            midly::MetaMessage::TrackNumber(_) => panic!("TrackNumber"),
                            midly::MetaMessage::InstrumentName(_items) => panic!("InstrumentName"),
                            midly::MetaMessage::Lyric(_items) => panic!("Lyric"),
                            midly::MetaMessage::CuePoint(_items) => panic!("CuePoint"),
                            midly::MetaMessage::ProgramName(_items) => panic!("ProgramName"),
                            midly::MetaMessage::DeviceName(_items) => panic!("DeviceName"),
                            midly::MetaMessage::MidiChannel(_u4) => panic!("MidiChannel"),
                            midly::MetaMessage::MidiPort(_u7) => panic!("MidiPort"),
                            midly::MetaMessage::SmpteOffset(_smpte_time) => panic!("SmpteOffset"),
                            midly::MetaMessage::SequencerSpecific(_items) => {
                                panic!("SequencerSpecific")
                            }
                            midly::MetaMessage::Unknown(_, _items) => panic!("Unknown"),
                        }
                    }
                }
            }
        }

        tracks_len.push(midi.tracks.len());
    }
    tracks_len.sort();
    metrical_vals.sort();
    event_deltas.sort();
    let mut controllers: Vec<_> = controllers.iter().collect();
    controllers.sort();
    let mut non_drum_program_changes: Vec<u8> =
        non_drum_program_changes.iter().map(|i| i.0 as u8).collect();
    non_drum_program_changes.sort();
    let mut drum_program_changes: Vec<u8> =
        drum_program_changes.iter().map(|i| i.0 as u8).collect();
    drum_program_changes.sort();
    assert!(
        non_drum_program_changes
            .iter()
            .all(|i| (*i as usize) < NON_DRUM_PROGRAMS.len())
    );
    assert!(
        drum_program_changes
            .iter()
            .all(|i| (*i as usize) >= NON_DRUM_PROGRAMS.len()
                && (*i as usize) < NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len())
    );

    // [0, 415, 0]
    info!("{headers:?}");

    // [415, 0]
    info!("{timing:?}");
    // actually either 480 or 960
    info!(
        "metrical vals: {}-{}",
        metrical_vals.first().unwrap(),
        metrical_vals.last().unwrap()
    );

    // 7-19
    info!(
        "tracks len: {}-{}",
        tracks_len.first().unwrap(),
        tracks_len.last().unwrap()
    );

    // 0-587520
    info!(
        "event deltas: {}-{}",
        event_deltas.first().unwrap(),
        event_deltas.last().unwrap()
    );

    // info!("controllers: {controllers:?}");
    info!("non-drum program_changes: {non_drum_program_changes:?}");
    info!("drum program_changes: {drum_program_changes:?}");

    Ok(())
}
