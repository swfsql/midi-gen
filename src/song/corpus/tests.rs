use super::*;
use crate::song::slice::{Event, Roster, Slice, SliceConfig, SliceSong, bpm_to_tempo_bin, to_smf};

#[test]
fn song_hash_is_stable_and_distinguishes_names() {
    assert_eq!(song_hash("harmony.mid"), song_hash("harmony.mid"));
    assert_ne!(song_hash("harmony.mid"), song_hash("sea-shanty-2.mid"));
}

#[test]
fn load_corpus_reads_mid_files_and_skips_subdirs() {
    let tmp = temp_dir::TempDir::with_prefix("midi-gen-corpus-test-").unwrap();
    let cfg = SliceConfig::new();
    let song = SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&[0]),
        slices: vec![Slice {
            delta: 0,
            events: vec![
                Event::Tempo {
                    bin: bpm_to_tempo_bin(120.0),
                },
                Event::Melodic {
                    voice: 0,
                    pitch: 60,
                    duration: 10,
                },
            ],
        }],
    };
    let smf = to_smf(&song, &cfg);
    let mut bytes = Vec::new();
    smf.write(&mut bytes).unwrap();
    std::fs::write(tmp.path().join("a.mid"), &bytes).unwrap();
    let sub = tmp.path().join("nested");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("b.mid"), &bytes).unwrap();

    let loaded = load_corpus(tmp.path(), &cfg).unwrap();
    assert_eq!(1, loaded.len());
    assert_eq!("a.mid", loaded[0].0);
    assert_eq!(song_hash("a.mid"), loaded[0].1.song_id);
    assert_eq!(song.slices, loaded[0].1.slices);
    assert_eq!(song.roster, loaded[0].1.roster);
}
