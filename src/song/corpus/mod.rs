//! Reads `.mid` corpus files into [`SliceSong`] values.
//!
//! File reads stay in this module. Tests build [`SliceSong`] or `midly::Smf` values directly
//! without touching the filesystem.

use crate::Error;
use crate::song::slice::{SliceConfig, SliceSong, parse_smf};
use midly::Smf;
use std::path::Path;

/// Return a stable hash of a song file name.
pub fn song_hash(filename: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    filename.hash(&mut h);
    h.finish()
}

/// Return all `*.mid` files directly inside `dir`, in sorted order.
pub fn corpus_files(dir: &Path) -> Result<glob::Paths, Error> {
    let dir = glob::Pattern::escape(&dir.to_string_lossy());
    Ok(glob::glob(&format!("{dir}/*.mid"))?)
}

/// Parse one `.mid` file into a [`SliceSong`] and stamp its [`SliceSong::song_id`].
pub fn load_slice_song(path: &Path, config: &SliceConfig) -> Result<SliceSong, Error> {
    let bytes = std::fs::read(path)?;
    let smf = Smf::parse(&bytes)?;
    let mut song = parse_smf(&smf, config);
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    song.song_id = song_hash(&name);
    Ok(song)
}

/// Load every `*.mid` file directly inside `dir` into memory as `(file_name, SliceSong)`.
pub fn load_corpus(dir: &Path, config: &SliceConfig) -> Result<Vec<(String, SliceSong)>, Error> {
    let mut out = Vec::new();
    for entry in corpus_files(dir)? {
        let path = entry?;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let song = load_slice_song(&path, config)?;
        out.push((name, song));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
