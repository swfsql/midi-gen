//! Disk cache of the AE-encoded latents (`ẑ`) the AR trainer consumes.
//!
//! # Why
//!
//! Every AR epoch rebuilds one song's aligned grid by running the **frozen** AE encoder
//! over all 16 lanes on the GPU (~20 s/song at `max_consecutive_inner_patches = 20`,
//! ~40 s at 40), and it does so again on every revisit of that song (~320 revisits over
//! the run). Since the AE is frozen for the whole AR run and the encode path is
//! deterministic (no dropout, no RNG), the result is a pure function of
//! (AE weights, data layout, song) — so it can be computed once and cached.
//!
//! # What is cached
//!
//! The **whole song's aligned `ẑ`**, uncapped — never a per-window slice and never capped
//! by `max_consecutive_inner_patches`, so the cache is config-independent (raising that
//! knob is a non-event) and a partial cache never needs extending. That last point
//! matters: the encoder is causal and *stateful* (`Mamba3Caches` + `prev_boundary` carried
//! across chunks), so a window cannot be encoded without the state at its start.
//! Causality also makes any prefix of a cached grid stable.
//!
//! `ẑ` is cached rather than `z`/`probs` because `probs` is `codebook_size`-wide
//! (512) against `latent_dim` (32) — ~250 MB/song vs ~8 MB/song. The trainer recovers
//! both with `Codebook::forward(ẑ)`, which is sound because that is a pure per-row map,
//! so `align(codebook(ẑ)) == codebook(align(ẑ))`.
//!
//! The `active`/`transition`/`stacked`/`clock_positions` sidecars are NOT cached: they are
//! deterministic CPU functions of the song and are recomputed by the loader, which holds
//! the parsed [`ChannelsNotes`] anyway.
//!
//! # Storage
//!
//! Blobs are burnpack `.bpk` containers written through the **low-level**
//! [`burn_pack::Reader`]/[`burn_pack::Writer`] — the same API `cli::load_optim` uses.
//! Deliberately not a `Module`/`into_record()`: [`burn_pack::Tensor`] is
//! tensor-library-agnostic and carries only `(name, dtype, shape, param_id, raw bytes)`,
//! so **no device is ever involved**. A module record would instead need a `&Device` at
//! load (building CUDA tensors inside the async loader worker, which the single-stream
//! GPU constraint forbids) and would need the module `init()`ed at the right shape before
//! `load_record`, but `t_global` varies per song.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use burn::tensor::{DType, TensorData};

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::cli::AppArgs;

/// The single tensor stored in each blob.
const Z_TENSOR: &str = "z_hat";

/// Scalar keys carried alongside the tensor; all [`burn_pack::Scalar::UInt`].
const S_AE_HASH: &str = "ae_hash";
const S_LAYOUT_HASH: &str = "layout_hash";
const S_SONG_ID: &str = "song_id";
const S_T_GLOBAL: &str = "t_global";
const S_LATENT_DIM: &str = "latent_dim";

// ---------------------------------------------------------------------------
// identity
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a-64 over `bytes`, continuing from `state` (so several inputs can be chained).
fn fnv1a64_with(mut state: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        state ^= b as u64;
        state = state.wrapping_mul(FNV_PRIME);
    }
    state
}

/// FNV-1a-64 over `bytes`.
///
/// Deliberately NOT `DefaultHasher` (which [`crate::auto_encoder::lane_score::LaneId::song_hash`]
/// uses): `DefaultHasher` is explicitly not stable across Rust releases, so a toolchain
/// bump would silently invalidate a multi-GB cache with no diagnostic. FNV-1a is stable
/// forever. (`song_id` keeps `DefaultHasher` — changing it would break the existing AE
/// CSVs, and a `song_id` reshuffle merely looks like a cold cache, which self-heals.)
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_with(FNV_OFFSET, bytes)
}

/// Identity of the trained auto-encoder the cached `ẑ` was produced by: FNV-1a over the
/// raw bytes of `ae-model.bpk` (the weights) and `ae-model_config.json` (the architecture).
///
/// Computed once per process. The AE is frozen for the whole AR run, so this is stable;
/// a different or re-trained AE changes it and every cached row is rejected.
///
/// Panics if either file is missing — `Env::new` would panic on `load_ae_model` moments
/// later anyway, so failing here is strictly earlier and clearer.
pub(crate) fn ae_identity_hash(app_args: &AppArgs) -> u64 {
    let dir = &app_args.ae_artifacts_path;
    let weights = dir.join("ae-model.bpk");
    let config = dir.join("ae-model_config.json");
    let w = std::fs::read(&weights)
        .unwrap_or_else(|e| panic!("z_cache: cannot read {weights:?} for the AE identity: {e}"));
    let c = std::fs::read(&config)
        .unwrap_or_else(|e| panic!("z_cache: cannot read {config:?} for the AE identity: {e}"));
    fnv1a64_with(fnv1a64(&w), &c)
}

/// Identity of the **data layout** the cached `ẑ` was produced under.
///
/// The AE hash alone is not sufficient: `NoteSequenceConfig::quantization` and the
/// `OuterConfig` (finger/bin counts, `latent_dim`, …) both feed `expand_lane` and
/// `SingleTickNotes::to_tensor`, so they change `ẑ` **without** changing the AE weights or
/// `ae-model_config.json`. Without this, pointing at a differently-quantized corpus would
/// silently serve wrong latents, and the corruption would read as a training regression
/// rather than a bug.
pub(crate) fn layout_hash(ns: &NoteSequenceConfig, outer: &OuterConfig) -> u64 {
    let ns = serde_json::to_string(ns).expect("z_cache: NoteSequenceConfig is not serializable");
    let outer = serde_json::to_string(outer).expect("z_cache: OuterConfig is not serializable");
    fnv1a64_with(fnv1a64(ns.as_bytes()), outer.as_bytes())
}

// ---------------------------------------------------------------------------
// blob
// ---------------------------------------------------------------------------

/// The identity + shape a blob must match to be usable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ZBlobMeta {
    pub(crate) ae_hash: u64,
    pub(crate) layout_hash: u64,
    pub(crate) song_id: u64,
    pub(crate) t_global: usize,
    pub(crate) latent_dim: usize,
}

/// Path of one song's blob inside `dir`.
pub(crate) fn blob_path(dir: &Path, song_id: u64) -> PathBuf {
    dir.join(format!("{song_id:016x}.bpk"))
}

/// Write one song's whole-song aligned `ẑ` as a burnpack blob, atomically.
///
/// The payload is **always f32**, regardless of [`crate::PRECISION_D_TYPE`], so toggling
/// the `dev-f16` feature does not invalidate the cache.
///
/// Atomicity is ours, not burnpack's: write a `.tmp-{pid}` sibling, then `rename` onto the
/// final name (same directory ⇒ atomic on POSIX). A crash therefore leaves either the old
/// blob or the new one, never a torn file. Returns the blob's size in bytes.
///
/// # Shapes
///   - z_hat `[t_global * 16 * latent_dim]`, tick-major then channel-major then latent.
pub(crate) fn write_blob_atomic(
    dir: &Path,
    meta: &ZBlobMeta,
    z_hat: Vec<f32>,
) -> std::io::Result<u64> {
    let expected = meta.t_global * 16 * meta.latent_dim;
    assert_eq!(
        expected,
        z_hat.len(),
        "z_cache: ẑ length {} does not match t_global*16*latent_dim {expected}",
        z_hat.len()
    );
    std::fs::create_dir_all(dir)?;

    let bytes = TensorData::new(z_hat, [meta.t_global, 16, meta.latent_dim]).into_bytes();
    let tensor = burn_pack::Tensor::new(
        Z_TENSOR.to_string(),
        DType::F32,
        [meta.t_global, 16, meta.latent_dim],
        None,
        bytes,
    );
    let writer = burn_pack::Writer::new(vec![tensor])
        .with_scalar(S_AE_HASH, burn_pack::Scalar::UInt(meta.ae_hash))
        .with_scalar(S_LAYOUT_HASH, burn_pack::Scalar::UInt(meta.layout_hash))
        .with_scalar(S_SONG_ID, burn_pack::Scalar::UInt(meta.song_id))
        .with_scalar(S_T_GLOBAL, burn_pack::Scalar::UInt(meta.t_global as u64))
        .with_scalar(
            S_LATENT_DIM,
            burn_pack::Scalar::UInt(meta.latent_dim as u64),
        );

    let final_path = blob_path(dir, meta.song_id);
    let tmp_path = dir.join(format!(
        "{:016x}.bpk.tmp-{}",
        meta.song_id,
        std::process::id()
    ));
    writer.write_to_file(&tmp_path).map_err(|e| {
        std::io::Error::other(format!("z_cache: failed to write {tmp_path:?}: {e:?}"))
    })?;
    std::fs::rename(&tmp_path, &final_path)?;
    Ok(std::fs::metadata(&final_path)?.len())
}

/// Read one song's cached `ẑ`, or `None` on ANY problem (absent, corrupt, truncated, or
/// belonging to a different AE / layout / song / width).
///
/// Never panics: a bad cache entry must degrade to a miss, never take down training.
/// Returns the flat host `Vec<f32>` — no device is touched, so this is safe to call from
/// the CPU-only loader worker.
pub(crate) fn read_blob(dir: &Path, want: &ZBlobMeta) -> Option<Vec<f32>> {
    let path = blob_path(dir, want.song_id);
    // `from_file` appends the canonical extension when the path has none; ours is explicit.
    let reader = burn_pack::Reader::from_file(&path).ok()?;

    let scalars = reader.scalars();
    let uint = |key: &str| -> Option<u64> {
        match scalars.get(key)? {
            burn_pack::Scalar::UInt(v) => Some(*v),
            _ => None,
        }
    };
    // Identity gate — a mismatch on any of these means the blob is not ours.
    if uint(S_AE_HASH)? != want.ae_hash
        || uint(S_LAYOUT_HASH)? != want.layout_hash
        || uint(S_SONG_ID)? != want.song_id
        || uint(S_LATENT_DIM)? != want.latent_dim as u64
    {
        return None;
    }
    let t_global = uint(S_T_GLOBAL)? as usize;

    // burnpack validates its own container header and sizes; a truncated or corrupt file
    // surfaces as an `Err` here rather than as a short read.
    let raw = reader.tensor_data(Z_TENSOR).ok()?;
    let expected_len = t_global * 16 * want.latent_dim;
    if raw.len() != expected_len * std::mem::size_of::<f32>() {
        return None;
    }
    TensorData::from_bytes_vec(raw, [t_global, 16, want.latent_dim], DType::F32)
        .to_vec::<f32>()
        .ok()
}

// ---------------------------------------------------------------------------
// catalog
// ---------------------------------------------------------------------------

/// CSV header. Mirrors the `LaneCatalog` convention in
/// `crate::auto_encoder::lane_score`: the header line is skipped implicitly on load
/// because column 0 fails to parse as `u64`, and new columns are appended LAST so older
/// files keep parsing.
pub(crate) const Z_CACHE_CATALOG_HEADER: &str =
    "song,ae_hash,layout_hash,t_global,latent_dim,bytes,filename";

/// What the catalog remembers about one cached song.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ZCacheEntry {
    pub(crate) ae_hash: u64,
    pub(crate) layout_hash: u64,
    pub(crate) t_global: usize,
    pub(crate) latent_dim: usize,
    pub(crate) bytes: u64,
}

/// Which songs have a blob on disk — the authority, so the cache dir is NEVER scanned.
///
/// Only ever grows (an `insert` refreshes in place), matching `LaneCatalog`.
#[derive(Default, Debug)]
pub(crate) struct ZCacheCatalog {
    entries: HashMap<u64, ZCacheEntry>,
    /// Human-readable song filenames, echoed into the last CSV column for debuggability.
    names: HashMap<u64, String>,
}

impl ZCacheCatalog {
    /// Load the catalog, or an empty one if the file is absent or unreadable.
    ///
    /// Tolerant by construction (the restart loop can kill the process mid-write): a
    /// missing file, a header line, and any malformed row all degrade to "fewer known
    /// entries", which costs a re-encode but is never incorrect.
    pub(crate) fn load(path: &Path) -> Self {
        let mut catalog = Self::default();
        let Ok(content) = std::fs::read_to_string(path) else {
            return catalog;
        };
        for line in content.lines() {
            let mut it = line.split(',').map(str::trim);
            let parsed = (|| {
                let song = it.next()?.parse::<u64>().ok()?; // header fails here ⇒ skipped
                let ae_hash = it.next()?.parse::<u64>().ok()?;
                let layout_hash = it.next()?.parse::<u64>().ok()?;
                let t_global = it.next()?.parse::<usize>().ok()?;
                let latent_dim = it.next()?.parse::<usize>().ok()?;
                let bytes = it.next()?.parse::<u64>().ok()?;
                // appended-last, optional (see the header doc)
                let filename = it.next().filter(|s| !s.is_empty()).map(str::to_string);
                Some((
                    song,
                    ZCacheEntry {
                        ae_hash,
                        layout_hash,
                        t_global,
                        latent_dim,
                        bytes,
                    },
                    filename,
                ))
            })();
            if let Some((song, entry, filename)) = parsed {
                catalog.entries.insert(song, entry);
                if let Some(filename) = filename {
                    catalog.names.insert(song, filename);
                }
            }
        }
        catalog
    }

    /// Persist the catalog **atomically** (temp + rename).
    ///
    /// This deliberately deviates from `LaneCatalog::save`'s plain `fs::write`: a torn
    /// catalog loses hit information for the whole corpus, and each lost row costs 20-40 s
    /// of GPU re-encode, whereas a torn `lane_scores.csv` only loses a float.
    pub(crate) fn save(&self, path: &Path) -> std::io::Result<()> {
        use std::fmt::Write as _;
        let mut s = String::with_capacity(self.entries.len() * 72 + Z_CACHE_CATALOG_HEADER.len());
        let _ = writeln!(s, "{Z_CACHE_CATALOG_HEADER}");
        for (song, e) in &self.entries {
            let name = self.names.get(song).map(String::as_str).unwrap_or("");
            let _ = writeln!(
                s,
                "{},{},{},{},{},{},{}",
                song, e.ae_hash, e.layout_hash, e.t_global, e.latent_dim, e.bytes, name
            );
        }
        let tmp = path.with_extension(format!("csv.tmp-{}", std::process::id()));
        std::fs::write(&tmp, s)?;
        std::fs::rename(&tmp, path)
    }

    /// The entry for `song_id`, but only if it matches the current AE + layout + width.
    /// A stale entry reads as absent, so the caller re-encodes and overwrites it.
    pub(crate) fn get_valid(
        &self,
        song_id: u64,
        ae_hash: u64,
        layout_hash: u64,
        latent_dim: usize,
    ) -> Option<&ZCacheEntry> {
        self.entries.get(&song_id).filter(|e| {
            e.ae_hash == ae_hash && e.layout_hash == layout_hash && e.latent_dim == latent_dim
        })
    }

    pub(crate) fn insert(&mut self, song_id: u64, entry: ZCacheEntry) {
        self.entries.insert(song_id, entry);
    }

    pub(crate) fn remove(&mut self, song_id: u64) {
        self.entries.remove(&song_id);
    }

    /// Record the human-readable filename for a song (echoed into the CSV).
    pub(crate) fn set_name(&mut self, song_id: u64, name: &str) {
        self.names.insert(song_id, name.to_string());
    }

    /// Total bytes across cached blobs, for the `max_bytes` ceiling.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.bytes).sum()
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Map every corpus song's `song_id` to its filename, for the catalog's (cosmetic but
/// very useful) trailing column — a catalog of bare 64-bit hashes is painful to inspect.
/// Uses the same glob and the same hash the reader worker stamps onto `ChannelsNotes`.
pub(crate) fn glob_song_names() -> HashMap<u64, String> {
    let mut names = HashMap::new();
    let Ok(paths) = glob::glob(crate::MIDI_FILES_PATTERN) else {
        return names;
    };
    for path in paths.flatten() {
        let name = path.to_string_lossy().into_owned();
        names.insert(
            crate::auto_encoder::lane_score::LaneId::song_hash(&name),
            name,
        );
    }
    names
}

// ---------------------------------------------------------------------------
// pipeline
// ---------------------------------------------------------------------------

/// One song, ready for the trainer: the parsed notes, the recomputed sidecars, the
/// curriculum prefix length, and — on a cache HIT — the whole song's `ẑ`.
///
/// `z_hat` is `None` on a miss, which is the trainer's signal to run the GPU encode
/// itself (the encode cannot move off the trainer thread: single CUDA stream).
///
/// Note the stack-expanded `ArGridPlan` is deliberately NOT carried here — it is ~100 MB
/// of `SingleTickNotes` per song, and with a bounded(2) channel two of them in flight is a
/// host-RAM hazard in a process already fighting a leak. The trainer rebuilds it (cheap)
/// only on the miss path, where it is dwarfed by the encode.
pub(crate) struct PreparedSong {
    pub(crate) song: crate::auto_encoder::note_sequence::ChannelsNotes,
    pub(crate) sidecars: super::data::GridSidecars,
    /// Global-tick length of the curriculum prefix the trainer will actually use.
    pub(crate) t_prefix: usize,
    /// Whole-song `ẑ` `[t_global * 16 * latent_dim]` on a hit; `None` on a miss.
    pub(crate) z_hat: Option<Vec<f32>>,
}

/// A freshly-encoded whole-song `ẑ` on its way to disk.
pub(crate) struct CacheWrite {
    pub(crate) song_id: u64,
    pub(crate) t_global: usize,
    pub(crate) latent_dim: usize,
    pub(crate) z_hat: Vec<f32>,
}

/// Immutable identity + placement shared by both workers.
#[derive(Clone)]
pub(crate) struct ZCacheCtx {
    pub(crate) ae_hash: u64,
    pub(crate) layout_hash: u64,
    pub(crate) latent_dim: usize,
    pub(crate) dir: PathBuf,
    pub(crate) catalog_path: PathBuf,
    pub(crate) catalog: std::sync::Arc<std::sync::Mutex<ZCacheCatalog>>,
}

/// CPU-only loader: pulls parsed songs, does the host-side expand/segment/sidecar work,
/// and on a catalog hit reads the song's `ẑ` blob off disk — all off the trainer thread,
/// so it overlaps the GPU step. Touches no device.
///
/// Exits when either channel closes.
pub(crate) async fn z_cache_loader_worker(
    ctx: ZCacheCtx,
    outer_io: OuterConfig,
    needed_global: usize,
    read_enabled: bool,
    songs_rx: async_channel::Receiver<crate::auto_encoder::note_sequence::ChannelsNotes>,
    out_tx: async_channel::Sender<PreparedSong>,
) {
    while let Ok(song) = songs_rx.recv().await {
        let plan = super::data::ArGridPlan::new(&song, &outer_io);
        let (_, t_prefix) = plan.ticks_for(needed_global);
        let sidecars = super::data::build_sidecars(&plan, needed_global);

        let z_hat = read_enabled
            .then(|| load_cached(&ctx, song.song_id))
            .flatten();

        // `plan` (and its ~100 MB of expanded ticks) dies here — see `PreparedSong`.
        drop(plan);
        if out_tx
            .send(PreparedSong {
                song,
                sidecars,
                t_prefix,
                z_hat,
            })
            .await
            .is_err()
        {
            break;
        }
    }
}

/// Catalog lookup + blob read for one song. A row that turns out to be unreadable is
/// dropped from the catalog so the cacher rewrites it, rather than lying forever.
fn load_cached(ctx: &ZCacheCtx, song_id: u64) -> Option<Vec<f32>> {
    {
        let catalog = ctx.catalog.lock().ok()?;
        catalog.get_valid(song_id, ctx.ae_hash, ctx.layout_hash, ctx.latent_dim)?;
    } // lock released before the (slow) disk read
    let want = ZBlobMeta {
        ae_hash: ctx.ae_hash,
        layout_hash: ctx.layout_hash,
        song_id,
        // Ignored on read: the true length comes from the blob's own scalar, since the
        // blob is whole-song while the caller only knows the curriculum prefix.
        t_global: 0,
        latent_dim: ctx.latent_dim,
    };
    match read_blob(&ctx.dir, &want) {
        Some(z) => Some(z),
        None => {
            log::warn!(
                "z_cache: song {song_id:016x} is catalogued but its blob is missing or \
                 unreadable — dropping the row so it is re-encoded"
            );
            if let Ok(mut catalog) = ctx.catalog.lock() {
                catalog.remove(song_id);
                let _ = catalog.save(&ctx.catalog_path);
            }
            None
        }
    }
}

/// CPU-only cacher: persists freshly-encoded whole-song `ẑ` and updates the catalog.
///
/// The catalog is saved after EVERY successful blob write. That is what makes the cache
/// survive the ~2 h restart loop's `SIGKILL` at an arbitrary moment; at ~30 KB for the
/// whole corpus the write is free. The ordering — blob renamed into place *then*
/// catalogued — is deliberate: a crash between the two costs one re-encode, whereas the
/// reverse would leave a row pointing at a file that does not exist.
///
/// Exits when the channel closes, so the caller must `drop` the sender and `await` this
/// task rather than aborting it (an abort at the 2 h cap would discard in-flight blobs).
pub(crate) async fn z_cacher_worker(
    ctx: ZCacheCtx,
    max_bytes: u64,
    names: HashMap<u64, String>,
    rx: async_channel::Receiver<CacheWrite>,
) {
    let mut warned_full = false;
    while let Ok(write) = rx.recv().await {
        if max_bytes > 0 {
            let total = ctx.catalog.lock().map(|c| c.total_bytes()).unwrap_or(0);
            if total >= max_bytes {
                if !warned_full {
                    warned_full = true;
                    log::warn!(
                        "z_cache: cache is at {total} bytes (ceiling {max_bytes}); no longer \
                         writing new blobs. Existing entries are kept and still served."
                    );
                }
                continue;
            }
        }
        let meta = ZBlobMeta {
            ae_hash: ctx.ae_hash,
            layout_hash: ctx.layout_hash,
            song_id: write.song_id,
            t_global: write.t_global,
            latent_dim: write.latent_dim,
        };
        match write_blob_atomic(&ctx.dir, &meta, write.z_hat) {
            Ok(bytes) => {
                if let Ok(mut catalog) = ctx.catalog.lock() {
                    catalog.insert(
                        write.song_id,
                        ZCacheEntry {
                            ae_hash: ctx.ae_hash,
                            layout_hash: ctx.layout_hash,
                            t_global: write.t_global,
                            latent_dim: write.latent_dim,
                            bytes,
                        },
                    );
                    if let Some(name) = names.get(&write.song_id) {
                        catalog.set_name(write.song_id, name);
                    }
                    if let Err(e) = catalog.save(&ctx.catalog_path) {
                        log::warn!("z_cache: failed to save the catalog: {e}");
                    }
                    log::info!(
                        "z_cache: cached song {:016x} ({} ticks, {bytes} B); {} songs cached",
                        write.song_id,
                        write.t_global,
                        catalog.len()
                    );
                }
            }
            Err(e) => log::warn!(
                "z_cache: failed to write the blob for song {:016x}: {e}",
                write.song_id
            ),
        }
    }
}

#[cfg(test)]
mod tests;
