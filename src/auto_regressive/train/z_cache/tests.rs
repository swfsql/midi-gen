//! Host-only tests for the AR `ẑ` disk cache: identity hashing, the burnpack blob
//! round-trip and its rejection paths, and the CSV catalog's tolerance properties.
//! No device is touched anywhere here — the whole point of this module is that the
//! loader worker can run it off the GPU thread.

use super::*;

/// A deterministic ramp so a round-trip mismatch is obvious rather than coincidental.
fn ramp(t_global: usize, latent_dim: usize) -> Vec<f32> {
    (0..t_global * 16 * latent_dim)
        .map(|i| i as f32 * 0.25 - 3.0)
        .collect()
}

fn meta(song_id: u64, t_global: usize, latent_dim: usize) -> ZBlobMeta {
    ZBlobMeta {
        ae_hash: 0xAAAA_BBBB_CCCC_DDDD,
        layout_hash: 0x1111_2222_3333_4444,
        song_id,
        t_global,
        latent_dim,
    }
}

// ---------------------------------------------------------------------------
// identity
// ---------------------------------------------------------------------------

/// Pinned against the published FNV-1a-64 test vectors. This guards the cache far more
/// than it guards the function: silently changing the algorithm would invalidate every
/// blob on disk with no other symptom.
#[test]
fn fnv1a64_matches_the_published_vectors() {
    assert_eq!(0xcbf2_9ce4_8422_2325, fnv1a64(b""));
    assert_eq!(0xaf63_dc4c_8601_ec8c, fnv1a64(b"a"));
    assert_eq!(0x8594_4171_f739_67e8, fnv1a64(b"foobar"));
}

#[test]
fn fnv1a64_chaining_is_order_sensitive() {
    // The AE identity chains weights then config; swapping them must not collide.
    let ab = fnv1a64_with(fnv1a64(b"aa"), b"bb");
    let ba = fnv1a64_with(fnv1a64(b"bb"), b"aa");
    assert_ne!(ab, ba);
}

// ---------------------------------------------------------------------------
// blob
// ---------------------------------------------------------------------------

#[test]
fn blob_round_trips_bit_identically() {
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(7, 5, 4);
    let z = ramp(m.t_global, m.latent_dim);

    let bytes = write_blob_atomic(dir.path(), &m, z.clone()).unwrap();
    assert!(bytes > 0);

    let back = read_blob(dir.path(), &m).expect("a freshly written blob must read back");
    assert_eq!(z, back, "the payload must survive the round-trip exactly");
}

#[test]
fn blob_rejects_a_foreign_identity() {
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(7, 5, 4);
    write_blob_atomic(dir.path(), &m, ramp(m.t_global, m.latent_dim)).unwrap();

    // Each field alone is enough to disqualify the blob.
    let mut wrong_ae = m;
    wrong_ae.ae_hash ^= 1;
    assert!(
        read_blob(dir.path(), &wrong_ae).is_none(),
        "a re-trained AE must miss"
    );

    let mut wrong_layout = m;
    wrong_layout.layout_hash ^= 1;
    assert!(
        read_blob(dir.path(), &wrong_layout).is_none(),
        "a changed data layout must miss"
    );

    let mut wrong_latent = m;
    wrong_latent.latent_dim += 1;
    assert!(
        read_blob(dir.path(), &wrong_latent).is_none(),
        "a changed latent width must miss"
    );
}

#[test]
fn blob_absent_is_a_miss_not_a_panic() {
    let dir = temp_dir::TempDir::new().unwrap();
    assert!(read_blob(dir.path(), &meta(1234, 3, 2)).is_none());
}

#[test]
fn truncated_blob_is_a_miss_not_a_panic() {
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(7, 6, 4);
    write_blob_atomic(dir.path(), &m, ramp(m.t_global, m.latent_dim)).unwrap();

    // Lop off the tail: burnpack's own container validation (or our length check) must
    // catch it. A corrupt cache entry has to degrade to a miss, never take down training.
    let path = blob_path(dir.path(), m.song_id);
    let len = std::fs::metadata(&path).unwrap().len();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(len - 8).unwrap();
    drop(file);

    assert!(read_blob(dir.path(), &m).is_none());
}

#[test]
fn garbage_blob_is_a_miss_not_a_panic() {
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(9, 2, 2);
    std::fs::write(
        blob_path(dir.path(), m.song_id),
        b"not a burnpack container",
    )
    .unwrap();
    assert!(read_blob(dir.path(), &m).is_none());
}

#[test]
fn atomic_write_leaves_no_temp_files() {
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(7, 4, 4);
    write_blob_atomic(dir.path(), &m, ramp(m.t_global, m.latent_dim)).unwrap();

    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temp files left behind: {leftovers:?}"
    );
}

#[test]
fn rewriting_a_blob_replaces_it_in_place() {
    // A changed AE re-encodes onto the SAME path, so the cache must not grow unboundedly.
    let dir = temp_dir::TempDir::new().unwrap();
    let m = meta(7, 4, 4);
    write_blob_atomic(dir.path(), &m, ramp(m.t_global, m.latent_dim)).unwrap();

    let mut m2 = m;
    m2.ae_hash ^= 0xFFFF;
    let z2: Vec<f32> = ramp(m2.t_global, m2.latent_dim)
        .iter()
        .map(|v| -v)
        .collect();
    write_blob_atomic(dir.path(), &m2, z2.clone()).unwrap();

    let files = std::fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(1, files, "the rewrite must overwrite, not accumulate");
    assert_eq!(z2, read_blob(dir.path(), &m2).unwrap());
    assert!(
        read_blob(dir.path(), &m).is_none(),
        "the old identity is now stale"
    );
}

// ---------------------------------------------------------------------------
// catalog
// ---------------------------------------------------------------------------

fn entry(t_global: usize) -> ZCacheEntry {
    ZCacheEntry {
        ae_hash: 11,
        layout_hash: 22,
        t_global,
        latent_dim: 32,
        bytes: 4096,
    }
}

#[test]
fn catalog_round_trips_and_skips_its_header() {
    let dir = temp_dir::TempDir::new().unwrap();
    let path = dir.path().join("ar-zcache_catalog.csv");

    let mut cat = ZCacheCatalog::default();
    cat.insert(1, entry(100));
    cat.insert(2, entry(200));
    cat.set_name(1, "runescape-harmony.mid");
    cat.save(&path).unwrap();

    let back = ZCacheCatalog::load(&path);
    assert_eq!(2, back.len(), "the header line must not be parsed as a row");
    assert_eq!(Some(&entry(100)), back.get_valid(1, 11, 22, 32));
    assert_eq!(Some(&entry(200)), back.get_valid(2, 11, 22, 32));
}

#[test]
fn catalog_missing_file_is_empty() {
    let dir = temp_dir::TempDir::new().unwrap();
    let cat = ZCacheCatalog::load(&dir.path().join("nope.csv"));
    assert_eq!(0, cat.len());
}

#[test]
fn catalog_skips_malformed_lines_and_keeps_the_rest() {
    let dir = temp_dir::TempDir::new().unwrap();
    let path = dir.path().join("c.csv");
    std::fs::write(
        &path,
        format!(
            "{Z_CACHE_CATALOG_HEADER}\n\
             1,11,22,100,32,4096,a.mid\n\
             this is not a row\n\
             2,notanumber,22,100,32,4096,b.mid\n\
             \n\
             3,11,22,300,32,4096,c.mid\n"
        ),
    )
    .unwrap();

    let cat = ZCacheCatalog::load(&path);
    assert_eq!(2, cat.len(), "only the two well-formed rows survive");
    assert!(cat.get_valid(1, 11, 22, 32).is_some());
    assert!(cat.get_valid(3, 11, 22, 32).is_some());
    assert!(cat.get_valid(2, 11, 22, 32).is_none());
}

#[test]
fn catalog_tolerates_a_missing_trailing_column() {
    // The filename column is appended-last and optional, so a catalog written by an
    // older build must still load.
    let dir = temp_dir::TempDir::new().unwrap();
    let path = dir.path().join("c.csv");
    std::fs::write(
        &path,
        format!("{Z_CACHE_CATALOG_HEADER}\n1,11,22,100,32,4096\n"),
    )
    .unwrap();

    let cat = ZCacheCatalog::load(&path);
    assert_eq!(1, cat.len());
    assert_eq!(Some(&entry(100)), cat.get_valid(1, 11, 22, 32));
}

#[test]
fn catalog_get_valid_rejects_a_stale_identity() {
    let mut cat = ZCacheCatalog::default();
    cat.insert(1, entry(100));

    assert!(
        cat.get_valid(1, 11, 22, 32).is_some(),
        "matching identity hits"
    );
    assert!(cat.get_valid(1, 99, 22, 32).is_none(), "changed AE misses");
    assert!(
        cat.get_valid(1, 11, 99, 32).is_none(),
        "changed layout misses"
    );
    assert!(
        cat.get_valid(1, 11, 22, 64).is_none(),
        "changed latent width misses"
    );
}

#[test]
fn catalog_insert_refreshes_in_place_and_totals_bytes() {
    let mut cat = ZCacheCatalog::default();
    cat.insert(1, entry(100));
    cat.insert(1, entry(500)); // same song re-cached after an AE change
    assert_eq!(1, cat.len());
    assert_eq!(500, cat.get_valid(1, 11, 22, 32).unwrap().t_global);
    assert_eq!(4096, cat.total_bytes());

    cat.insert(2, entry(100));
    assert_eq!(8192, cat.total_bytes());
    cat.remove(1);
    assert_eq!(4096, cat.total_bytes());
}
