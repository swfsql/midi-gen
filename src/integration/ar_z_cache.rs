//! The invariants the AR `ẑ` disk cache rests on, driven through a real (tiny) AE.
//!
//! The cache stores the **whole song's aligned `ẑ`** and lets the trainer (a) slice the
//! curriculum prefix out of it and (b) recover `z`/`probs` with the codebook. That is only
//! sound if two things hold, and both are pinned here:
//!
//! 1. **The codebook commutes with the freeze alignment** — so caching `ẑ` (32-wide)
//!    instead of `probs` (512-wide) changes nothing. This is the load-bearing claim; it
//!    would break the moment `Codebook::forward` stopped being a pure per-row map.
//! 2. **A budgeted grid is a plain prefix of the whole-song grid** — so "cache whole,
//!    slice N" is exact, and raising `max_consecutive_inner_patches` never invalidates a
//!    cached blob.

use super::ar_alignment::aligned_grid;
use super::*;
use crate::auto_encoder::note_sequence::{NoteSequenceConfig, notes_sequence};
use crate::auto_regressive::train::z_cache::{ZBlobMeta, read_blob, write_blob_atomic};
use crate::auto_regressive::train::{
    ArGridPlan, align_z_hat, build_sidecars, encode_song_lane_z_hat,
};

const K: usize = 4; // codebook size

#[test]
fn codebook_commutes_with_freeze_alignment() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);

    let plan = ArGridPlan::new(&cn, &outer);
    let lanes = encode_song_lane_z_hat(&plan, &model.encoder, &cfg, &outer, &device);

    // Path A — what the cache does: align ẑ, THEN quantize the assembled grid.
    let (t_a, z_hat_aligned) = align_z_hat(&plan, &lanes, latent, usize::MAX);
    let zh: Tensor<3> = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(z_hat_aligned, [1, t_a * 16, latent]),
        &device,
    );
    let (probs_a, z_a) = model.codebook.forward(zh);
    let probs_a: Vec<f32> = probs_a.into_data().iter::<f32>().collect();
    let z_a: Vec<f32> = z_a.into_data().iter::<f32>().collect();

    // Path B — what the pre-cache code did: quantize each lane, THEN align z and probs.
    let mut lane_z: Vec<Vec<f32>> = Vec::with_capacity(16);
    let mut lane_probs: Vec<Vec<f32>> = Vec::with_capacity(16);
    for lane in &lanes {
        let n = lane.len() / latent;
        let t: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(lane.clone(), [1, n, latent]),
            &device,
        );
        let (p, z) = model.codebook.forward(t);
        lane_z.push(z.into_data().iter::<f32>().collect());
        lane_probs.push(p.into_data().iter::<f32>().collect());
    }
    let (t_b, z_b) = align_z_hat(&plan, &lane_z, latent, usize::MAX);
    let (_, probs_b) = align_z_hat(&plan, &lane_probs, K, usize::MAX);

    assert_eq!(t_a, t_b);
    assert_eq!(z_a.len(), z_b.len());
    assert_eq!(probs_a.len(), probs_b.len());
    for (i, (a, b)) in z_a.iter().zip(z_b.iter()).enumerate() {
        assert!((a - b).abs() < 1e-5, "z differs at {i}: {a} vs {b}");
    }
    for (i, (a, b)) in probs_a.iter().zip(probs_b.iter()).enumerate() {
        assert!((a - b).abs() < 1e-5, "probs differ at {i}: {a} vs {b}");
    }

    // Self-guard: under `Codebook::bypass` probs are all-zero and the comparison above
    // would pass vacuously. A real soft assignment sums to 1 per row.
    let row0: f32 = probs_a[..K].iter().sum();
    assert!(
        (row0 - 1.0).abs() < 1e-4,
        "probs must be a real distribution (codebook bypass would make this test vacuous)"
    );
}

#[test]
fn a_budgeted_grid_is_a_plain_prefix_of_the_whole_song_grid() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);

    let plan = ArGridPlan::new(&cn, &outer);
    let lanes = encode_song_lane_z_hat(&plan, &model.encoder, &cfg, &outer, &device);
    let (t_full, full) = align_z_hat(&plan, &lanes, latent, usize::MAX);
    assert_eq!(t_full, plan.ticks_for(usize::MAX).1);

    // 0 ⇒ empty; 1 ⇒ the first step; a mid budget; and a budget past the end ⇒ the whole
    // song (never more). Each must be byte-for-byte the corresponding prefix.
    for budget in [0, 1, t_full / 2, t_full, t_full + 97] {
        let (t, z) = align_z_hat(&plan, &lanes, latent, budget);
        assert!(t <= t_full, "budget {budget} produced {t} > {t_full} ticks");
        assert_eq!(t * 16 * latent, z.len());
        assert_eq!(
            &full[..t * 16 * latent],
            z.as_slice(),
            "budget {budget} is not a prefix of the whole-song grid"
        );

        // the sidecars must agree with the SAME prefix (they walk the same recurrence).
        let side = build_sidecars(&plan, budget);
        assert_eq!(t, side.t_global);
        assert_eq!(t * 16, side.active.len());
        assert_eq!(t * 16, side.transition.len());
        assert_eq!(t * 16, side.stacked.len());
    }
}

#[test]
fn sidecars_of_a_budget_are_a_prefix_of_the_whole_song_sidecars() {
    let outer = outer_tiny();
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let plan = ArGridPlan::new(&cn, &outer);
    let full = build_sidecars(&plan, usize::MAX);

    for budget in [1, full.t_global / 2, full.t_global] {
        let side = build_sidecars(&plan, budget);
        let t = side.t_global;
        assert_eq!(&full.clock_positions[..t], side.clock_positions.as_slice());
        assert_eq!(&full.active[..t * 16], side.active.as_slice());
        assert_eq!(&full.transition[..t * 16], side.transition.as_slice());
        assert_eq!(&full.stacked[..t * 16], side.stacked.as_slice());
    }
}

#[test]
fn hit_path_grid_equals_miss_path_grid() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);

    // MISS path: encode + align the whole song, exactly as the trainer does.
    let miss = aligned_grid(&cn, &outer, &cfg, &model, usize::MAX, &device);

    // Round-trip the whole-song ẑ through a real blob, as the cacher/loader would.
    let dir = temp_dir::TempDir::new().unwrap();
    let meta = ZBlobMeta {
        ae_hash: 0xFEED_FACE_DEAD_BEEF,
        layout_hash: 0x0BAD_C0DE_0BAD_C0DE,
        song_id: cn.song_id,
        t_global: miss.t_global,
        latent_dim: latent,
    };
    write_blob_atomic(dir.path(), &meta, miss.z_hat.clone()).unwrap();
    let hit_z_hat = read_blob(dir.path(), &meta).expect("the blob must read back");

    // The cached ẑ is bit-identical, so every downstream grid is too.
    assert_eq!(miss.z_hat, hit_z_hat);

    // And a curriculum prefix taken from the cached whole-song blob matches encoding
    // that prefix directly — the actual hit-vs-miss comparison the trainer relies on.
    let budget = miss.t_global.max(2) / 2;
    let direct = aligned_grid(&cn, &outer, &cfg, &model, budget, &device);
    let sliced = &hit_z_hat[..direct.t_global * 16 * latent];
    assert_eq!(direct.z_hat.as_slice(), sliced);
}
