//! Tests for the SSM cache blend/broadcast helpers used by the V2 generation flow.
//!
//! We build **tiny** `SingleSsd` caches directly from
//! [`Mamba3SingleSsdCacheConfig`] (no model — the smallest valid shapes: 1 head, 1
//! per-head dim, state rank 2), fill each set with a constant so batch slices are
//! distinguishable, then check that:
//!   - `blend_caches` reverts exactly the `keep_old == 1` batch lanes (the per-lane
//!     freeze), taking `new` elsewhere, across every cached tensor;
//!   - `broadcast_batch` fans a batch-1 cache out to batch `n` without altering values.

use super::*;
use burn_mamba::mamba3::single_ssd::cache::{
    Mamba3SingleSsdCache, Mamba3SingleSsdCacheConfig, Mamba3SingleSsdCaches,
};

/// A tiny cache set (one layer) with every tensor filled with `val`, batch `b`.
fn filled(b: usize, val: f32) -> Mamba3Caches {
    let device = Device::default();
    // smallest valid shapes: nheads=1, num_rope_angles=1, state_rank=2, per_head_dim=1.
    let cfg = Mamba3SingleSsdCacheConfig::new(b, 1, 1)
        .with_state_rank(2)
        .with_per_head_dim(1)
        .with_mimo_rank(1);
    let zero = cfg.init(&device); // Complex2D ⇒ RotationState::Angle
    let c = Mamba3SingleSsdCache {
        ssm_bhpr: zero.ssm_bhpr.add_scalar(val),
        k_state_bmhr: zero.k_state_bmhr.add_scalar(val),
        v_state_bhp: zero.v_state_bhp.add_scalar(val),
        rotation: match zero.rotation {
            RotationState::Angle(t) => RotationState::Angle(t.add_scalar(val)),
            RotationState::Quaternion(t) => RotationState::Quaternion(t.add_scalar(val)),
        },
    };
    Mamba3Caches::SingleSsd(Mamba3SingleSsdCaches { caches: vec![c] })
}

/// Every scalar in layer 0's `ssm_bhpr`, per batch row (batch is dim 0).
fn ssm_rows(caches: &Mamba3Caches) -> Vec<Vec<f32>> {
    let Mamba3Caches::SingleSsd(cs) = caches else {
        panic!("expected SingleSsd");
    };
    let t = cs.caches[0].ssm_bhpr.clone();
    let b = t.dims()[0];
    (0..b)
        .map(|i| {
            t.clone()
                .narrow(0, i, 1)
                .into_data()
                .iter::<f32>()
                .collect()
        })
        .collect()
}

/// The rotation-angle tensor's first scalar of batch row `i` (checks blend touches
/// the rotation state too, not just the three SSM tensors).
fn rotation_first(caches: &Mamba3Caches, i: usize) -> f32 {
    let Mamba3Caches::SingleSsd(cs) = caches else {
        panic!("expected SingleSsd");
    };
    let RotationState::Angle(t) = &cs.caches[0].rotation else {
        panic!("expected Angle");
    };
    t.clone()
        .narrow(0, i, 1)
        .into_data()
        .iter::<f32>()
        .next()
        .unwrap()
}

#[test]
fn blend_caches_reverts_frozen_lanes_and_advances_the_rest() {
    let old = filled(2, 1.0);
    let new = filled(2, 2.0);
    // keep_old = [1, 0]: batch0 frozen (take old), batch1 advances (take new).
    let keep_old = Tensor::<1>::from_floats([1.0, 0.0], &Device::default());
    let blended = blend_caches(new, old, keep_old);

    let rows = ssm_rows(&blended);
    assert!(
        rows[0].iter().all(|&v| (v - 1.0).abs() < 1e-6),
        "frozen lane keeps old"
    );
    assert!(
        rows[1].iter().all(|&v| (v - 2.0).abs() < 1e-6),
        "active lane takes new"
    );
    // the rotation state is blended by the same rule.
    assert!((rotation_first(&blended, 0) - 1.0).abs() < 1e-6);
    assert!((rotation_first(&blended, 1) - 2.0).abs() < 1e-6);
}

#[test]
fn blend_caches_all_frozen_or_all_active_are_identities() {
    let device = Device::default();
    let both_new = blend_caches(
        filled(2, 2.0),
        filled(2, 1.0),
        Tensor::<1>::zeros([2], &device),
    );
    assert!(
        ssm_rows(&both_new)
            .iter()
            .flatten()
            .all(|&v| (v - 2.0).abs() < 1e-6)
    );

    let both_old = blend_caches(
        filled(2, 2.0),
        filled(2, 1.0),
        Tensor::<1>::ones([2], &device),
    );
    assert!(
        ssm_rows(&both_old)
            .iter()
            .flatten()
            .all(|&v| (v - 1.0).abs() < 1e-6)
    );
}

#[test]
fn broadcast_batch_fans_out_without_changing_values() {
    let one = filled(1, 3.0);
    let three = broadcast_batch(one, 3);
    let rows = ssm_rows(&three);
    assert_eq!(3, rows.len());
    assert!(rows.iter().flatten().all(|&v| (v - 3.0).abs() < 1e-6));
    // rotation state fanned out too.
    assert!((rotation_first(&three, 2) - 3.0).abs() < 1e-6);
}
