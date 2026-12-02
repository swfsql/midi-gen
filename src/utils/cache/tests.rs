//! Tests for the SSM cache blend/broadcast helpers.
//!
//! We build **tiny** caches from the zero cache of a tiny Mamba-3 block (the smallest valid
//! shapes: 1 head, 1 per-head dim, state rank 2, MIMO rank 1), fill each set with a constant
//! so batch slices are distinguishable, then check that:
//!   - `blend_caches` reverts exactly the `keep_old == 1` batch lanes (the per-lane
//!     freeze), taking `new` elsewhere, across every cached tensor;
//!   - `broadcast_batch` fans a batch-1 cache out to batch `n` without altering values.

use super::*;

/// A tiny cache set (one layer) with every tensor filled with `val`, batch `b`.
fn filled(b: usize, val: f32) -> Vec<Mamba3Cache> {
    struct Fill(f32);
    impl TensorZip for Fill {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            drop(b);
            a.add_scalar(self.0)
        }
    }
    let device = Device::default();
    // smallest valid shapes: d_inner = d_model = 1 ⇒ nheads = 1, per_head_dim = 1.
    let block = Mamba3Config::new(1)
        .with_expand(1)
        .with_per_head_dim(1)
        .with_state_rank(2)
        .with_mimo_rank(1)
        .init(&device);
    let zero = vec![block.zero_cache(b, &device)]; // Complex2D ⇒ RotationState::Angle
    zero.clone().zip_tensors(zero, &mut Fill(val))
}

/// Every scalar in layer 0's `ssm_bhpr`, per batch row (batch is dim 0).
fn ssm_rows(caches: &[Mamba3Cache]) -> Vec<Vec<f32>> {
    let t = caches[0].ssm_bhpr.clone();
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
/// the rotation state too, not just the SSM state).
fn rotation_first(caches: &[Mamba3Cache], i: usize) -> f32 {
    let RotationState::Angle(t) = &caches[0].frame.rotation else {
        panic!("expected Angle");
    };
    t.clone()
        .narrow(0, i, 1)
        .into_data()
        .iter::<f32>()
        .next()
        .unwrap()
}

/// The tap FIFO's first `x` scalar of batch row `i` (the trapezoid's carried sample).
fn tap_x_first(caches: &[Mamba3Cache], i: usize) -> f32 {
    let fifo = caches[0]
        .frame
        .tap_fifo
        .as_ref()
        .expect("the lag-1 tap pattern keeps a tap FIFO");
    fifo.x_buhp
        .clone()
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
    // and so is the tap FIFO.
    assert!((tap_x_first(&blended, 0) - 1.0).abs() < 1e-6);
    assert!((tap_x_first(&blended, 1) - 2.0).abs() < 1e-6);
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
