//! Tests for the autodiff-device strip helpers.
//!
//! [`strip_if`] is the single dual-topology boundary: it must move a tensor to the inner
//! (plain) backend when told the source was autodiff, and be a no-op otherwise — this is
//! what keeps gradient-free metric/log work off the autodiff device (the suspected
//! long-run host-RAM leak). Because `.inner()` *panics* on an already-plain tensor, the
//! `!is_autodiff` no-op path must never call it.

use super::*;

#[test]
fn strip_if_moves_an_autodiff_tensor_to_the_inner_backend() {
    let device = Device::default().autodiff();
    let t = Tensor::<1>::from_floats([1.0, 2.0], &device);
    assert!(t.device().is_autodiff());
    // is_autodiff = true ⇒ strip via `.inner()` → plain backend, values preserved.
    let stripped = strip_if(t, true);
    assert!(!stripped.device().is_autodiff());
    assert_eq!(
        vec![1.0, 2.0],
        stripped.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn strip_if_is_a_no_op_on_an_already_plain_tensor() {
    let device = Device::default();
    let t = Tensor::<1>::from_floats([3.0, 4.0], &device);
    assert!(!t.device().is_autodiff());
    // is_autodiff = false ⇒ must NOT call `.inner()` (would panic); returns the tensor as-is.
    let same = strip_if(t, false);
    assert!(!same.device().is_autodiff());
    assert_eq!(
        vec![3.0, 4.0],
        same.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn debug_assert_inner_accepts_a_plain_tensor() {
    // The dev-only audit must pass silently for a tensor already off the autodiff backend.
    let t = Tensor::<1>::from_floats([0.0], &Device::default());
    debug_assert_inner(&t);
}
