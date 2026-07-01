//! Tests for `crate::loss`.

/// Characterization of the **current burn behavior** around an Int/Bool → Float cast and the
/// autodiff backend (see the "Autodiff device discipline" section of `CLAUDE.md`). These tests
/// **all pass** and intentionally pin today's behavior — they are NOT failing/red TODOs.
///
/// What they pin:
/// - **Bug (still live):** `argmax(..).float()` / `bool.float()` on a tensor *derived from* an
///   autodiff source **re-promotes** the result back onto the autodiff backend, even though the
///   Int/Bool intermediate reports `is_autodiff() == false` (it silently inherits a
///   `checkpointing` marker). See `*_relifts_to_autodiff`.
/// - **Mitigation:** the current burn's `.inner()` clears that marker, so stripping with
///   `.inner()` BEFORE the cast keeps the result plain. See `*_inner`.
/// - **Control:** a plain-origin tensor (never autodiff) never re-promotes.
///
/// If burn fixes the cast, the `*_relifts_to_autodiff` tests go red — at which point flip their
/// final assertion to `!is_autodiff()` (the desired invariant) and drop this note.
mod autodiff_implicit_recast {
    use burn::prelude::*;

    fn ad_device() -> Device {
        Device::default().autodiff()
    }

    fn sample(device: &Device) -> Tensor<2> {
        Tensor::<2>::from_floats([[0.0f32, 1.0], [2.0, 0.5]], device)
    }

    #[test]
    fn int_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff()); // ok (plain — Int drops the autodiff kind)
        let x_idx = x_idx.float(); // int->float
        // BUG: re-promoted to autodiff via the inherited `checkpointing` marker.
        assert!(x_idx.device().is_autodiff(), "expected int->float to re-promote (current burn bug)");
    }

    #[test]
    fn int_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn bool_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff()); // ok (plain — Bool drops the autodiff kind)
        let x_mask = x_mask.float(); // bool->float
        // BUG: re-promoted to autodiff via the inherited `checkpointing` marker.
        assert!(x_mask.device().is_autodiff(), "expected bool->float to re-promote (current burn bug)");
    }

    #[test]
    fn bool_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff()); // ok (plain)
        let x_mask = x_mask.float(); // bool->float
        assert!(!x_mask.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn plain_origin_does_not_lift() {
        let x = sample(&Device::default()); // (plain)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int (plain)
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
    }
}
