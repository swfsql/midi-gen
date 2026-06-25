//! Runtime dtype selection + record format for the examples.
//!
//! With the Dispatch architecture the backend is chosen at runtime by the
//! [`Device`], so the examples just use [`Device::default`]: it resolves to the
//! enabled `backend-*` feature (each enables the matching `burn/<backend>`),
//! honouring the `BURN_DEVICE` env override and a built-in priority list when
//! several are compiled in. [`configure_dtype`] optionally installs a
//! non-default dtype (used by `dev-f16` to switch the device to fp16/i32) —
//! backend defaults are otherwise left untouched.
//!
//! The on-disk record format is [`RecorderTy`]. Its `PrecisionSettings` selects
//! the precision the recorder stores tensors at (fp32 by default; fp16 when
//! `dev-f16` is enabled). Tensors are cast on save/load as needed, independent
//! of the runtime dtype installed on the device.

use burn::prelude::*;
use burn::record::NamedMpkFileRecorder;

#[cfg(not(feature = "dev-f16"))]
pub use burn::record::FullPrecisionSettings as RecorderPrecision;
#[cfg(feature = "dev-f16")]
pub use burn::record::HalfPrecisionSettings as RecorderPrecision;

/// On-disk record format for model and optimizer state.
pub type RecorderTy = NamedMpkFileRecorder<RecorderPrecision>;

/// The host-side scalar type matching the device's default float dtype.
///
/// Used when reading tensor values back to the host (`to_vec`/`into_data`) so
/// the element type matches the runtime dtype — fp16 under `dev-f16`, fp32
/// otherwise.
#[cfg(feature = "dev-f16")]
pub type FloatElement = burn::tensor::f16;
/// The host-side scalar type matching the device's default float dtype.
#[cfg(not(feature = "dev-f16"))]
pub type FloatElement = f32;

/// When `dev-f16` is enabled, install fp16 (and i32) as the device defaults.
///
/// Must be called before any tensor is created on `device`. No-op when the
/// feature is off — the backend's own dtype defaults apply.
pub fn configure_dtype(device: &mut Device) {
    #[cfg(feature = "dev-f16")]
    {
        use burn::tensor::{FloatDType, IntDType};
        device
            .configure((FloatDType::F16, IntDType::I32))
            .expect("Failed to install fp16/i32 device defaults");
    }
    #[cfg(not(feature = "dev-f16"))]
    {
        let _ = device;
    }
}

/// Move a gradient-free tensor to the inner (non-autodiff) backend **iff** `is_autodiff`.
///
/// `.inner()` unwraps the autodiff wrapper device-side (no host sync) but **panics** when the
/// tensor is already off the autodiff backend, so the caller passes the topology it computed
/// **once** (e.g. `let is_ad = reconstructed.device().is_autodiff();`) rather than this
/// re-querying per tensor. Use at the single dual-topology boundary
/// ([`crate::auto_encoder::auto_encoder`]'s `regression_loss`, shared by autodiff training and
/// the plain-backend lane sweep). At statically-autodiff sites (the training loops) call
/// `.inner()` directly. This — together with direct `.inner()` — is what keeps all
/// gradient-free work (metrics, logged scalars, sanity checks) off the autodiff device; the
/// ONLY other legitimate grad-strip is SSM cache detachment between segments ([`super::cache`]).
#[inline]
pub fn strip_if<const D: usize>(t: Tensor<D>, is_autodiff: bool) -> Tensor<D> {
    if is_autodiff { t.inner() } else { t }
}

/// Debug-only audit (compiled out in release): assert a tensor is OFF the autodiff backend, so
/// a metric / log tensor that should have been stripped is caught in dev/CI. Drop it on the
/// first registration of each `Transaction` (which must be homogeneous — the Dispatch
/// transaction dispatches on the first tensor's kind and unwraps the rest as that kind).
#[inline]
pub fn debug_assert_inner<const D: usize>(t: &Tensor<D>) {
    debug_assert!(
        !t.device().is_autodiff(),
        "tensor expected on the inner (gradient-free) backend"
    );
}
