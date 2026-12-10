//! Runtime dtype selection and record persistence.
//!
//! [`Device::default`] picks the Dispatch backend from the enabled `backend-*` feature,
//! `BURN_DEVICE`, and Burn's priority list. [`configure_dtype`] installs `fp16` and `i32` when
//! `dev-f16` holds, leaving backend defaults intact otherwise.
//!
//! [`burn::store`] persists model and optimizer state in burnpack format. Disk records match
//! the module's dtype (`fp16` under `dev-f16`, `fp32` otherwise), so no recorder precision
//! setting exists.

use burn::prelude::*;

/// Host-side scalar type matching the device's default float dtype (`f16` under `dev-f16`,
/// `f32` otherwise).
///
/// Used when copying tensor values to the host via `to_vec` or `into_data`.
#[cfg(feature = "dev-f16")]
pub type FloatElement = burn::tensor::f16;
/// Host-side scalar type matching the device's default float dtype (`f16` under `dev-f16`,
/// `f32` otherwise).
#[cfg(not(feature = "dev-f16"))]
pub type FloatElement = f32;

/// Install `fp16` and `i32` as `device` defaults when `dev-f16` holds.
///
/// Call before creating any tensor on `device`. No-op when `dev-f16` is off.
pub fn configure_dtype(device: &mut Device) {
    #[cfg(feature = "dev-f16")]
    {
        use burn::tensor::{FloatDType, IntDType};
        device
            .configure((FloatDType::F16, IntDType::I32))
            .expect("Failed to configure fp16/i32 device defaults.");
    }
    #[cfg(not(feature = "dev-f16"))]
    {
        let _ = device;
    }
}

#[cfg(test)]
mod tests;
