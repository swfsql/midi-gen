//! Optional `NaN`/`Inf` guards for debugging numerical issues.
//!
//! Both checks depend on the compile-time flags [`crate::DENY_NAN`] and [`crate::DENY_INF`].
//! When both flags are `false`, both functions return at once with zero runtime cost in
//! release builds.
//!
//! Each guard runs on a plain copy from `inner()` (see the Code rules of `CLAUDE.md`),
//! because ops on an autodiff tensor register graph steps.

use crate::{DENY_INF, DENY_NAN};
use burn::prelude::*;

/// Panic if `t` contains `NaN` when [`crate::DENY_NAN`] holds or `Inf` when [`crate::DENY_INF`]
/// holds. No-op when both flags are `false`.
pub fn sanity<const D: usize>(t: &Tensor<D>) {
    if !crate::DENY_NAN && !crate::DENY_INF {
        return;
    }

    let mut has_nan = false;
    let mut has_inf = false;
    let t = t.clone().inner();

    if DENY_NAN {
        has_nan = t.clone().is_nan().any().into_scalar::<bool>().to_bool();
        if has_nan {
            eprintln!("Tensor contains NaN.");
        }
    }
    if DENY_INF {
        has_inf = t.is_inf().any().into_scalar::<bool>().to_bool();
        if has_inf {
            eprintln!("Tensor contains Inf.");
        }
    }

    if has_nan || has_inf {
        panic!("Sanity check failed.");
    }
}

/// Panic if `t` contains `NaN` when [`crate::DENY_NAN`] holds. Ignores `Inf`.
pub fn sanity_nan<const D: usize>(t: &Tensor<D>) {
    let mut has_nan = false;

    if DENY_NAN {
        has_nan = t.clone().inner().is_nan().any().into_scalar::<bool>().to_bool();
        if has_nan {
            eprintln!("Tensor contains NaN.");
        }
    }

    if has_nan {
        panic!("Sanity check failed.");
    }
}
