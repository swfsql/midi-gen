//! midi-gen: a Mamba-3 autoregressor that generates MIDI songs, one tick at a time, for the
//! 16 lanes at once.
//!
//! The crate root holds [`Error`] and its [`Result`] alias, the working float type
//! ([`Precision`], [`PRECISION_D_TYPE`]: f32, or f16 under `dev-f16`), and the flags of the
//! finite guards ([`DENY_NAN`], [`DENY_INF`]). The guards themselves are in
//! [`utils::sanity`]. The header of [`auto_regressive`] gives the pipeline.

#![warn(missing_docs)]

use burn::tensor::DType;
pub mod auto_regressive;
pub mod cli;
pub mod loss;
pub mod sampling;
pub mod song;
pub mod train_harness;
pub mod utils;

#[cfg(test)]
mod integration;

/// The host scalar type of the working float: `half::f16`, because `dev-f16` is on.
#[cfg(feature = "dev-f16")]
pub type Precision = half::f16;
/// The host scalar type of the working float: `f32`. Under `dev-f16`, it is `half::f16`.
#[cfg(not(feature = "dev-f16"))]
pub type Precision = f32;

/// The tensor dtype of the working float: `F16`, because `dev-f16` is on.
#[cfg(feature = "dev-f16")]
pub const PRECISION_D_TYPE: DType = DType::F16;
/// The tensor dtype of the working float: `F32`. Under `dev-f16`, it is `F16`.
#[cfg(not(feature = "dev-f16"))]
pub const PRECISION_D_TYPE: DType = DType::F32;

/// The result type of this crate, with [`Error`] as its error.
pub type Result<E> = core::result::Result<E, Error>;

/// The errors of this crate. Each variant wraps the error of one dependency, as it is.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A string parse error.
    #[error(transparent)]
    ParseError(#[from] std::string::ParseError),
    /// A file or I/O error.
    #[error(transparent)]
    IoError(#[from] std::io::Error),
    /// A MIDI file error of `midly`.
    #[error(transparent)]
    SmfError(#[from] midly::Error),
    /// A SoundFont error of `soundfont`.
    #[error(transparent)]
    Sf2Error(#[from] soundfont::Error),
    /// An error of `glob` on a path that a pattern matched.
    #[error(transparent)]
    GlobError(#[from] glob::GlobError),
    /// An invalid `glob` pattern.
    #[error(transparent)]
    PatternError(#[from] glob::PatternError),
    /// A failed join of a `tokio` task.
    #[error(transparent)]
    JoinError(#[from] tokio::task::JoinError),
}

/// When `true`, [`utils::sanity`] panics if it finds a `NaN`.
///
/// A compile-time guard for the debug of numerical problems. The `check-nan` feature sets it
/// to `true`. Without the feature, it is `false`, and that removes the check entirely.
#[cfg(feature = "check-nan")]
pub const DENY_NAN: bool = true;
/// When `true`, [`utils::sanity`] panics if it finds a `NaN`.
///
/// A compile-time guard for the debug of numerical problems. The `check-nan` feature sets it
/// to `true`. Without the feature, it is `false`, and that removes the check entirely.
#[cfg(not(feature = "check-nan"))]
pub const DENY_NAN: bool = false;

/// When `true`, [`utils::sanity`] panics if it finds an `Inf`.
///
/// A compile-time guard, the companion of [`DENY_NAN`]. The `check-inf` feature sets it to
/// `true`. Without the feature, it is `false`.
#[cfg(feature = "check-inf")]
pub const DENY_INF: bool = true;
/// When `true`, [`utils::sanity`] panics if it finds an `Inf`.
///
/// A compile-time guard, the companion of [`DENY_NAN`]. The `check-inf` feature sets it to
/// `true`. Without the feature, it is `false`.
#[cfg(not(feature = "check-inf"))]
pub const DENY_INF: bool = false;
