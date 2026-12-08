// #![allow(warnings)]

//! midi-gen: a Mamba-3 autoregressor that generates MIDI songs, one tick at a time, for the
//! 16 lanes at once.
//!
//! The crate root holds [`Error`] and its [`Result`] alias, the working float type
//! ([`Precision`], [`PRECISION_D_TYPE`]: f32, or f16 under `dev-f16`), and the flags of the
//! finite guards ([`DENY_NAN`], [`DENY_INF`]). The guards themselves are in
//! [`utils::sanity`]. The header of [`auto_regressive`] gives the pipeline.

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

#[cfg(feature = "dev-f16")]
pub type Precision = half::f16;
#[cfg(not(feature = "dev-f16"))]
pub type Precision = f32;

#[cfg(feature = "dev-f16")]
pub const PRECISION_D_TYPE: DType = DType::F16;
#[cfg(not(feature = "dev-f16"))]
pub const PRECISION_D_TYPE: DType = DType::F32;

pub type Result<E> = core::result::Result<E, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    ParseError(#[from] std::string::ParseError),
    #[error(transparent)]
    IoError(#[from] std::io::Error),
    #[error(transparent)]
    SmfError(#[from] midly::Error),
    #[error(transparent)]
    Sf2Error(#[from] soundfont::Error),
    #[error(transparent)]
    GlobError(#[from] glob::GlobError),
    #[error(transparent)]
    PatternError(#[from] glob::PatternError),
    #[error(transparent)]
    JoinError(#[from] tokio::task::JoinError),
}

/// When `true`, [`utils::sanity`] panics if it observes a `NaN`.
///
/// Compiled-in guard (off by default) for debugging numerical issues; leaving
/// it `false` removes the check entirely.
#[cfg(feature = "check-nan")]
pub const DENY_NAN: bool = true;
#[cfg(not(feature = "check-nan"))]
pub const DENY_NAN: bool = false;

/// When `true`, [`utils::sanity`] panics if it observes an `Inf`.
///
/// Compiled-in guard (off by default), companion to [`DENY_NAN`].
#[cfg(feature = "check-inf")]
pub const DENY_INF: bool = true;
#[cfg(not(feature = "check-inf"))]
pub const DENY_INF: bool = false;
