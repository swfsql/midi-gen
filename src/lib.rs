// #![allow(warnings)]

use burn::tensor::DType;
pub mod auto_encoder;
pub mod auto_regressive;
pub mod cli;
pub mod loss;
pub mod sampling;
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

pub const MIDI_FILES_PATTERN: &'static str = "/shared/data/runescape/*.mid";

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

/// When `true`, [`modules::sanity`] panics if it observes a `NaN`.
///
/// Compiled-in guard (off by default) for debugging numerical issues; leaving
/// it `false` removes the check entirely.
#[cfg(feature = "check-nan")]
pub const DENY_NAN: bool = true;
#[cfg(not(feature = "check-nan"))]
pub const DENY_NAN: bool = false;

/// When `true`, [`modules::sanity`] panics if it observes an `Inf`.
///
/// Compiled-in guard (off by default), companion to [`DENY_NAN`].
#[cfg(feature = "check-inf")]
pub const DENY_INF: bool = true;
#[cfg(not(feature = "check-inf"))]
pub const DENY_INF: bool = false;
