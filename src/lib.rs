// #![allow(warnings)]

use burn::tensor::DType;
pub mod auto_encoder;
pub mod auto_regressive;
pub mod cli;
pub mod loss;
pub mod sampling;
pub mod utils;

// pub const DENY_INF: bool = true;
// pub const DENY_NAN: bool = true;
pub const DENY_INF: bool = false;
pub const DENY_NAN: bool = false;

pub type Precision = f32;
// pub type Precision = half::f16;

pub const PRECISION_D_TYPE: DType = DType::F32;
// pub const PRECISION_D_TYPE: DType = DType::F16;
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
