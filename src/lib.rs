use burn::tensor::DType;
pub mod auto_encoder;
pub mod auto_regression;
pub mod generation;
pub mod loss;
pub mod model;
pub mod statistics;
pub mod ticker_data;
pub mod utils;

pub use model::{AutoRegressive, AutoRegressiveConfig};

// pub use ticker_data::MidiTickerData;

pub type Precision = f32;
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
