use burn::tensor::DType;
pub mod generation;
pub mod model;
pub mod statistics;
pub mod ticker_data;
pub mod train;
pub mod utils;
pub use model::{Model, ModelConfig};
pub use ticker_data::MidiTickerData;

pub type Precision = f32;
pub const PRECISION_D_TYPE: DType = DType::F32;
