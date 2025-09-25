use burn::prelude::*;
use burn::train::metric::AccuracyInput;
use burn::{
    // backend::NdArray,
    tensor::Transaction,
    train::metric::{Adaptor, ItemLazy, LossInput},
};

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutput2<B: Backend> {
    /// The loss.
    pub loss: Tensor<B, 1>,

    /// The pre-outputs.
    pub pre_output: Tensor<B, 3>,

    /// The targets.
    pub targets: Tensor<B, 3>,

    pub targets_mask: Tensor<B, 3>,
}

impl<B: Backend> Adaptor<LossInput<B>> for RegressionOutput2<B> {
    fn adapt(&self) -> LossInput<B> {
        LossInput::new(self.loss.clone())
    }
}

/*
 * #[cfg(feature = "ndarray")]
 * type MyBackend = burn::backend::NdArray<Precision, i32>;
 * #[cfg(feature = "wgpu")]
 * type MyBackend = burn::backend::Wgpu<Precision, i32>;
 * #[cfg(feature = "cuda")]
 * type MyBackend = burn::backend::Cuda<Precision, i32>;
 *
 *
 */

impl<B: Backend> ItemLazy for RegressionOutput2<B> {
    type ItemSync = RegressionOutput2<burn::backend::Cuda<f32, i32>>;

    fn sync(self) -> Self::ItemSync {
        let [output, loss, targets, targets_mask] = Transaction::default()
            .register(self.pre_output)
            .register(self.loss)
            .register(self.targets)
            .register(self.targets_mask)
            .execute()
            .try_into()
            .expect("Correct amount of tensor data");

        let device = &Default::default();

        RegressionOutput2 {
            pre_output: Tensor::from_data(output, device),
            loss: Tensor::from_data(loss, device),
            targets: Tensor::from_data(targets, device),
            targets_mask: Tensor::from_data(targets_mask, device),
        }
    }
}
