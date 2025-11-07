use burn::prelude::*;

// TODO: add accuracy metrics

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutput2<B: Backend> {
    /// The loss.
    pub loss: Tensor<B, 1>,
    // /// The pre-outputs.
    // pub pre_output: Tensor<B, 3>,
    //
    // /// The targets.
    // pub targets: Tensor<B, 3>,
    //
    // pub targets_mask: Tensor<B, 3>,
}
