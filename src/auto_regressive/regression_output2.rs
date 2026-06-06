use burn::prelude::*;

// TODO: add accuracy metrics

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutput2 {
    /// The loss.
    pub loss: Tensor<1>,
    // /// The pre-outputs.
    // pub pre_output: Tensor<3>,
    //
    // /// The targets.
    // pub targets: Tensor<3>,
    //
    // pub targets_mask: Tensor<3>,
}
