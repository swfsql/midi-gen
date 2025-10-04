use burn::prelude::*;

#[derive(Clone, Debug, derive_new::new)]
pub struct Loss<B: Backend> {
    pub loss: Tensor<B, 1>,
    pub acc: f32,
    pub classes_loss: f32,
    pub classes_acc: f32,
    pub metrical_timing_loss: f32,
    pub metrical_timing_acc: f32,
    pub tempo_loss: f32,
    pub tempo_acc: f32,
    pub delta_loss: f32,
    pub delta_acc: f32,
    pub channels_loss: f32,
    pub channels_acc: f32,
    pub instrument_group_loss: f32,
    pub instrument_group_acc: f32,
    pub instrument_sub_index_loss: f32,
    pub instrument_sub_index_acc: f32,
    pub note_loss: f32,
    pub note_acc: f32,
    pub duration_loss: f32,
    pub duration_acc: f32,
    pub on_velocity_loss: f32,
    pub on_velocity_acc: f32,
    pub off_velocity_loss: f32,
    pub off_velocity_acc: f32,
    pub channel_effects_loss: f32,
    pub channel_effects_acc: f32,
    pub channel_aftertouch_loss: f32,
    pub channel_aftertouch_acc: f32,
    pub pitch_bend_loss: f32,
    pub pitch_bend_acc: f32,
    pub cc1_loss: f32,
    pub cc1_acc: f32,
    pub cc7_loss: f32,
    pub cc7_acc: f32,
    pub cc10_loss: f32,
    pub cc10_acc: f32,
    pub cc91_loss: f32,
    pub cc91_acc: f32,
    pub cc93_loss: f32,
    pub cc93_acc: f32,
}

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutput2<B: Backend> {
    /// The loss.
    pub loss: Loss<B>,

    /// The pre-outputs.
    pub pre_output: Tensor<B, 3>,

    /// The targets.
    pub targets: Tensor<B, 3>,

    pub targets_mask: Tensor<B, 3>,
}
