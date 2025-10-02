use crate::model::regression_output2::{Loss, RegressionOutput2};
use crate::ticker_data::INPUT_PROJECTION;
use crate::ticker_data::stats::StatsConfig;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn_mamba::mamba2::{Mamba2Layer, Mamba2LayerConfig};
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockConfig};
use serde_json::error::Category;

pub const N_LAYER: usize = 12;
pub const D_MODEL: usize = 4;

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    pub in_proj: Linear<B>,
    pub layers: Vec<Mamba2Layer<B>>,
    // pub norm_f: RmsNorm<B>,
    pub pre_out_proj: Linear<B>,
}

#[derive(Config, Debug)]
pub struct ModelConfig {
    #[config(default = "INPUT_PROJECTION")]
    pub io_channels: usize,
    pub pre_output_config: PreOutputConfig,
    pub n_layer: usize,
    pub mamba_block: Mamba2BlockConfig,
}

impl ModelConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        let mut layers = Vec::with_capacity(self.n_layer);
        for _ in 0..self.n_layer {
            let block_config = self.mamba_block.clone();
            let layer = Mamba2LayerConfig::new(block_config).init(device);
            layers.push(layer);
        }
        let d_model = self.mamba_block.d_model;

        Model {
            in_proj: LinearConfig::new(self.io_channels, d_model)
                .with_bias(true)
                .init(device),
            layers,
            // norm_f: RmsNormConfig::new(d_model).init(device),
            pre_out_proj: LinearConfig::new(d_model, self.pre_output_config.pre_output_channels())
                .with_bias(true)
                .init(device),
        }
    }
}

#[derive(Config, Debug, PartialEq)]
pub struct PreOutputConfig {
    /// Gaussians for metrical timing.
    #[config(default = 2)]
    pub metrical_timing: usize,
    /// Gaussians for tempo.
    #[config(default = 2)]
    pub tempo: usize,
    /// Gaussians for delta.
    #[config(default = 12)]
    pub delta: usize,
    /// Gaussians for note key.
    #[config(default = 16)]
    pub note: usize,
    /// Gaussians for note velocity.
    #[config(default = 12)]
    pub duration: usize,
    /// Gaussians for note velocity.
    #[config(default = 3)]
    pub on_velocity: usize,
    /// Gaussians for note velocity.
    #[config(default = 3)]
    pub off_velocity: usize,
    /// Gaussians for channel effect channel_aftertouch.
    #[config(default = 3)]
    pub channel_aftertouch: usize,
    /// Gaussians for channel effect pitch_bend.
    #[config(default = 3)]
    pub pitch_bend: usize,
    /// Gaussians for channel effect cc1.
    #[config(default = 3)]
    pub cc1: usize,
    /// Gaussians for channel effect cc7.
    #[config(default = 3)]
    pub cc7: usize,
    /// Gaussians for channel effect cc10.
    #[config(default = 3)]
    pub cc10: usize,
    /// Gaussians for channel effect cc91.
    #[config(default = 3)]
    pub cc91: usize,
    /// Gaussians for channel effect cc93.
    #[config(default = 3)]
    pub cc93: usize,
}

impl PreOutputConfig {
    pub const fn bins_channels() -> usize {
        // overall classes
        3
        // channels
        + 16
        // instrument group
        + 17
        // instrument sub index
        + 8
        // channel effects
        + 7
    }

    pub const fn io_channels() -> usize {
        Self::bins_channels()
        // metrical timing, tempo, delta
        + 3
        // note key, duration, note-on velocity, note-off velocity
        + 4
        // channel effects
        + 7
    }
    pub fn pre_output_channels(&self) -> usize {
        self.pre_output_lengths().iter().sum()
    }

    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            3, // classes
            1, 1, 1,  // metrical_timing, tempo, delta
            16, // channels
            17, // instrument group
            8,  // instrument sub index
            1, 1, 1, 1, // note, duration, on-velocity, off-velocity
            7, // channel effects bins
            1, 1, 1, 1, 1, 1, 1, // channel effects
        ]
    }

    pub fn pre_output_lengths(&self) -> Vec<usize> {
        let calc = |value: usize| -> usize {
            if value == 1 {
                // 2
                unimplemented!("only a mixture of gaussians are allowed")
            } else {
                value * 3
            }
        };
        vec![
            // classes
            3,
            calc(self.metrical_timing),
            calc(self.tempo),
            calc(self.delta),
            // channels
            16,
            // instrument group
            17,
            // instrument sub index
            8,
            calc(self.note),
            calc(self.duration),
            calc(self.on_velocity),
            calc(self.off_velocity),
            // channel effects
            7,
            calc(self.channel_aftertouch),
            calc(self.pitch_bend),
            calc(self.cc1),
            calc(self.cc7),
            calc(self.cc10),
            calc(self.cc91),
            calc(self.cc93),
        ]
    }
}

impl<B: Backend> Model<B> {
    /// # Shapes
    ///   - Input [batch_size, sequence, io_channels]
    ///   - Output [batch_size, sequence, pre_output_channels]
    pub fn forward_with_caches(
        &self,
        x: Tensor<B, 3>,
        mut caches: Vec<Mamba2BlockCache<B>>,
        chunk_size: Option<usize>,
        pre_output_config: PreOutputConfig,
    ) -> (Tensor<B, 3>, Vec<Mamba2BlockCache<B>>) {
        let [batch_size, sequence, _io_channels] = x.dims();

        // panic!("batch_size: {batch_size}; sequence: {sequence}; d_model: {d_model}");
        //let _batch_size = batch_size;
        let _sequence = sequence;

        let mut x = self.in_proj.forward(x);

        let chunk_size = chunk_size.unwrap_or(256);
        // let chunk_size = chunk_size.unwrap_or(256);

        for (i, layer) in self.layers.iter().enumerate() {
            let (x_, cache_) = layer.forward_with_cache(x, caches[i].clone(), chunk_size);
            x = x_;
            caches[i] = cache_;
        }

        // x = self.norm_f.forward(x);

        let pre_output = self.pre_out_proj.forward(x);
        let pre_output_channels = pre_output_config.pre_output_channels();
        assert_eq!(
            [batch_size, sequence, pre_output_channels],
            pre_output.dims()
        );

        (pre_output, caches)

        // let mut x = self.proj.weight.val().unsqueeze().matmul(x.swap_dims(1, 2));
        // x = nn::Sigmoid::new().forward(x);

        // let x = x.swap_dims(1, 2);
        // assert_eq!([batch_size, sequence, 1], x.dims());

        // x
    }

    /// # Shapes
    ///   - Input x [INPUT_PROJECTION]
    ///   - Output [pre_output_channels]
    pub fn step(
        &self,
        x: Tensor<B, 1>,
        mut caches: Vec<Mamba2BlockCache<B>>,
        pre_output_config: PreOutputConfig,
    ) -> (Tensor<B, 1>, Vec<Mamba2BlockCache<B>>) {
        let [_d_model_1] = x.dims();
        let x = x.unsqueeze();
        debug_assert_eq!([1, INPUT_PROJECTION], x.dims());

        let mut x = self.in_proj.forward(x);

        for (i, layer) in self.layers.iter().enumerate() {
            let (x_, cache) = layer.step(x, caches[i].clone());
            x = x_;
            caches[i] = cache;
        }
        // x = self.norm_f.forward(x);
        // let x: Tensor<B, 1> = x.squeeze(0);

        let pre_output = self.pre_out_proj.forward(x);
        let pre_output_channels = pre_output_config.pre_output_channels();
        assert_eq!([1, pre_output_channels], pre_output.dims());

        let pre_output = pre_output.squeeze(0);

        (pre_output, caches)
    }
}

/// Computes log_probs.exp().sum().log() along the specified dimension.
/// Avoids overflow/underflow by subtracting max before exp and summing.
pub fn logsumexp_manual<B: Backend>(log_probs: Tensor<B, 3>, dim: usize) -> Tensor<B, 3> {
    let max_log_probs: Tensor<B, 3> = log_probs.clone().max_dim(dim);
    let stable_log_probs: Tensor<B, 3> = log_probs - max_log_probs.clone();
    stable_log_probs.exp().sum_dim(2) + max_log_probs
}

pub mod categorical {
    use super::*;

    /// Cross-entropy loss for classification (negative log-likelihood for multinomial).
    ///
    /// The `logits` gets normalized by this function. The `targets` must be already one-hot encoded.
    ///
    /// # Shapes
    ///   - logits [batch_size, sequence, classes]
    ///   - targets [batch_size, sequence, classes]
    ///   - loss_mask [batch_size, sequence, classes]
    ///   - output [1]
    pub fn nll_loss<B: Backend>(
        logits: Tensor<B, 3>,
        targets: Tensor<B, 3>,
        loss_mask: Tensor<B, 3>,
    ) -> Tensor<B, 1> {
        let [batch_size, sequence, classes] = logits.dims();
        assert_eq!([batch_size, sequence, classes], targets.dims());
        assert_eq!([batch_size, sequence, classes], loss_mask.dims());

        let logs_probabilities = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * logs_probabilities * loss_mask.clone()).sum_dim(2);
        assert_eq!([batch_size, sequence, 1], nll.dims());
        let nll = nll.sum() / (loss_mask.sum() + 1e-8);
        assert_eq!([1], nll.dims());

        nll
    }

    /// The baseline entropy (or expected nll) from a random guess given an analyzed model.
    pub fn rangom_guess_nll(neg_entropy: f32) -> f32 {
        neg_entropy
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// In the nll loss, this is when the prediction is -∞ for the classes other than the correct one,
    /// making the log_softmax result in 0.
    pub const fn best_nll() -> f32 {
        0.
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over an IID data.
    pub fn acc(nll: f32, neg_entropy: f32) -> f32 {
        let best = best_nll();
        let guess = rangom_guess_nll(neg_entropy);
        1. - (nll - best) / (guess - best)
    }
}

/// The minimum standard deviation allowed.
pub const MIN_STDDEV: f32 = 0.001;
pub mod mdn {
    use super::*;

    /// Minimum standard deviation allowed.

    /// Negative Log-Likelihood Loss for Gaussian Mixture.
    ///
    /// The `logits` gets normalized by this function.
    ///
    /// # Shapes
    ///   - inputs[0 * gaussian..1 * gaussian] as pi_logits [batch_size, sequence, gaussian]
    ///   - inputs[1 * gaussian..2 * gaussian] as mu [batch_size, sequence, gaussian]
    ///   - inputs[2 * gaussian..3 * gaussian] as logsigma [batch_size, sequence, gaussian]
    ///   - targets [batch_size, sequence, 1]
    ///   - loss_mask [batch_size, sequence, 1]
    ///   - output [1]
    pub fn nll_loss<B: Backend>(
        inputs: Tensor<B, 3>,
        targets: Tensor<B, 3>,
        loss_mask: Tensor<B, 3>,
    ) -> Tensor<B, 1> {
        let device = inputs.device();
        let [batch_size, sequence, gaussians_3] = inputs.dims();
        assert_eq!(gaussians_3 % 3, 0);
        let gaussian_1 = gaussians_3 / 3;
        let inputs = inputs.split_with_sizes(vec![gaussian_1, gaussian_1, gaussian_1], 2);
        let pi_logits: Tensor<B, 3> = inputs[0].clone();
        let mu: Tensor<B, 3> = inputs[1].clone();
        let logsigma: Tensor<B, 3> = inputs[2].clone();
        assert_eq!([batch_size, sequence, 1], targets.dims());

        // regularization
        let logsigma = logsigma.clamp_min(MIN_STDDEV.ln());

        // TODO: may add a cost to low variances as well:
        // logsigma.mean()
        // TODO: add cost to avoid mode collapse

        // log probabilities for mixture weights (stable softmax in log space)
        let log_pi = burn::tensor::activation::log_softmax(pi_logits, 2);

        // log Gaussian probabilities for each component
        let log_2pi: Tensor<B, 1> =
            Tensor::from_floats([2. * core::f32::consts::PI], &device).log();
        let log_2pi = log_2pi.unsqueeze_dims(&[0, 1]);
        let _2logsigma: Tensor<B, 3> = 2. * logsigma;
        let log_gauss = -0.5
            * (log_2pi + _2logsigma.clone() + ((targets - mu).powi_scalar(2) / _2logsigma.exp()));

        // log mixture probability using manual logsumexp
        let log_prob: Tensor<B, 3> = logsumexp_manual(log_pi + log_gauss, 2);
        assert_eq!([batch_size, sequence, 1], log_prob.dims());
        assert_eq!([batch_size, sequence, 1], loss_mask.dims());

        let log_prob = log_prob * loss_mask.clone();
        let nll = -log_prob.sum() / (loss_mask.sum() + 1e-8);
        nll
    }

    /// The baseline entropy (or expected nll) from a random guess given a single gaussian with (mu=0, sigma=1)
    /// over a z-score normalized IID target data.
    ///
    /// This results in 1.4189.
    pub fn rangom_guess_nll() -> f32 {
        use core::f32::consts;
        const SIGMA: f32 = 1.0;
        0.5 * f32::ln(2. * consts::PI * consts::E * SIGMA * SIGMA)
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// For SIGMA=0.001, this results in -5.9888.
    pub fn best_nll() -> f32 {
        use core::f32::consts;
        const SIGMA: f32 = MIN_STDDEV;
        let log_probability = -0.5 * (f32::ln(2. * consts::PI) + 2. * f32::ln(SIGMA));
        -log_probability
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over an IID z-score normalized data.
    pub fn acc(nll: f32) -> f32 {
        let best = best_nll();
        let guess = rangom_guess_nll();
        1. - (nll - best) / (guess - best)
    }
}

impl<B: Backend> Model<B> {
    /// # Shapes
    ///   - inputs [batch_size, sequence, io_channels]
    ///   - loss_mask [batch_size, sequence, io_channels]
    pub fn forward_regression(
        &self,
        inputs: Tensor<B, 3>,
        caches: Vec<Mamba2BlockCache<B>>,
        pre_output_config: PreOutputConfig,
        loss_mask: Tensor<B, 3>,
        stats: &StatsConfig,
        chunk_size: Option<usize>,
    ) -> (RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>) {
        // let device = self.pre_out_proj.weight.device();
        let [batch, sequence, _io_channels] = inputs.dims();
        // let [_io_channels, _d_model] = self.in_proj.weight.dims();

        assert!(sequence > 0);
        let sequence_narrow = sequence - 1;
        let inputs_narrow = inputs.clone().narrow(1, 0, sequence_narrow);
        let targets_narrow = inputs.clone().narrow(1, 1, sequence_narrow);
        let loss_mask_narrow = loss_mask.clone().narrow(1, 1, sequence_narrow);
        drop(inputs);
        drop(loss_mask);

        let pre_output_channels = pre_output_config.pre_output_channels();
        let (pre_output, caches) =
            self.forward_with_caches(inputs_narrow, caches, chunk_size, pre_output_config.clone());
        assert_eq!(
            [batch, sequence_narrow, pre_output_channels],
            pre_output.dims()
        );

        // pre-outputs
        let pre_output_vec = pre_output
            .clone()
            .split_with_sizes(pre_output_config.pre_output_lengths(), 2);
        let classes = pre_output_vec[0].clone();
        let metrical_timing = pre_output_vec[1].clone();
        let tempo = pre_output_vec[2].clone();
        let delta = pre_output_vec[3].clone();
        let channels = pre_output_vec[4].clone();
        let instrument_group = pre_output_vec[5].clone();
        let instrument_sub_index = pre_output_vec[6].clone();
        let note = pre_output_vec[7].clone();
        let duration = pre_output_vec[8].clone();
        let on_velocity = pre_output_vec[9].clone();
        let off_velocity = pre_output_vec[10].clone();
        let channel_effects = pre_output_vec[11].clone();
        let channel_aftertouch = pre_output_vec[12].clone();
        let pitch_bend = pre_output_vec[13].clone();
        let cc1 = pre_output_vec[14].clone();
        let cc7 = pre_output_vec[15].clone();
        let cc10 = pre_output_vec[16].clone();
        let cc91 = pre_output_vec[17].clone();
        let cc93 = pre_output_vec[18].clone();

        // targets
        let target_vec = targets_narrow
            .clone()
            .split_with_sizes(pre_output_config.io_lengths(), 2);
        let t_classes = target_vec[0].clone();
        let t_metrical_timing = target_vec[1].clone();
        let t_tempo = target_vec[2].clone();
        let t_delta = target_vec[3].clone();
        let t_channels = target_vec[4].clone();
        let t_instrument_group = target_vec[5].clone();
        let t_instrument_sub_index = target_vec[6].clone();
        let t_note = target_vec[7].clone();
        let t_duration = target_vec[8].clone();
        let t_on_velocity = target_vec[9].clone();
        let t_off_velocity = target_vec[10].clone();
        let t_channel_effects = target_vec[11].clone();
        let t_channel_aftertouch = target_vec[12].clone();
        let t_pitch_bend = target_vec[13].clone();
        let t_cc1 = target_vec[14].clone();
        let t_cc7 = target_vec[15].clone();
        let t_cc10 = target_vec[16].clone();
        let t_cc91 = target_vec[17].clone();
        let t_cc93 = target_vec[18].clone();

        // loss masks
        let loss_mask_vec = loss_mask_narrow
            .clone()
            .split_with_sizes(pre_output_config.io_lengths(), 2);
        let lm_classes = loss_mask_vec[0].clone();
        let lm_metrical_timing = loss_mask_vec[1].clone();
        let lm_tempo = loss_mask_vec[2].clone();
        let lm_delta = loss_mask_vec[3].clone();
        let lm_channels = loss_mask_vec[4].clone();
        let lm_instrument_group = loss_mask_vec[5].clone();
        let lm_instrument_sub_index = loss_mask_vec[6].clone();
        let lm_note = loss_mask_vec[7].clone();
        let lm_duration = loss_mask_vec[8].clone();
        let lm_on_velocity = loss_mask_vec[9].clone();
        let lm_off_velocity = loss_mask_vec[10].clone();
        let lm_channel_effects = loss_mask_vec[11].clone();
        let lm_channel_aftertouch = loss_mask_vec[12].clone();
        let lm_pitch_bend = loss_mask_vec[13].clone();
        let lm_cc1 = loss_mask_vec[14].clone();
        let lm_cc7 = loss_mask_vec[15].clone();
        let lm_cc10 = loss_mask_vec[16].clone();
        let lm_cc91 = loss_mask_vec[17].clone();
        let lm_cc93 = loss_mask_vec[18].clone();

        // nll losses
        let l_classes = categorical::nll_loss(classes, t_classes, lm_classes);
        let l_metrical_timing =
            mdn::nll_loss(metrical_timing, t_metrical_timing, lm_metrical_timing);
        let l_tempo = mdn::nll_loss(tempo, t_tempo, lm_tempo);
        let l_delta = mdn::nll_loss(delta, t_delta, lm_delta);
        let l_channels = categorical::nll_loss(channels, t_channels, lm_channels);
        let l_instrument_group =
            categorical::nll_loss(instrument_group, t_instrument_group, lm_instrument_group);
        let l_instrument_sub_index = categorical::nll_loss(
            instrument_sub_index,
            t_instrument_sub_index,
            lm_instrument_sub_index,
        );
        let l_note = mdn::nll_loss(note, t_note, lm_note);
        let l_duration = mdn::nll_loss(duration, t_duration, lm_duration);
        let l_on_velocity = mdn::nll_loss(on_velocity, t_on_velocity, lm_on_velocity);
        let l_off_velocity = mdn::nll_loss(off_velocity, t_off_velocity, lm_off_velocity);
        let l_channel_effects =
            categorical::nll_loss(channel_effects, t_channel_effects, lm_channel_effects);
        let l_channel_aftertouch = mdn::nll_loss(
            channel_aftertouch,
            t_channel_aftertouch,
            lm_channel_aftertouch,
        );
        let l_pitch_bend = mdn::nll_loss(pitch_bend, t_pitch_bend, lm_pitch_bend);
        let l_cc1 = mdn::nll_loss(cc1, t_cc1, lm_cc1);
        let l_cc7 = mdn::nll_loss(cc7, t_cc7, lm_cc7);
        let l_cc10 = mdn::nll_loss(cc10, t_cc10, lm_cc10);
        let l_cc91 = mdn::nll_loss(cc91, t_cc91, lm_cc91);
        let l_cc93 = mdn::nll_loss(cc93, t_cc93, lm_cc93);

        // TODO: manipulate the loss?
        // - bump l_classes loss for end of track events
        // - properly separate the losses for better logging

        // pseudo-accuracy for classification
        let lf32_classes = l_classes.clone().detach().into_scalar().to_f32();
        let lf32_metrical_timing = l_metrical_timing.clone().detach().into_scalar().to_f32();
        let lf32_tempo = l_tempo.clone().detach().into_scalar().to_f32();
        let lf32_delta = l_delta.clone().detach().into_scalar().to_f32();
        let lf32_channels = l_channels.clone().detach().into_scalar().to_f32();
        let lf32_instrument_group = l_instrument_group.clone().detach().into_scalar().to_f32();
        let lf32_instrument_sub_index = l_instrument_sub_index
            .clone()
            .detach()
            .into_scalar()
            .to_f32();
        let lf32_note = l_note.clone().detach().into_scalar().to_f32();
        let lf32_duration = l_duration.clone().detach().into_scalar().to_f32();
        let lf32_on_velocity = l_on_velocity.clone().detach().into_scalar().to_f32();
        let lf32_off_velocity = l_off_velocity.clone().detach().into_scalar().to_f32();
        let lf32_channel_effects = l_channel_effects.clone().detach().into_scalar().to_f32();
        let lf32_channel_aftertouch = l_channel_aftertouch.clone().detach().into_scalar().to_f32();
        let lf32_pitch_bend = l_pitch_bend.clone().detach().into_scalar().to_f32();
        let lf32_cc1 = l_cc1.clone().detach().into_scalar().to_f32();
        let lf32_cc7 = l_cc7.clone().detach().into_scalar().to_f32();
        let lf32_cc10 = l_cc10.clone().detach().into_scalar().to_f32();
        let lf32_cc91 = l_cc91.clone().detach().into_scalar().to_f32();
        let lf32_cc93 = l_cc93.clone().detach().into_scalar().to_f32();
        //
        let acc_classes = categorical::acc(lf32_classes, stats.classes);
        let acc_metrical_timing = mdn::acc(lf32_metrical_timing);
        let acc_tempo = mdn::acc(lf32_tempo);
        let acc_delta = mdn::acc(lf32_delta);
        let acc_channels = categorical::acc(lf32_channels, stats.channels);
        let acc_instrument_group = categorical::acc(
            l_instrument_group.clone().detach().into_scalar().to_f32(),
            stats.instrument_group,
        );
        let acc_instrument_sub_index =
            categorical::acc(lf32_instrument_group, stats.instrument_sub_index);
        let acc_note = mdn::acc(lf32_note);
        let acc_duration = mdn::acc(lf32_duration);
        let acc_on_velocity = mdn::acc(lf32_on_velocity);
        let acc_off_velocity = mdn::acc(lf32_off_velocity);
        let acc_channel_effects = mdn::acc(lf32_instrument_sub_index);
        let acc_channel_aftertouch = mdn::acc(lf32_channel_aftertouch);
        let acc_pitch_bend = mdn::acc(lf32_pitch_bend);
        let acc_cc1 = mdn::acc(lf32_cc1);
        let acc_cc7 = mdn::acc(lf32_cc7);
        let acc_cc10 = mdn::acc(lf32_cc10);
        let acc_cc91 = mdn::acc(lf32_cc91);
        let acc_cc93 = mdn::acc(lf32_cc93);

        let loss: Tensor<B, 1> = l_classes
            + l_metrical_timing
            + l_tempo
            + l_delta
            + l_channels
            + l_instrument_group
            + l_instrument_sub_index
            + l_note
            + l_duration
            + l_on_velocity
            + l_off_velocity
            + l_channel_effects
            + l_channel_aftertouch
            + l_pitch_bend
            + l_cc1
            + l_cc7
            + l_cc10
            + l_cc91
            + l_cc93;

        (
            RegressionOutput2::new(
                Loss {
                    loss,
                    classes_loss: lf32_classes,
                    classes_acc: acc_classes,
                    metrical_timing_loss: lf32_metrical_timing,
                    metrical_timing_acc: acc_metrical_timing,
                    tempo_loss: lf32_tempo,
                    tempo_acc: acc_tempo,
                    delta_loss: lf32_delta,
                    delta_acc: acc_delta,
                    channels_loss: lf32_channels,
                    channels_acc: acc_channels,
                    instrument_group_loss: lf32_instrument_group,
                    instrument_group_acc: acc_instrument_group,
                    instrument_sub_index_loss: lf32_instrument_sub_index,
                    instrument_sub_index_acc: acc_instrument_sub_index,
                    note_loss: lf32_note,
                    note_acc: acc_note,
                    duration_loss: lf32_duration,
                    duration_acc: acc_duration,
                    on_velocity_loss: lf32_on_velocity,
                    on_velocity_acc: acc_on_velocity,
                    off_velocity_loss: lf32_off_velocity,
                    off_velocity_acc: acc_off_velocity,
                    channel_aftertouch_loss: lf32_channel_aftertouch,
                    channel_aftertouch_acc: acc_channel_aftertouch,
                    pitch_bend_loss: lf32_pitch_bend,
                    pitch_bend_acc: acc_pitch_bend,
                    cc1_loss: lf32_cc1,
                    cc1_acc: acc_cc1,
                    cc7_loss: lf32_cc7,
                    cc7_acc: acc_cc7,
                    cc10_loss: lf32_cc10,
                    cc10_acc: acc_cc10,
                    cc91_loss: lf32_cc91,
                    cc91_acc: acc_cc91,
                    cc93_loss: lf32_cc93,
                    cc93_acc: acc_cc93,
                    channel_effects_loss: lf32_channel_effects,
                    channel_effects_acc: acc_channel_effects,
                },
                pre_output,
                targets_narrow,
                loss_mask_narrow,
            ),
            caches,
        )
    }
}

// impl<B: AutodiffBackend>
//     TrainStep<MidiFileBatch<B>, (RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>)> for Model<B>
// {
//     fn step(
//         &self,
//         midi_batch: MidiFileBatch<B>,
//     ) -> TrainOutput<(RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>)> {
//         let caches = midi_batch.caches.unwrap();
//         let (regression_output, caches) = self.forward_regression(
//             midi_batch.inputs,
//             caches,
//             midi_batch.pre_output_config,
//             midi_batch.loss_mask,
//             None,
//         );
//         TrainOutput::new(
//             self,
//             regression_output.loss.loss.backward(),
//             (regression_output, caches),
//         )
//     }
// }

// impl<B: Backend> ValidStep<MidiFileBatch<B>, (RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>)>
//     for Model<B>
// {
//     fn step(
//         &self,
//         midi_batch: MidiFileBatch<B>,
//     ) -> (RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>) {
//         let caches = midi_batch.caches.unwrap();
//         let (regression_output, caches) = self.forward_regression(
//             midi_batch.inputs,
//             caches,
//             midi_batch.pre_output_config,
//             midi_batch.loss_mask,
//             None,
//         );
//         (regression_output, caches)
//     }
// }
