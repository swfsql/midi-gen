//! Experiment configuration for [`SliceAr`](midi_gen::slice_ar::model::SliceAr): model config
//! (`ar-model_config.json`) and training config (`ar-training_config.json`).
//!
//! `slice()` is the source of truth for the beat-relative slice layout. At launch, `ar_launch`
//! copies it into the model config so the two cannot drift apart.
//! Every [`Mamba3Config`] field is set explicitly so upstream defaults do not change a run.

use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::burn_stack::utils::{CosineAnnealingLr, Lr};
use burn_mamba::prelude::*;
use midi_gen::slice_ar::model::SliceArConfig;
use midi_gen::slice_ar::train::TrainingConfig;
use midi_gen::song::slice::SliceConfig;
use midi_gen::train_harness::RunConfig;

/// AdamW optimizer with cautious weight decay and global norm clipping.
pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_weight_decay(0.1)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// Mamba-3 temporal block with every upstream field set explicitly.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(384) // d_model: residual stream width of the temporal stack
        // Power-of-two state rank to avoid cubecl memory-page jumps.
        .with_state_rank(128)
        // d_inner = expand * d_model = 384 (no expansion inside the block).
        .with_expand(1)
        // nheads = 384 / 32 = 12 heads.
        .with_per_head_dim(32)
        // One B/C group shared across all 12 heads.
        .with_ngroups(1)
        // MIMO rank 4 parallel B/C channels per head.
        .with_mimo_rank(4)
        // One micro-step per slice (standard Mamba-3).
        .with_micro_steps(1)
        // Lag-1 trapezoidal tap rule.
        .with_tap_pattern(TapPattern::HorizontalCarryOver)
        // Projected input-dependent decay (standard Mamba-3).
        .with_gain(Gain::Projected)
        // Unused with Gain::Projected.
        .with_kalman_kappa_init(1e-2)
        // No tropical max-plus register.
        .with_tropical(Tropical::None)
        // Every layer runs once with its own parameters.
        .with_untied(Vec::new())
        // Floor on negative A so no head turns into a pure integrator.
        .with_a_floor(1e-4)
        // Log-uniform initial step-size range across heads.
        .with_dt_min(1e-3)
        .with_dt_max(0.1)
        // Lower bound on initial step size draws.
        .with_dt_init_floor(1e-4)
        // Runtime clamp on softplus(dt).
        .with_dt_limit((0.0, 10.0))
        // Projection biases for in_proj, out_proj, and per-layer MLP.
        .with_has_proj_bias(true)
        // Rotate all B/C state pairs with complex state transitions.
        .with_rotation_fraction(1.0)
        // Per-head gated RMSNorm before out_proj.
        .with_has_outproj_norm(true)
        // Complex2D data-dependent state rotation.
        .with_rotation(RotationKind::Complex2D)
        // Full turn per unit dt so half turns stay inside the active tanh range.
        .with_rotation_range(2.0)
        // SISO specialization flags (inactive at mimo_rank 4).
        .with_siso_specialization(true)
        .with_siso_specialization_decode(true)
}

/// Beat-relative slice parsing and layout configuration.
pub fn slice() -> SliceConfig {
    SliceConfig::new()
        .with_ppq(24)
        .with_max_events_per_slice(12)
}

/// Default production [`SliceArConfig`] sized for an RTX 2060 (<= 4.6 GB VRAM).
pub fn model_config() -> SliceArConfig {
    SliceArConfig::new(10, block_config())
        // Serial recalculated SingleSsd scan keeps training VRAM low.
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated)
                .with_chunk_len(Some(64))
                .with_pathway(Pathway::SingleSsd),
        )
        .with_slice_layout(&slice())
        // Inner width for event embeddings, bidirectional slice encoder, and causal decoder.
        .with_d_inner(256)
        .with_n_enc_layers(2)
        .with_n_dec_layers(2)
        .with_inner_n_heads(4)
        .with_inner_mlp_dim(512)
        // Deterministic causal musical context fed into both slice encoder and decoder.
        .with_active_harmony(true)
        .with_active_voices(true)
        .with_beat_phase(true)
        // Four learnable start latents for seedless song generation.
        .with_start_latents(4)
        // SwiGLU feed-forward sub-block in each Mamba-3 layer.
        .with_mlp_dim(Some(768))
        // Four-stream Multi-Gate Residuals across temporal depth.
        .with_multi_gate_streams(4)
        // Residual dropout across inner Transformer blocks and temporal stack boundaries.
        .with_dropout(0.1)
        // Four popularity/style tiers (0=S, 1=A, 2=B, 3=C) plus unconditioned index 0.
        .with_num_style_tiers(4)
        // No virtual layer tying by default.
        .with_n_virtual_layers(None)
        .with_untied(Vec::new())
}

/// Default production [`TrainingConfig`] for full-song training with validation and augmentation.
pub fn training_config() -> TrainingConfig {
    let lr = Lr::CosineAnnealing(
        CosineAnnealingLr::new(100_000)
            .with_max_lr(3e-4)
            .with_min_lr(3e-5)
            .with_warmup_training_steps(200),
    );

    TrainingConfig::new(slice(), adam_w())
        .with_run(
            RunConfig::new()
                .with_num_epochs(500)
                .with_batch_size(2)
                .with_lr(lr)
                .with_randomize_seed(true)
                .with_checkpoint_secs(1200)
                .with_max_runtime_secs(Some(7200))
                .with_sample_song_file(Some("runescape-garden.mid".into())),
        )
        .with_max_window_slices(512)
        .with_max_windows_per_song(None)
        .with_sample_seed_slices(32)
        .with_sample_max_slices(128)
        .with_sample_temperature(1.0)
        .with_sample_top_p(0.95)
        .with_sample_teacher_forced(true)
        .with_vram_cleanup_every(8)
        .with_transpose_semitones(5)
        .with_permute_voices(false)
        .with_style_dropout(0.15)
        .with_max_steps(None)
        .with_sample_long_slices(512)
        .with_eval_val_at_checkpoints(true)
        .with_length_buckets(Vec::new())
        .with_batch_slices(0)
}
