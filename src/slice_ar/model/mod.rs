//! The **slice autoregressor** ([`SliceAr`]): a bidirectional intra-slice encoder, a Mamba-3
//! temporal stack, and a causal intra-slice event decoder.
//!
//! ```text
//! slice m  ──[EventEmbed + Bidirectional Transformer]──► s_m ∈ R^{d_model}
//! [Start latents | s_0 … s_{M-2}] ──[Mamba-3 Layers]──► h_0 … h_{M-1} ∈ R^{d_model}
//! h_m ──► P(Δt_m) ──► [ctx_m, e_{m,0} … e_{m,K-1}] ──[Causal Transformer]──► u_{m,0..=K}
//! u_{m,j} ──► P(kind) · P(payload | kind)
//! ```
//!
//! - The encoder reads all events of one slice non-causally, plus its delta time and an optional
//!   deterministic 128-pitch active-harmony vector.
//! - The temporal stack comes from `burn-mamba` (`Layers<Mamba3>`), keeping `O(1)` recurrent
//!   state for arbitrary song duration.
//! - The decoder emits the events of the next slice autoregressively in canonical order, with
//!   factored conditional payload heads and an exact unweighted NLL loss ([`loss::slice_loss`]).

pub mod attention;
pub mod batch;
pub mod loss;

use crate::song::instruments::{
    MELODIC_GROUPS, NUM_DRUM_KEYS, NUM_DRUM_KITS, NUM_MELODIC_GROUPS, NUM_MELODIC_INSTRUMENTS,
};
use crate::song::slice::{
    BEAT_PHASE_DIM, CTX_BEAT_OFFSET, CTX_HARMONY_OFFSET, CTX_INSTR_OFFSET, DELTA_BINS,
    DURATION_BINS, EVENT_KIND_BINS, Event, EventKind, INSTRUMENT_CONTEXT_DIM, OCTAVE_BINS,
    PITCH_BINS, PITCH_CLASS_BINS, SLICE_CONTEXT_DIM, SliceConfig, TEMPO_BINS,
};
use crate::utils::sanity::sanity as san;
use attention::{TransformerBlock, TransformerBlockConfig};
use batch::SliceBatch;
use burn::module::{Initializer, Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;
use loss::{SliceLogits, SliceLossOutput, slice_loss};

/// Standard small-std normal initializer for summed embeddings and learned tokens.
fn emb_init() -> Initializer {
    Initializer::Normal {
        mean: 0.0,
        std: 0.02,
    }
}

/// Configuration for [`SliceAr`].
#[derive(Config, Debug)]
pub struct SliceArConfig {
    /// Number of [`Mamba3`] layers in the temporal stack.
    pub n_layer: usize,
    /// Configuration of each [`Mamba3`] block.
    pub mamba_block: Mamba3Config,
    /// Scan options of the chunked Mamba-3 forward pass.
    #[config(default = "Mamba3ScanOptions::new(SsdPath::SerialRecalculated)")]
    pub scan_options: Mamba3ScanOptions,
    /// Feature width of [`EventEmbed`], the slice encoder, and the slice decoder.
    #[config(default = 256)]
    pub d_inner: usize,
    /// Number of bidirectional Transformer blocks in the slice encoder.
    #[config(default = 2)]
    pub n_enc_layers: usize,
    /// Number of causal Transformer blocks in the slice decoder.
    #[config(default = 2)]
    pub n_dec_layers: usize,
    /// Number of attention heads in the slice encoder and decoder.
    #[config(default = 4)]
    pub inner_n_heads: usize,
    /// Hidden width of the SwiGLU MLP inside each inner Transformer block.
    #[config(default = 512)]
    pub inner_mlp_dim: usize,
    /// Maximum number of events per slice, copied from [`SliceConfig::max_events_per_slice`].
    #[config(default = 16)]
    pub max_events_per_slice: usize,
    /// Project the deterministic 128-pitch active-harmony snapshot into encoder and decoder.
    #[config(default = true)]
    pub active_harmony: bool,
    /// Project active and seen melodic instruments (`228`-d) into encoder and decoder.
    #[config(default = true)]
    pub active_instruments: bool,
    /// Project sinusoidal beat-phase features (`16`-d) into encoder and decoder.
    #[config(default = true)]
    pub beat_phase: bool,
    /// Number of learnable start latents (`ClassLatent::Start`) prepended to each song.
    #[config(default = 4)]
    pub start_latents: usize,
    /// Optional SwiGLU feed-forward width inside each Mamba-3 layer.
    #[config(default = "None")]
    pub mlp_dim: Option<usize>,
    /// Residual scheme of the Mamba-3 layer stack.
    #[config(default = "ResidualsConfig::Standard")]
    pub residuals: ResidualsConfig,
}

impl SliceArConfig {
    /// Copy the slice layout fields from [`SliceConfig`] so data and model agree.
    pub fn with_slice_layout(self, slice: &SliceConfig) -> Self {
        self.with_max_events_per_slice(slice.max_events_per_slice)
    }

    /// Configure Multi-Gate Residuals over `n_stream` streams sized for [`Self::n_layer`].
    pub fn with_multi_gate_streams(self, n_stream: usize) -> Self {
        assert!(n_stream >= 2, "multi-gate residuals need at least 2 streams");
        assert!(
            self.n_layer > n_stream - 1,
            "n_layer ({}) must exceed n_stream - 1 ({})",
            self.n_layer,
            n_stream - 1
        );
        let mixing_layers = self.n_layer - (n_stream - 1);
        let init_bias = MultiGateResidualConfig::depth_init_bias(mixing_layers, n_stream);
        let init_bias_offset = -init_bias / (n_stream - 1) as f64;
        self.with_residuals(ResidualsConfig::MultiGate {
            n_stream,
            init_bias,
            init_bias_offset,
            per_virtual_layer: true,
        })
    }

    /// Allocate and initialize [`SliceAr`] on `device`.
    pub fn init(&self, device: &Device) -> SliceAr {
        assert!(self.d_inner > 0, "d_inner must be positive");
        assert!(
            self.max_events_per_slice > 0,
            "max_events_per_slice must be positive"
        );
        let d_model = self.mamba_block.d_model;
        let d_inner = self.d_inner;

        let make_emb = |n: usize| -> Embedding {
            EmbeddingConfig::new(n, d_inner)
                .with_initializer(emb_init())
                .init(device)
        };

        let event_embed = EventEmbed {
            kind: make_emb(EVENT_KIND_BINS),
            instr: make_emb(NUM_MELODIC_INSTRUMENTS),
            group: make_emb(NUM_MELODIC_GROUPS),
            pitch: make_emb(PITCH_BINS),
            pc: make_emb(PITCH_CLASS_BINS),
            oct: make_emb(OCTAVE_BINS),
            drum: make_emb(NUM_DRUM_KEYS),
            dur: make_emb(DURATION_BINS),
            tempo: make_emb(TEMPO_BINS),
            kit: make_emb(NUM_DRUM_KITS),
        };

        let enc_cfg = TransformerBlockConfig::new(d_inner, self.inner_n_heads, self.inner_mlp_dim)
            .with_causal(false)
            .with_has_bias(false);
        let enc_layers = (0..self.n_enc_layers)
            .map(|_| enc_cfg.init(device))
            .collect();

        let dec_cfg = TransformerBlockConfig::new(d_inner, self.inner_n_heads, self.inner_mlp_dim)
            .with_causal(true)
            .with_has_bias(false);
        let dec_layers = (0..self.n_dec_layers)
            .map(|_| dec_cfg.init(device))
            .collect();

        let layers = LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
            .with_class_latents(vec![ClassLatent::Start; self.start_latents])
            .with_mlp(self.mlp_dim.map(|d_ff| {
                GatedMlpConfig::new(d_model, d_ff)
                    .with_multiple_of(1)
                    .with_has_proj_bias(self.mamba_block.has_proj_bias)
            }))
            .with_residuals(self.residuals.clone())
            .with_n_virtual_layers(None)
            .with_ignore_first_residual(false)
            .with_ignore_last_residual(false)
            .with_grad_horizon(None)
            .with_untied(Vec::new())
            .init(device);

        let heads = EventHeads {
            kind_head: LinearConfig::new(d_inner, EVENT_KIND_BINS)
                .with_bias(true)
                .init(device),
            instr_head: LinearConfig::new(d_inner, NUM_MELODIC_INSTRUMENTS)
                .with_bias(true)
                .init(device),
            group_head: LinearConfig::new(d_inner, NUM_MELODIC_GROUPS)
                .with_bias(false)
                .init(device),
            cond_instr: LinearConfig::new(d_inner, d_inner)
                .with_bias(false)
                .init(device),
            pitch_norm: RmsNormConfig::new(d_inner).init(device),
            pitch_head: LinearConfig::new(d_inner, PITCH_BINS)
                .with_bias(true)
                .init(device),
            pc_head: LinearConfig::new(d_inner, PITCH_CLASS_BINS)
                .with_bias(false)
                .init(device),
            oct_head: LinearConfig::new(d_inner, OCTAVE_BINS)
                .with_bias(false)
                .init(device),
            cond_pitch: LinearConfig::new(d_inner, d_inner)
                .with_bias(false)
                .init(device),
            dur_norm: RmsNormConfig::new(d_inner).init(device),
            dur_head: LinearConfig::new(d_inner, DURATION_BINS)
                .with_bias(true)
                .init(device),
            drum_head: LinearConfig::new(d_inner, NUM_DRUM_KEYS)
                .with_bias(true)
                .init(device),
            cond_drum: LinearConfig::new(d_inner, d_inner)
                .with_bias(false)
                .init(device),
            drum_dur_norm: RmsNormConfig::new(d_inner).init(device),
            drum_dur_head: LinearConfig::new(d_inner, DURATION_BINS)
                .with_bias(true)
                .init(device),
            tempo_head: LinearConfig::new(d_inner, TEMPO_BINS)
                .with_bias(true)
                .init(device),
            kit_head: LinearConfig::new(d_inner, NUM_DRUM_KITS)
                .with_bias(true)
                .init(device),
        };

        let make_ctx_proj = || ContextProj {
            harmony: self.active_harmony.then(|| {
                LinearConfig::new(PITCH_BINS, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
            instruments: self.active_instruments.then(|| {
                LinearConfig::new(INSTRUMENT_CONTEXT_DIM, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
            beat_phase: self.beat_phase.then(|| {
                LinearConfig::new(BEAT_PHASE_DIM, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
        };

        SliceAr {
            event_embed,
            delta_embed: make_emb(DELTA_BINS),
            cls_token: emb_init().init([d_inner], device),
            enc_ctx: make_ctx_proj(),
            enc_layers,
            enc_norm: RmsNormConfig::new(d_inner).init(device),
            enc_to_model: LinearConfig::new(d_inner, d_model)
                .with_bias(true)
                .init(device),
            layers,
            norm_f: RmsNormConfig::new(d_model).init(device),
            delta_head: LinearConfig::new(d_model, DELTA_BINS)
                .with_bias(true)
                .init(device),
            model_to_dec: LinearConfig::new(d_model, d_inner)
                .with_bias(true)
                .init(device),
            dec_ctx: make_ctx_proj(),
            dec_pos_embed: emb_init().init([self.max_events_per_slice + 1, d_inner], device),
            dec_layers,
            dec_norm: RmsNormConfig::new(d_inner).init(device),
            heads,
            d_inner,
            max_events_per_slice: self.max_events_per_slice,
            scan_options: self.scan_options.clone(),
        }
    }
}

/// Shared embedding tables for discrete musical events.
#[derive(Module, Debug)]
pub struct EventEmbed {
    /// Event kind embedding (`5 × d_inner`).
    pub kind: Embedding,
    /// Melodic instrument embedding (`114 × d_inner`).
    pub instr: Embedding,
    /// Melodic GM family embedding (`16 × d_inner`).
    pub group: Embedding,
    /// Melodic exact MIDI pitch embedding (`128 × d_inner`).
    pub pitch: Embedding,
    /// Melodic pitch class embedding (`12 × d_inner`).
    pub pc: Embedding,
    /// Melodic octave embedding (`11 × d_inner`).
    pub oct: Embedding,
    /// Drum key embedding (`65 × d_inner`).
    pub drum: Embedding,
    /// Shared note duration embedding (`40 × d_inner`).
    pub dur: Embedding,
    /// Tempo bin embedding (`48 × d_inner`).
    pub tempo: Embedding,
    /// Drum kit embedding (`7 × d_inner`).
    pub kit: Embedding,
}

impl EventEmbed {
    /// Embed a `[n, l]` grid of event factor indices into `[n, l, d_inner]`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_grid(
        &self,
        kind_nl: Tensor<2, Int>,
        instr_nl: Tensor<2, Int>,
        group_nl: Tensor<2, Int>,
        pitch_nl: Tensor<2, Int>,
        pc_nl: Tensor<2, Int>,
        oct_nl: Tensor<2, Int>,
        drum_nl: Tensor<2, Int>,
        dur_nl: Tensor<2, Int>,
        tempo_nl: Tensor<2, Int>,
        kit_nl: Tensor<2, Int>,
    ) -> Tensor<3> {
        let [n, l] = kind_nl.dims();
        let e_kind = self.kind.forward(kind_nl.clone());
        let dt = e_kind.dtype();

        let mask_for = |k: EventKind| -> Tensor<3> {
            kind_nl
                .clone()
                .equal_elem(k as i64)
                .float()
                .cast(dt)
                .reshape([n, l, 1])
        };

        let mel_m = mask_for(EventKind::Melodic);
        let drum_m = mask_for(EventKind::Drum);
        let tempo_m = mask_for(EventKind::Tempo);
        let kit_m = mask_for(EventKind::DrumKit);

        let e_dur = self.dur.forward(dur_nl);
        let e_mel = self.instr.forward(instr_nl)
            + self.group.forward(group_nl)
            + self.pitch.forward(pitch_nl)
            + self.pc.forward(pc_nl)
            + self.oct.forward(oct_nl)
            + e_dur.clone();
        let e_drum = self.drum.forward(drum_nl) + e_dur;
        let e_tempo = self.tempo.forward(tempo_nl);
        let e_kit = self.kit.forward(kit_nl);

        e_kind + e_mel * mel_m + e_drum * drum_m + e_tempo * tempo_m + e_kit * kit_m
    }

    /// Embed one batch of discrete [`Event`] values (one per row) into `[b, 1, d_inner]`.
    pub fn embed_events_batch(&self, events: &[Event], device: &Device) -> Tensor<3> {
        let b = events.len();
        let plain = device.clone().inner();
        let mut kind = vec![0i32; b];
        let mut instr = vec![0i32; b];
        let mut group = vec![0i32; b];
        let mut pitch = vec![0i32; b];
        let mut pc = vec![0i32; b];
        let mut oct = vec![0i32; b];
        let mut drum = vec![0i32; b];
        let mut dur = vec![0i32; b];
        let mut tempo = vec![0i32; b];
        let mut kit = vec![0i32; b];

        for (row, &ev) in events.iter().enumerate() {
            kind[row] = ev.kind() as i32;
            match ev {
                Event::Melodic {
                    instrument,
                    pitch: p,
                    duration,
                } => {
                    instr[row] = instrument as i32;
                    group[row] = MELODIC_GROUPS[instrument as usize] as i32;
                    pitch[row] = p as i32;
                    pc[row] = (p as usize % PITCH_CLASS_BINS) as i32;
                    oct[row] = (p as usize / PITCH_CLASS_BINS) as i32;
                    dur[row] = duration as i32;
                }
                Event::Drum { key, duration } => {
                    drum[row] = key as i32;
                    dur[row] = duration as i32;
                }
                Event::Tempo { bin } => {
                    tempo[row] = bin as i32;
                }
                Event::DrumKit { kit: k } => {
                    kit[row] = k as i32;
                }
            }
        }
        let mk = |v: Vec<i32>| Tensor::<2, Int>::from_data(TensorData::new(v, [b, 1]), &plain);
        self.embed_grid(
            mk(kind),
            mk(instr),
            mk(group),
            mk(pitch),
            mk(pc),
            mk(oct),
            mk(drum),
            mk(dur),
            mk(tempo),
            mk(kit),
        )
    }

    /// Return melodic instrument plus GM-group embedding for `[n, l]` indices.
    pub fn embed_melodic_instr(
        &self,
        instr_nl: Tensor<2, Int>,
        group_nl: Tensor<2, Int>,
    ) -> Tensor<3> {
        self.instr.forward(instr_nl) + self.group.forward(group_nl)
    }

    /// Return melodic pitch plus pitch-class plus octave embedding for `[n, l]` indices.
    pub fn embed_melodic_pitch(
        &self,
        pitch_nl: Tensor<2, Int>,
        pc_nl: Tensor<2, Int>,
        oct_nl: Tensor<2, Int>,
    ) -> Tensor<3> {
        self.pitch.forward(pitch_nl) + self.pc.forward(pc_nl) + self.oct.forward(oct_nl)
    }
}

/// Factored conditional output heads for one decoder slot.
#[derive(Module, Debug)]
pub struct EventHeads {
    /// Event kind projection (`d_inner -> 5`).
    pub kind_head: Linear,
    /// Melodic instrument projection (`d_inner -> 114`).
    pub instr_head: Linear,
    /// Melodic GM-family residual logit projection (`d_inner -> 16`).
    pub group_head: Linear,
    /// Instrument conditioning map into the pitch head (`d_inner -> d_inner`).
    pub cond_instr: Linear,
    /// RMSNorm before the melodic pitch head.
    pub pitch_norm: RmsNorm,
    /// Melodic pitch projection (`d_inner -> 128`).
    pub pitch_head: Linear,
    /// Melodic pitch-class residual logit projection (`d_inner -> 12`).
    pub pc_head: Linear,
    /// Melodic octave residual logit projection (`d_inner -> 11`).
    pub oct_head: Linear,
    /// Pitch conditioning map into the melodic duration head (`d_inner -> d_inner`).
    pub cond_pitch: Linear,
    /// RMSNorm before the melodic duration head.
    pub dur_norm: RmsNorm,
    /// Melodic duration projection (`d_inner -> 40`).
    pub dur_head: Linear,
    /// Drum key projection (`d_inner -> 65`).
    pub drum_head: Linear,
    /// Drum key conditioning map into the drum duration head (`d_inner -> d_inner`).
    pub cond_drum: Linear,
    /// RMSNorm before the drum duration head.
    pub drum_dur_norm: RmsNorm,
    /// Drum duration projection (`d_inner -> 40`).
    pub drum_dur_head: Linear,
    /// Tempo bin projection (`d_inner -> 48`).
    pub tempo_head: Linear,
    /// Drum kit projection (`d_inner -> 7`).
    pub kit_head: Linear,
}

fn melodic_group_index_tensor(device: &Device) -> Tensor<1, Int> {
    let data: Vec<i32> = MELODIC_GROUPS.iter().map(|&g| g as i32).collect();
    Tensor::<1, Int>::from_data(
        TensorData::new(data, [NUM_MELODIC_INSTRUMENTS]),
        &device.clone().inner(),
    )
}

fn pitch_pc_index_tensor(device: &Device) -> Tensor<1, Int> {
    let data: Vec<i32> = (0..PITCH_BINS).map(|p| (p % PITCH_CLASS_BINS) as i32).collect();
    Tensor::<1, Int>::from_data(TensorData::new(data, [PITCH_BINS]), &device.clone().inner())
}

fn pitch_oct_index_tensor(device: &Device) -> Tensor<1, Int> {
    let data: Vec<i32> = (0..PITCH_BINS).map(|p| (p / PITCH_CLASS_BINS) as i32).collect();
    Tensor::<1, Int>::from_data(TensorData::new(data, [PITCH_BINS]), &device.clone().inner())
}

impl EventHeads {
    /// Compute melodic instrument logits with shared GM-family residual logits (`[n, l, 114]`).
    pub fn instr_logits_3d(&self, u_nld: &Tensor<3>) -> Tensor<3> {
        let idx = melodic_group_index_tensor(&u_nld.device());
        self.instr_head.forward(u_nld.clone()) + self.group_head.forward(u_nld.clone()).select(2, idx)
    }

    /// Compute melodic pitch logits conditioned on `u_pitch_nld` (`[n, l, 128]`).
    pub fn pitch_logits_3d(&self, u_pitch_nld: &Tensor<3>) -> Tensor<3> {
        let dev = u_pitch_nld.device();
        let pc_idx = pitch_pc_index_tensor(&dev);
        let oct_idx = pitch_oct_index_tensor(&dev);
        self.pitch_head.forward(u_pitch_nld.clone())
            + self.pc_head.forward(u_pitch_nld.clone()).select(2, pc_idx)
            + self.oct_head.forward(u_pitch_nld.clone()).select(2, oct_idx)
    }

    /// Compute single-slot kind logits `[b, 5]`.
    pub fn kind_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.kind_head.forward(u_bd.clone())
    }

    /// Compute single-slot melodic instrument logits `[b, 114]`.
    pub fn instr_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        let [b, d] = u_bd.dims();
        self.instr_logits_3d(&u_bd.clone().reshape([b, 1, d]))
            .reshape([b, NUM_MELODIC_INSTRUMENTS])
    }

    /// Compute single-slot melodic pitch logits `[b, 128]` and conditioned state `[b, d_inner]`.
    pub fn pitch_logits_2d(
        &self,
        u_bd: &Tensor<2>,
        instr_b: &[u8],
        embed: &EventEmbed,
    ) -> (Tensor<2>, Tensor<2>) {
        let [b, d] = u_bd.dims();
        let plain = u_bd.device().inner();
        let instr_i: Vec<i32> = instr_b.iter().map(|&x| x as i32).collect();
        let group_i: Vec<i32> = instr_b
            .iter()
            .map(|&x| MELODIC_GROUPS[x as usize] as i32)
            .collect();
        let instr_b1 = Tensor::<2, Int>::from_data(TensorData::new(instr_i, [b, 1]), &plain);
        let group_b1 = Tensor::<2, Int>::from_data(TensorData::new(group_i, [b, 1]), &plain);
        let e_b1d = embed.embed_melodic_instr(instr_b1, group_b1);
        let u_p_b1d = self
            .pitch_norm
            .forward(u_bd.clone().reshape([b, 1, d]) + self.cond_instr.forward(e_b1d));
        let logits_bc = self.pitch_logits_3d(&u_p_b1d).reshape([b, PITCH_BINS]);
        (logits_bc, u_p_b1d.reshape([b, d]))
    }

    /// Compute single-slot melodic duration logits `[b, 40]` conditioned on instrument and pitch.
    pub fn dur_logits_2d(
        &self,
        u_pitch_bd: &Tensor<2>,
        pitch_b: &[u8],
        embed: &EventEmbed,
    ) -> Tensor<2> {
        let [b, d] = u_pitch_bd.dims();
        let plain = u_pitch_bd.device().inner();
        let pitch_i: Vec<i32> = pitch_b.iter().map(|&p| p as i32).collect();
        let pc_i: Vec<i32> = pitch_b
            .iter()
            .map(|&p| (p as usize % PITCH_CLASS_BINS) as i32)
            .collect();
        let oct_i: Vec<i32> = pitch_b
            .iter()
            .map(|&p| (p as usize / PITCH_CLASS_BINS) as i32)
            .collect();
        let mk = |v: Vec<i32>| Tensor::<2, Int>::from_data(TensorData::new(v, [b, 1]), &plain);
        let e_b1d = embed.embed_melodic_pitch(mk(pitch_i), mk(pc_i), mk(oct_i));
        let u_d_b1d = self
            .dur_norm
            .forward(u_pitch_bd.clone().reshape([b, 1, d]) + self.cond_pitch.forward(e_b1d));
        self.dur_head.forward(u_d_b1d).reshape([b, DURATION_BINS])
    }

    /// Compute single-slot drum key logits `[b, 65]`.
    pub fn drum_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.drum_head.forward(u_bd.clone())
    }

    /// Compute single-slot drum duration logits `[b, 40]` conditioned on `drum_b`.
    pub fn drum_dur_logits_2d(
        &self,
        u_bd: &Tensor<2>,
        drum_b: &[u8],
        embed: &EventEmbed,
    ) -> Tensor<2> {
        let [b, d] = u_bd.dims();
        let plain = u_bd.device().inner();
        let drum_i: Vec<i32> = drum_b.iter().map(|&k| k as i32).collect();
        let drum_b1 = Tensor::<2, Int>::from_data(TensorData::new(drum_i, [b, 1]), &plain);
        let e_b1d = embed.drum.forward(drum_b1);
        let u_dd_b1d = self
            .drum_dur_norm
            .forward(u_bd.clone().reshape([b, 1, d]) + self.cond_drum.forward(e_b1d));
        self.drum_dur_head
            .forward(u_dd_b1d)
            .reshape([b, DURATION_BINS])
    }

    /// Compute single-slot tempo logits `[b, 48]`.
    pub fn tempo_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.tempo_head.forward(u_bd.clone())
    }

    /// Compute single-slot drum kit logits `[b, 7]`.
    pub fn kit_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.kit_head.forward(u_bd.clone())
    }
}

/// Optional projections of the deterministic causal musical context into `d_inner`.
#[derive(Module, Debug)]
pub struct ContextProj {
    /// Active 128-pitch harmony projection (`128 -> d_inner`).
    pub harmony: Option<Linear>,
    /// Active plus seen melodic instrument projection (`228 -> d_inner`).
    pub instruments: Option<Linear>,
    /// Sinusoidal beat-phase projection (`16 -> d_inner`).
    pub beat_phase: Option<Linear>,
}

impl ContextProj {
    /// Project enabled segments of `ctx_ns` (`[n, SLICE_CONTEXT_DIM]`) into `[n, 1, d_inner]`.
    pub fn forward(&self, ctx_ns: &Tensor<2>, d_inner: usize) -> Option<Tensor<3>> {
        let [n, s] = ctx_ns.dims();
        assert_eq!(SLICE_CONTEXT_DIM, s);
        let mut acc: Option<Tensor<2>> = None;
        let mut add_part = |part: Tensor<2>| {
            acc = Some(match acc.take() {
                Some(prev) => prev + part,
                None => part,
            });
        };
        if let Some(proj) = &self.harmony {
            add_part(proj.forward(ctx_ns.clone().narrow(1, CTX_HARMONY_OFFSET, PITCH_BINS)));
        }
        if let Some(proj) = &self.instruments {
            add_part(proj.forward(ctx_ns.clone().narrow(
                1,
                CTX_INSTR_OFFSET,
                INSTRUMENT_CONTEXT_DIM,
            )));
        }
        if let Some(proj) = &self.beat_phase {
            add_part(proj.forward(ctx_ns.clone().narrow(1, CTX_BEAT_OFFSET, BEAT_PHASE_DIM)));
        }
        acc.map(|t| t.reshape([n, 1, d_inner]))
    }
}

/// The complete beat-relative slice autoregressor.
#[derive(Module, Debug)]
pub struct SliceAr {
    /// Shared discrete event embeddings.
    pub event_embed: EventEmbed,
    /// Shared delta-time embedding (`49 × d_inner`).
    pub delta_embed: Embedding,
    /// Learned summary token for the bidirectional slice encoder (`[d_inner]`).
    pub cls_token: Param<Tensor<1>>,
    /// Optional causal musical context projections for the slice encoder.
    pub enc_ctx: ContextProj,
    /// Bidirectional intra-slice encoder blocks.
    pub enc_layers: Vec<TransformerBlock>,
    /// Final RMSNorm of the slice encoder.
    pub enc_norm: RmsNorm,
    /// Projection from encoder width `d_inner` to Mamba-3 width `d_model`.
    pub enc_to_model: Linear,
    /// Temporal Mamba-3 layer stack with optional start latents.
    pub layers: Layers<Mamba3>,
    /// Final RMSNorm after the Mamba-3 stack.
    pub norm_f: RmsNorm,
    /// Next-slice delta-time head (`d_model -> 49`).
    pub delta_head: Linear,
    /// Projection from Mamba-3 context `d_model` to decoder width `d_inner`.
    pub model_to_dec: Linear,
    /// Optional causal musical context projections for the slice decoder.
    pub dec_ctx: ContextProj,
    /// Learned slot positional embeddings for the causal slice decoder (`[K + 1, d_inner]`).
    pub dec_pos_embed: Param<Tensor<2>>,
    /// Causal intra-slice decoder blocks.
    pub dec_layers: Vec<TransformerBlock>,
    /// Final RMSNorm of the slice decoder.
    pub dec_norm: RmsNorm,
    /// Factored conditional output heads for each event slot.
    pub heads: EventHeads,
    /// Inner Transformer width `d_inner`.
    pub d_inner: usize,
    /// Maximum number of events per slice (`K`).
    pub max_events_per_slice: usize,
    /// Chunked scan options for the Mamba-3 forward pass.
    #[module(skip)]
    pub scan_options: Mamba3ScanOptions,
}

impl SliceAr {
    /// Return the number of start latents configured on the temporal stack.
    pub fn start_latents(&self) -> usize {
        self.layers.class_latents.len()
    }

    /// Return `1` when the start latents fire on the next call, else `0`.
    pub fn primed_predictions(&self, cursors: &ClassCursors) -> usize {
        usize::from(self.start_latents() > 0 && cursors.stack == 0)
    }

    /// Embed all event slots of `batch` once into `[b, m, k, d_inner]`.
    fn embed_batch_events(&self, batch: &SliceBatch) -> Tensor<4> {
        let b = batch.batch_size;
        let m = batch.seq_len;
        let k = batch.max_events;
        assert_eq!(self.max_events_per_slice, k);
        let n = b * m;
        self.event_embed
            .embed_grid(
                batch.ev_kind_bmk.clone().reshape([n, k]),
                batch.ev_instr_bmk.clone().reshape([n, k]),
                batch.ev_group_bmk.clone().reshape([n, k]),
                batch.ev_pitch_bmk.clone().reshape([n, k]),
                batch.ev_pc_bmk.clone().reshape([n, k]),
                batch.ev_oct_bmk.clone().reshape([n, k]),
                batch.ev_drum_bmk.clone().reshape([n, k]),
                batch.ev_dur_bmk.clone().reshape([n, k]),
                batch.ev_tempo_bmk.clone().reshape([n, k]),
                batch.ev_kit_bmk.clone().reshape([n, k]),
            )
            .reshape([b, m, k, self.d_inner])
    }

    /// Encode each slice of `batch` with the bidirectional intra-slice encoder into `[b, m, d_model]`.
    pub fn encode_slices(&self, batch: &SliceBatch) -> Tensor<3> {
        let ev_bmkd = self.embed_batch_events(batch);
        self.encode_slices_with_embs(batch, ev_bmkd)
    }

    /// Encode each slice of `batch` using precomputed event embeddings `ev_bmkd` (`[b, m, k, d_inner]`).
    fn encode_slices_with_embs(&self, batch: &SliceBatch, ev_bmkd: Tensor<4>) -> Tensor<3> {
        let b = batch.batch_size;
        let m = batch.seq_len;
        let k = batch.max_events;
        assert_eq!(self.max_events_per_slice, k);
        let n = b * m;
        let d = self.d_inner;
        let ev_nkd = ev_bmkd.reshape([n, k, d]);

        let delta_n1d = self
            .delta_embed
            .forward(batch.delta_bm.clone().reshape([n, 1]));
        let cls_n1d = self
            .cls_token
            .val()
            .reshape([1, 1, d])
            .expand([n, 1, d]);
        let mut summary_n1d = cls_n1d + delta_n1d;

        let ctx_ns = batch.context_bms.clone().reshape([n, SLICE_CONTEXT_DIM]);
        if let Some(ctx_n1d) = self.enc_ctx.forward(&ctx_ns, d) {
            summary_n1d = summary_n1d + ctx_n1d;
        }

        let mut x_nld = Tensor::cat(vec![summary_n1d, ev_nkd], 1);

        // Mask empty event slots in attention while keeping slot 0 (summary) always unmasked.
        let ev_empty_nk = batch
            .ev_kind_bmk
            .clone()
            .reshape([n, k])
            .equal_elem(EventKind::End as i64);
        let cls_unmasked_n1 = Tensor::<2, Bool>::from_data(
            TensorData::new(vec![false; n], [n, 1]),
            &ev_empty_nk.device(),
        );
        let key_pad_nl = Tensor::cat(vec![cls_unmasked_n1, ev_empty_nk], 1);

        for layer in &self.enc_layers {
            x_nld = layer.forward(x_nld, Some(key_pad_nl.clone()));
        }

        let cls_out_nd = self.enc_norm.forward(x_nld.narrow(1, 0, 1).reshape([n, d]));
        let s_nd = self.enc_to_model.forward(cls_out_nd);
        let d_model = s_nd.dims()[1];
        let s_bmd = s_nd.reshape([b, m, d_model]);
        san(&s_bmd);
        s_bmd
    }

    /// Run the bidirectional slice encoder and temporal Mamba-3 stack over `inputs`.
    ///
    /// Returns `(h_bmd, next_caches)` where `h_bmd` has shape `[b, seq + primed, d_model]`.
    pub fn forward_temporal(
        &self,
        inputs: &SliceBatch,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Tensor<3>, Vec<Mamba3Cache>) {
        let ev_bmkd = self.embed_batch_events(inputs);
        self.forward_temporal_with_embs(inputs, ev_bmkd, caches, cursors)
    }

    /// Run the slice encoder and Mamba-3 stack using precomputed event embeddings `ev_bmkd`.
    fn forward_temporal_with_embs(
        &self,
        inputs: &SliceBatch,
        ev_bmkd: Tensor<4>,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Tensor<3>, Vec<Mamba3Cache>) {
        let seq = inputs.seq_len;
        let primed = self.primed_predictions(cursors);
        let s_bmd = self.encode_slices_with_embs(inputs, ev_bmkd);

        let before = cursors.stack;
        let pad = inputs.has_padding.then(|| inputs.slice_pad_bm.clone());
        let (x_bmd, caches) = self.layers.forward(
            s_bmd,
            Some(caches),
            self.scan_options.clone(),
            Some(cursors),
            pad,
        );
        let inserted = cursors.stack - before - seq;
        assert_eq!(
            if primed > 0 { self.start_latents() } else { 0 },
            inserted,
            "start latents must fire once at the start of each sequence"
        );
        let x_bmd = match inserted {
            0 => x_bmd,
            k => x_bmd.narrow(1, k - primed, seq + primed),
        };
        let h_bmd = self.norm_f.forward(x_bmd);
        san(&h_bmd);
        (h_bmd, caches)
    }

    /// Fire the start latents alone and return the initial context `[batch, d_model]` for slice 0.
    pub fn prime(
        &self,
        batch: usize,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Option<Tensor<2>>, Vec<Mamba3Cache>) {
        let (out, caches) = self.layers.prime(batch, Some(caches), Some(cursors));
        let caches = caches.expect("prime received caches and must return them");
        let out = out.map(|x| {
            let h = self.norm_f.forward(x);
            san(&h);
            h
        });
        (out, caches)
    }

    /// Step the temporal backbone forward by one slice (`slice_batch.seq_len == 1`).
    ///
    /// Returns `(h_bd, next_caches)` for predicting the next slice.
    pub fn step(
        &self,
        slice_batch: &SliceBatch,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Tensor<2>, Vec<Mamba3Cache>) {
        assert_eq!(1, slice_batch.seq_len, "step takes exactly one slice");
        let s_b1d = self.encode_slices(slice_batch);
        let s_bd = s_b1d.squeeze_dim::<2>(1);
        let (x_bd, caches) = self.layers.step(s_bd, Some(caches), Some(cursors));
        let h_bd = self.norm_f.forward(x_bd);
        san(&h_bd);
        (h_bd, caches)
    }

    /// Compute delta-time logits `[b, m, DELTA_BINS]` from temporal context `h_bmd`.
    pub fn delta_logits(&self, h_bmd: &Tensor<3>) -> Tensor<3> {
        self.delta_head.forward(h_bmd.clone())
    }

    /// Compute single-slice delta-time logits `[b, DELTA_BINS]` from `h_bd`.
    pub fn delta_logits_step(&self, h_bd: &Tensor<2>) -> Tensor<2> {
        self.delta_head.forward(h_bd.clone())
    }

    /// Run the causal intra-slice decoder in parallel over all target slices (teacher-forced).
    pub fn decode_teacher_forced(&self, h_bmd: Tensor<3>, targets: &SliceBatch) -> SliceLogits {
        let dec_targets = targets.decoder_targets_with_end();
        let ev_bmkd = self.embed_batch_events(targets);
        self.decode_teacher_forced_with_embs(h_bmd, targets, ev_bmkd, &dec_targets)
    }

    /// Run the causal intra-slice decoder using precomputed event embeddings and targets.
    fn decode_teacher_forced_with_embs(
        &self,
        h_bmd: Tensor<3>,
        targets: &SliceBatch,
        ev_bmkd: Tensor<4>,
        dec_targets: &batch::DecoderTargets,
    ) -> SliceLogits {
        let [b, m, _d_model] = h_bmd.dims();
        assert_eq!(b, targets.batch_size);
        assert_eq!(m, targets.seq_len);
        let k = targets.max_events;
        assert_eq!(self.max_events_per_slice, k);
        let n = b * m;
        let l = k + 1;
        let d = self.d_inner;

        let delta_bmc = self.delta_logits(&h_bmd);

        let h_dec_n1d = self.model_to_dec.forward(h_bmd).reshape([n, 1, d]);
        let delta_n1d = self
            .delta_embed
            .forward(targets.delta_bm.clone().reshape([n, 1]));
        let mut ctx_n1d = h_dec_n1d + delta_n1d;
        let dec_ctx_ns = targets.context_bms.clone().reshape([n, SLICE_CONTEXT_DIM]);
        if let Some(extra_n1d) = self.dec_ctx.forward(&dec_ctx_ns, d) {
            ctx_n1d = ctx_n1d + extra_n1d;
        }

        let ev_nkd = ev_bmkd.reshape([n, k, d]);

        let pos_1ld = self.dec_pos_embed.val().reshape([1, l, d]);
        let mut u_nld = Tensor::cat(vec![ctx_n1d, ev_nkd], 1) + pos_1ld.expand([n, l, d]);
        for layer in &self.dec_layers {
            u_nld = layer.forward(u_nld, None);
        }
        let u_nld = self.dec_norm.forward(u_nld);

        // Build target-conditioned states for the chained payload heads.
        let kind_nlc = self.heads.kind_head.forward(u_nld.clone());
        let instr_nlc = self.heads.instr_logits_3d(&u_nld);

        let e_instr_nld = self.event_embed.embed_melodic_instr(
            dec_targets.instr_bml.clone().reshape([n, l]),
            dec_targets.group_bml.clone().reshape([n, l]),
        );
        let u_pitch_nld = self
            .heads
            .pitch_norm
            .forward(u_nld.clone() + self.heads.cond_instr.forward(e_instr_nld));
        let pitch_nlc = self.heads.pitch_logits_3d(&u_pitch_nld);

        let e_pitch_nld = self.event_embed.embed_melodic_pitch(
            dec_targets.pitch_bml.clone().reshape([n, l]),
            dec_targets.pc_bml.clone().reshape([n, l]),
            dec_targets.oct_bml.clone().reshape([n, l]),
        );
        let u_dur_nld = self
            .heads
            .dur_norm
            .forward(u_pitch_nld + self.heads.cond_pitch.forward(e_pitch_nld));
        let dur_nlc = self.heads.dur_head.forward(u_dur_nld);

        let drum_nlc = self.heads.drum_head.forward(u_nld.clone());
        let e_drum_nld = self
            .event_embed
            .drum
            .forward(dec_targets.drum_bml.clone().reshape([n, l]));
        let u_drum_dur_nld = self
            .heads
            .drum_dur_norm
            .forward(u_nld.clone() + self.heads.cond_drum.forward(e_drum_nld));
        let drum_dur_nlc = self.heads.drum_dur_head.forward(u_drum_dur_nld);

        let tempo_nlc = self.heads.tempo_head.forward(u_nld.clone());
        let kit_nlc = self.heads.kit_head.forward(u_nld);

        SliceLogits {
            delta_bmc,
            kind_nlc,
            instr_nlc,
            pitch_nlc,
            dur_nlc,
            drum_nlc,
            drum_dur_nlc,
            tempo_nlc,
            kit_nlc,
        }
    }

    /// Compute the causal decoder hidden state `[b, d_inner]` for slot `prefix_len` during generation.
    ///
    /// `h_bd` has shape `[b, d_model]`, `delta_b` holds one drawn delta per row, and `context_bs`
    /// holds the causal musical context snapshots at `t_m`. `prev_embs_bjd` holds the `j` emitted
    /// event embeddings (`None` at slot `0`).
    pub fn decode_slot_hidden(
        &self,
        h_bd: &Tensor<2>,
        delta_b: &[u8],
        context_bs: &[[f32; SLICE_CONTEXT_DIM]],
        prev_embs_bjd: Option<&Tensor<3>>,
    ) -> Tensor<2> {
        let [b, _d_model] = h_bd.dims();
        assert_eq!(b, delta_b.len());
        assert_eq!(b, context_bs.len());
        let d = self.d_inner;
        let plain = h_bd.device().inner();

        let delta_i: Vec<i32> = delta_b.iter().map(|&x| x as i32).collect();
        let delta_b1 = Tensor::<2, Int>::from_data(TensorData::new(delta_i, [b, 1]), &plain);
        let mut ctx_b1d = self.model_to_dec.forward(h_bd.clone()).reshape([b, 1, d])
            + self.delta_embed.forward(delta_b1);

        let mut ctx_flat = Vec::with_capacity(b * SLICE_CONTEXT_DIM);
        for row in context_bs {
            ctx_flat.extend_from_slice(row);
        }
        let ctx_t_bs = Tensor::<2>::from_data(
            TensorData::new(ctx_flat, [b, SLICE_CONTEXT_DIM]),
            &plain,
        )
        .cast(crate::PRECISION_D_TYPE);
        if let Some(extra_b1d) = self.dec_ctx.forward(&ctx_t_bs, d) {
            ctx_b1d = ctx_b1d + extra_b1d;
        }

        let seq_bjd = match prev_embs_bjd {
            Some(prev) => Tensor::cat(vec![ctx_b1d, prev.clone()], 1),
            None => ctx_b1d,
        };
        let len = seq_bjd.dims()[1];
        assert!(
            len <= self.max_events_per_slice + 1,
            "decoder prefix length ({len}) exceeds max_events_per_slice + 1"
        );
        let pos_1ld = self
            .dec_pos_embed
            .val()
            .narrow(0, 0, len)
            .reshape([1, len, d])
            .expand([b, len, d]);
        let mut u_bld = seq_bjd + pos_1ld;
        for layer in &self.dec_layers {
            u_bld = layer.forward(u_bld, None);
        }
        let u_last_bd = u_bld.narrow(1, len - 1, 1).reshape([b, d]);
        self.dec_norm.forward(u_last_bd)
    }

    /// Teacher-forced next-slice prediction and exact NLL loss over one window [`SliceBatch`].
    ///
    /// Inputs are `batch[0..seq - 1]`. Targets are `batch[1 - primed..seq]`, so when start
    /// latents fire on window 0, slice 0 is also supervised.
    pub fn forward_regression(
        &self,
        batch: &SliceBatch,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (SliceLossOutput, Vec<Mamba3Cache>) {
        assert!(
            batch.seq_len > 1,
            "a teacher-forced window needs at least 2 slices"
        );
        let n = batch.seq_len - 1;
        let primed = self.primed_predictions(cursors);

        // Embed all events of the window once and share across encoder and decoder.
        let ev_bmkd = self.embed_batch_events(batch);
        let in_embs = ev_bmkd.clone().narrow(1, 0, n);
        let tgt_embs = ev_bmkd.narrow(1, 1 - primed, n + primed);

        let inputs = batch.narrow_slices(0, n);
        let targets = batch.narrow_slices(1 - primed, n + primed);

        let (h_bmd, caches) = self.forward_temporal_with_embs(&inputs, in_embs, caches, cursors);
        let dec_targets = targets.decoder_targets_with_end();
        let logits = self.decode_teacher_forced_with_embs(h_bmd, &targets, tgt_embs, &dec_targets);
        let output = slice_loss(logits, &dec_targets);
        (output, caches)
    }
}

#[cfg(test)]
mod tests;
