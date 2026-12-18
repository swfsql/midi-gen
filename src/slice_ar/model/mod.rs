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
//! - The encoder reads all events of one slice non-causally, plus its delta time and the
//!   deterministic causal slice context.
//! - The temporal stack comes from `burn-mamba` (`Layers<Mamba3>`), keeping `O(1)` recurrent
//!   state for arbitrary song duration.
//! - The decoder emits the events of the next slice autoregressively in canonical order, with
//!   factored conditional payload heads and an exact unweighted NLL loss ([`loss::slice_loss`]).
//!
//! # Roster step
//!
//! Each song opens with a roster step before slice 0 (see [`batch`]). The output at the last
//! start latent predicts the [`Roster`] with a causal roster decoder: position `j` predicts the
//! instrument of voice `j`, or `End` ([`batch::ROSTER_END_CLASS`]). The roster decoder shares the
//! slice decoder blocks and has its own positional embedding. The slice encoder reads the roster
//! step as `[cls + roster_token, voice keys]`, and its output predicts slice 0.
//!
//! # Voice pointer head
//!
//! Each voice `v` of a row has the key `k_v = E_voice(v) + E_instr(roster[v]) +
//! E_group(group(roster[v]))`. The voice head scores `W_q(u) · k_v / sqrt(d_inner)` for each
//! voice and masks the inactive voices, so a slice can only play a declared voice. The same key
//! feeds the melodic event embedding and the `pitch | voice` conditioning. Thus every slice reads
//! the instrument of each voice without a lookup through the temporal stack.

pub mod attention;
pub mod batch;
pub mod loss;

use crate::song::instruments::{
    MELODIC_GROUPS, NUM_DRUM_KEYS, NUM_DRUM_KITS, NUM_MELODIC_GROUPS, NUM_MELODIC_INSTRUMENTS,
};
use crate::song::slice::{
    BEAT_PHASE_DIM, CTX_BEAT_OFFSET, CTX_HARMONY_OFFSET, CTX_VOICE_OFFSET, DELTA_BINS,
    DURATION_BINS, EVENT_KIND_BINS, Event, EventKind, MAX_VOICES, OCTAVE_BINS, PITCH_BINS,
    PITCH_CLASS_BINS, Roster, SLICE_CONTEXT_DIM, SliceConfig, TEMPO_BINS, VOICE_CONTEXT_DIM,
};
use crate::utils::sanity::sanity as san;
use attention::{TransformerBlock, TransformerBlockConfig};
use batch::{ROSTER_CLASSES, SliceBatch, style_tier_index};
use burn::module::{Initializer, Module, Param};
use burn::nn::{
    Dropout, DropoutConfig, Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm,
    RmsNormConfig,
};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn_mamba::burn_stack::modules::LayerUntied;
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

/// The logit given to an inactive voice in the voice head (finite, so `f16` stays safe).
const INACTIVE_VOICE_LOGIT: f32 = -1.0e4;

/// Build a plain `[b, n]` integer tensor from host data.
fn int_tensor_2d(data: Vec<i32>, b: usize, n: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(data, [b, n]), &device.clone().inner())
}

/// Build the plain `[b, v]` voice index tensor `0..MAX_VOICES` for each row.
fn voice_index_tensor(b: usize, device: &Device) -> Tensor<2, Int> {
    let data: Vec<i32> = (0..b).flat_map(|_| 0..MAX_VOICES as i32).collect();
    int_tensor_2d(data, b, MAX_VOICES, device)
}

/// Return the plain `[1, v]` instrument, group and active tensors of one [`Roster`].
pub fn roster_tensors(roster: &Roster, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>, Tensor<2, Bool>) {
    let instr: Vec<i32> = roster.programs.iter().map(|p| p.unwrap_or(0) as i32).collect();
    let group: Vec<i32> = roster
        .programs
        .iter()
        .map(|p| MELODIC_GROUPS[p.unwrap_or(0) as usize] as i32)
        .collect();
    let active: Vec<bool> = roster.programs.iter().map(Option::is_some).collect();
    let plain = device.clone().inner();
    (
        int_tensor_2d(instr, 1, MAX_VOICES, device),
        int_tensor_2d(group, 1, MAX_VOICES, device),
        Tensor::<2, Bool>::from_data(TensorData::new(active, [1, MAX_VOICES]), &plain),
    )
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
    /// Project the active voices (`16`-d, voices that sound now) into encoder and decoder.
    #[config(default = true)]
    pub active_voices: bool,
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
    /// Residual dropout rate inside inner Transformer blocks and at temporal stack boundaries.
    #[config(default = 0.0)]
    pub dropout: f64,
    /// Number of style conditioning tiers (`0` disables style conditioning).
    ///
    /// When positive, the model allocates `num_style_tiers + 1` embeddings: index `0` is
    /// unconditioned, and indices `1..=num_style_tiers` represent tiers `0..num_style_tiers`.
    #[config(default = 0)]
    pub num_style_tiers: usize,
    /// Optional virtual layer count for weight-tied temporal stacks (`None` disables tying).
    #[config(default = "None")]
    pub n_virtual_layers: Option<usize>,
    /// Parameter classes untied across virtual layers.
    #[config(default = "Vec::new()")]
    pub untied: Vec<LayerUntied>,
}

impl SliceArConfig {
    /// Copy the slice layout fields from [`SliceConfig`] so data and model agree.
    pub fn with_slice_layout(self, slice: &SliceConfig) -> Self {
        self.with_max_events_per_slice(slice.max_events_per_slice)
    }

    /// Configure Multi-Gate Residuals over `n_stream` streams sized for [`Self::n_layer`].
    pub fn with_multi_gate_streams(self, n_stream: usize) -> Self {
        assert!(n_stream >= 2, "multi-gate residuals need at least 2 streams");
        let total_layers = self.n_virtual_layers.unwrap_or(self.n_layer);
        assert!(
            total_layers > n_stream - 1,
            "total temporal layers ({}) must exceed n_stream - 1 ({})",
            total_layers,
            n_stream - 1
        );
        let mixing_layers = total_layers - (n_stream - 1);
        let init_bias = MultiGateResidualConfig::depth_init_bias(mixing_layers);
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
            voice: make_emb(MAX_VOICES),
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
            .with_has_bias(false)
            .with_dropout(self.dropout);
        let enc_layers = (0..self.n_enc_layers)
            .map(|_| enc_cfg.init(device))
            .collect();

        let dec_cfg = TransformerBlockConfig::new(d_inner, self.inner_n_heads, self.inner_mlp_dim)
            .with_causal(true)
            .with_has_bias(false)
            .with_dropout(self.dropout);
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
            .with_n_virtual_layers(self.n_virtual_layers.map(|n| (n, Schedule::Cyclic)))
            .with_ignore_first_residual(false)
            .with_ignore_last_residual(false)
            .with_grad_horizon(None)
            .with_untied(self.untied.clone())
            .init(device);

        let heads = EventHeads {
            kind_head: LinearConfig::new(d_inner, EVENT_KIND_BINS)
                .with_bias(true)
                .init(device),
            voice_query: LinearConfig::new(d_inner, d_inner)
                .with_bias(false)
                .init(device),
            cond_voice: LinearConfig::new(d_inner, d_inner)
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
            tempo_head: LinearConfig::new(d_inner, TEMPO_BINS)
                .with_bias(true)
                .init(device),
            kit_head: LinearConfig::new(d_inner, NUM_DRUM_KITS)
                .with_bias(true)
                .init(device),
            roster_head: LinearConfig::new(d_inner, ROSTER_CLASSES)
                .with_bias(true)
                .init(device),
        };

        let make_ctx_proj = || ContextProj {
            harmony: self.active_harmony.then(|| {
                LinearConfig::new(PITCH_BINS, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
            voices: self.active_voices.then(|| {
                LinearConfig::new(VOICE_CONTEXT_DIM, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
            beat_phase: self.beat_phase.then(|| {
                LinearConfig::new(BEAT_PHASE_DIM, d_inner)
                    .with_bias(false)
                    .init(device)
            }),
        };

        assert!(
            (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0.0, 1.0)"
        );
        let style_embed = (self.num_style_tiers > 0).then(|| make_emb(self.num_style_tiers + 1));
        let temporal_dropout = (self.dropout > 0.0).then(|| DropoutConfig::new(self.dropout).init());

        SliceAr {
            event_embed,
            delta_embed: make_emb(DELTA_BINS),
            cls_token: emb_init().init([d_inner], device),
            roster_token: emb_init().init([d_inner], device),
            style_embed,
            enc_ctx: make_ctx_proj(),
            enc_layers,
            enc_norm: RmsNormConfig::new(d_inner).init(device),
            enc_to_model: LinearConfig::new(d_inner, d_model)
                .with_bias(true)
                .init(device),
            temporal_dropout,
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
            roster_pos_embed: emb_init().init([MAX_VOICES, d_inner], device),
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
    /// Melodic voice index embedding (`16 × d_inner`).
    pub voice: Embedding,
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
    ///
    /// `instr_nl` and `group_nl` hold the instrument of the voice in `voice_nl`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_grid(
        &self,
        kind_nl: Tensor<2, Int>,
        voice_nl: Tensor<2, Int>,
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
        let e_mel = self.embed_voice(voice_nl, instr_nl, group_nl)
            + self.pitch.forward(pitch_nl)
            + self.pc.forward(pc_nl)
            + self.oct.forward(oct_nl)
            + e_dur;
        let e_drum = self.drum.forward(drum_nl);
        let e_tempo = self.tempo.forward(tempo_nl);
        let e_kit = self.kit.forward(kit_nl);

        e_kind + e_mel * mel_m + e_drum * drum_m + e_tempo * tempo_m + e_kit * kit_m
    }

    /// Embed one batch of discrete [`Event`] values (one per row) into `[b, 1, d_inner]`.
    ///
    /// `roster` gives the instrument of each melodic voice.
    pub fn embed_events_batch(&self, events: &[Event], roster: &Roster, device: &Device) -> Tensor<3> {
        let b = events.len();
        let plain = device.clone().inner();
        let mut kind = vec![0i32; b];
        let mut voice = vec![0i32; b];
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
                    voice: v,
                    pitch: p,
                    duration,
                } => {
                    let instrument = roster
                        .program(v)
                        .expect("a melodic event must name an active roster voice");
                    voice[row] = v as i32;
                    instr[row] = instrument as i32;
                    group[row] = MELODIC_GROUPS[instrument as usize] as i32;
                    pitch[row] = p as i32;
                    pc[row] = (p as usize % PITCH_CLASS_BINS) as i32;
                    oct[row] = (p as usize / PITCH_CLASS_BINS) as i32;
                    dur[row] = duration as i32;
                }
                Event::Drum { key } => {
                    drum[row] = key as i32;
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
            mk(voice),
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

    /// Return the voice key `E_voice + E_instr + E_group` for `[n, l]` indices.
    ///
    /// The voice head scores this key, and the melodic embedding and the pitch conditioning add
    /// it.
    pub fn embed_voice(
        &self,
        voice_nl: Tensor<2, Int>,
        instr_nl: Tensor<2, Int>,
        group_nl: Tensor<2, Int>,
    ) -> Tensor<3> {
        self.voice.forward(voice_nl) + self.instr.forward(instr_nl) + self.group.forward(group_nl)
    }

    /// Return the voice keys `[b, v, d_inner]` of the roster in each row.
    pub fn roster_keys(&self, instr_bv: Tensor<2, Int>, group_bv: Tensor<2, Int>) -> Tensor<3> {
        let [b, _v] = instr_bv.dims();
        let voice_bv = voice_index_tensor(b, &instr_bv.device());
        self.embed_voice(voice_bv, instr_bv, group_bv)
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
    /// Voice pointer query (`d_inner -> d_inner`), scored against each voice key.
    pub voice_query: Linear,
    /// Voice key conditioning map into the pitch head (`d_inner -> d_inner`).
    pub cond_voice: Linear,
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
    /// Tempo bin projection (`d_inner -> 48`).
    pub tempo_head: Linear,
    /// Drum kit projection (`d_inner -> 7`).
    pub kit_head: Linear,
    /// Roster projection (`d_inner -> 115`): one instrument index or `End`.
    pub roster_head: Linear,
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
    /// Compute voice pointer logits `[b, j, v]` from decoder states `u_bjd` (`[b, j, d_inner]`).
    ///
    /// `keys_bvd` holds the voice keys of each row, and `active_bv` masks the inactive voices to
    /// a large negative logit.
    pub fn voice_logits(
        &self,
        u_bjd: &Tensor<3>,
        keys_bvd: &Tensor<3>,
        active_bv: &Tensor<2, Bool>,
    ) -> Tensor<3> {
        let [b, j, d] = u_bjd.dims();
        let q_bjd = self.voice_query.forward(u_bjd.clone());
        // Scale by 1/sqrt(d) so the dot products of width d stay in the softmax range in f16.
        let logits_bjv =
            q_bjd.matmul(keys_bvd.clone().swap_dims(1, 2)) * (1.0 / (d as f32).sqrt());
        let inactive_bjv = active_bv
            .clone()
            .bool_not()
            .reshape([b, 1, MAX_VOICES])
            .expand([b, j, MAX_VOICES]);
        logits_bjv.mask_fill(inactive_bjv, INACTIVE_VOICE_LOGIT)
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

    /// Compute single-slot voice logits `[b, v]` against the voice keys `keys_bvd`.
    pub fn voice_logits_2d(
        &self,
        u_bd: &Tensor<2>,
        keys_bvd: &Tensor<3>,
        active_bv: &Tensor<2, Bool>,
    ) -> Tensor<2> {
        let [b, d] = u_bd.dims();
        self.voice_logits(&u_bd.clone().reshape([b, 1, d]), keys_bvd, active_bv)
            .reshape([b, MAX_VOICES])
    }

    /// Compute single-slot melodic pitch logits `[b, 128]` and conditioned state `[b, d_inner]`.
    ///
    /// Row `i` conditions on voice `voice_b[i]` of `roster`.
    pub fn pitch_logits_2d(
        &self,
        u_bd: &Tensor<2>,
        voice_b: &[u8],
        roster: &Roster,
        embed: &EventEmbed,
    ) -> (Tensor<2>, Tensor<2>) {
        let [b, d] = u_bd.dims();
        let device = u_bd.device();
        let instr_of = |v: u8| {
            roster
                .program(v)
                .expect("the pitch head needs an active roster voice")
        };
        let voice_i: Vec<i32> = voice_b.iter().map(|&v| v as i32).collect();
        let instr_i: Vec<i32> = voice_b.iter().map(|&v| instr_of(v) as i32).collect();
        let group_i: Vec<i32> = voice_b
            .iter()
            .map(|&v| MELODIC_GROUPS[instr_of(v) as usize] as i32)
            .collect();
        let e_b1d = embed.embed_voice(
            int_tensor_2d(voice_i, b, 1, &device),
            int_tensor_2d(instr_i, b, 1, &device),
            int_tensor_2d(group_i, b, 1, &device),
        );
        let u_p_b1d = self
            .pitch_norm
            .forward(u_bd.clone().reshape([b, 1, d]) + self.cond_voice.forward(e_b1d));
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

    /// Compute single-slot tempo logits `[b, 48]`.
    pub fn tempo_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.tempo_head.forward(u_bd.clone())
    }

    /// Compute single-slot drum kit logits `[b, 7]`.
    pub fn kit_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.kit_head.forward(u_bd.clone())
    }

    /// Compute single-position roster logits `[b, 115]` (instrument index or `End`).
    pub fn roster_logits_2d(&self, u_bd: &Tensor<2>) -> Tensor<2> {
        self.roster_head.forward(u_bd.clone())
    }
}

/// Optional projections of the deterministic causal musical context into `d_inner`.
#[derive(Module, Debug)]
pub struct ContextProj {
    /// Active 128-pitch harmony projection (`128 -> d_inner`).
    pub harmony: Option<Linear>,
    /// Active voice projection (`16 -> d_inner`).
    pub voices: Option<Linear>,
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
        if let Some(proj) = &self.voices {
            add_part(proj.forward(ctx_ns.clone().narrow(
                1,
                CTX_VOICE_OFFSET,
                VOICE_CONTEXT_DIM,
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
    /// Learned marker of the roster step in the encoder summary and the roster decoder
    /// (`[d_inner]`).
    pub roster_token: Param<Tensor<1>>,
    /// Optional style-tier embedding table (`(num_style_tiers + 1) × d_inner`).
    pub style_embed: Option<Embedding>,
    /// Optional causal musical context projections for the slice encoder.
    pub enc_ctx: ContextProj,
    /// Bidirectional intra-slice encoder blocks.
    pub enc_layers: Vec<TransformerBlock>,
    /// Final RMSNorm of the slice encoder.
    pub enc_norm: RmsNorm,
    /// Projection from encoder width `d_inner` to Mamba-3 width `d_model`.
    pub enc_to_model: Linear,
    /// Optional dropout at temporal stack entry and exit during training.
    pub temporal_dropout: Option<Dropout>,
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
    /// Learned positional embeddings of the roster decoder (`[MAX_VOICES, d_inner]`).
    pub roster_pos_embed: Param<Tensor<2>>,
    /// Causal intra-slice decoder blocks, shared with the roster decoder.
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

    /// Return the embedded style vector `[b, 1, d_inner]` when style conditioning is active.
    fn style_vec_batch(&self, style_tier_b: &Tensor<1, Int>) -> Option<Tensor<3>> {
        let emb = self.style_embed.as_ref()?;
        let [b] = style_tier_b.dims();
        Some(emb.forward(style_tier_b.clone().reshape([b, 1])))
    }

    /// Return the embedded style vector `[b, 1, d_inner]` for a single tier across `b` rows.
    fn style_vec_opt(&self, tier: Option<u8>, b: usize, device: &Device) -> Option<Tensor<3>> {
        let emb = self.style_embed.as_ref()?;
        let idx = style_tier_index(tier);
        let t_b1 = int_tensor_2d(vec![idx; b], b, 1, device);
        Some(emb.forward(t_b1))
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
                batch.ev_voice_bmk.clone().reshape([n, k]),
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
        if let Some(style_b1d) = self.style_vec_batch(&batch.style_tier_b) {
            let style_n1d = style_b1d
                .reshape([b, 1, 1, d])
                .expand([b, m, 1, d])
                .reshape([n, 1, d]);
            summary_n1d = summary_n1d + style_n1d;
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

        // The roster step replaces the empty slice at position 0.
        let s_bmd = if batch.roster_step {
            let r_b1d = self.encode_roster(batch);
            if m > 1 {
                Tensor::cat(vec![r_b1d, s_bmd.narrow(1, 1, m - 1)], 1)
            } else {
                r_b1d
            }
        } else {
            s_bmd
        };
        san(&s_bmd);
        s_bmd
    }

    /// Return the voice keys `[b, v, d_inner]` of the roster in each row of `batch`.
    fn batch_roster_keys(&self, batch: &SliceBatch) -> Tensor<3> {
        self.event_embed
            .roster_keys(batch.roster_instr_bv.clone(), batch.roster_group_bv.clone())
    }

    /// Encode the roster step of each row of `batch` into `[b, 1, d_model]`.
    ///
    /// The encoder reads `[cls + roster_token + E_delta(0) + context, voice keys]`, with the
    /// inactive voices masked.
    fn encode_roster(&self, batch: &SliceBatch) -> Tensor<3> {
        let b = batch.batch_size;
        let d = self.d_inner;
        let keys_bvd = self.batch_roster_keys(batch);
        let cls_b1d = (self.cls_token.val() + self.roster_token.val())
            .reshape([1, 1, d])
            .expand([b, 1, d]);
        let delta_b1d = self
            .delta_embed
            .forward(batch.delta_bm.clone().narrow(1, 0, 1));
        let mut summary_b1d = cls_b1d + delta_b1d;
        let ctx_bs = batch
            .context_bms
            .clone()
            .narrow(1, 0, 1)
            .reshape([b, SLICE_CONTEXT_DIM]);
        if let Some(ctx_b1d) = self.enc_ctx.forward(&ctx_bs, d) {
            summary_b1d = summary_b1d + ctx_b1d;
        }
        if let Some(style_b1d) = self.style_vec_batch(&batch.style_tier_b) {
            summary_b1d = summary_b1d + style_b1d;
        }
        let mut x_bld = Tensor::cat(vec![summary_b1d, keys_bvd], 1);
        let cls_unmasked_b1 = Tensor::<2, Bool>::from_data(
            TensorData::new(vec![false; b], [b, 1]),
            &batch.roster_active_bv.device(),
        );
        let key_pad_bl = Tensor::cat(
            vec![cls_unmasked_b1, batch.roster_active_bv.clone().bool_not()],
            1,
        );
        for layer in &self.enc_layers {
            x_bld = layer.forward(x_bld, Some(key_pad_bl.clone()));
        }
        let cls_out_bd = self.enc_norm.forward(x_bld.narrow(1, 0, 1).reshape([b, d]));
        let s_bd = self.enc_to_model.forward(cls_out_bd);
        let d_model = s_bd.dims()[1];
        s_bd.reshape([b, 1, d_model])
    }

    /// Run the causal roster decoder over a teacher-forced prefix and return `[b, j, d_inner]`.
    ///
    /// `h_bd` is the temporal context that predicts the roster step. `prefix_bjd` holds the voice
    /// keys of the first `j - 1` voices (`None` when `j = 1`). `style_tier_b` supplies per-row
    /// style indices when present, or unconditioned when `None`. Output position `i` predicts voice
    /// `i` or `End`.
    pub fn roster_decoder_hidden(
        &self,
        h_bd: &Tensor<2>,
        prefix_bjd: Option<Tensor<3>>,
        style_tier_b: Option<&Tensor<1, Int>>,
    ) -> Tensor<3> {
        let [b, _d_model] = h_bd.dims();
        let d = self.d_inner;
        let mut ctx_b1d = self.model_to_dec.forward(h_bd.clone()).reshape([b, 1, d])
            + self.roster_token.val().reshape([1, 1, d]).expand([b, 1, d]);
        let style = match style_tier_b {
            Some(tiers) => self.style_vec_batch(tiers),
            None => self.style_vec_opt(None, b, &h_bd.device()),
        };
        if let Some(style_b1d) = style {
            ctx_b1d = ctx_b1d + style_b1d;
        }
        let seq_bjd = match prefix_bjd {
            Some(prefix) => Tensor::cat(vec![ctx_b1d, prefix], 1),
            None => ctx_b1d,
        };
        let len = seq_bjd.dims()[1];
        assert!(len <= MAX_VOICES, "roster decoder length ({len}) exceeds MAX_VOICES");
        let pos_bjd = self
            .roster_pos_embed
            .val()
            .narrow(0, 0, len)
            .reshape([1, len, d])
            .expand([b, len, d]);
        let mut u_bjd = seq_bjd + pos_bjd;
        for layer in &self.dec_layers {
            u_bjd = layer.forward(u_bjd, None);
        }
        self.dec_norm.forward(u_bjd)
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
        let mut s_bmd = self.encode_slices_with_embs(inputs, ev_bmkd);
        if let Some(drop) = &self.temporal_dropout {
            s_bmd = drop.forward(s_bmd);
        }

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
        let mut h_bmd = self.norm_f.forward(x_bmd);
        if let Some(drop) = &self.temporal_dropout {
            h_bmd = drop.forward(h_bmd);
        }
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
        let keys_bvd = self.batch_roster_keys(targets);

        // The roster decoder reads the context before the roster step and the true voice keys.
        let roster_bvc = dec_targets.roster.as_ref().map(|_| {
            let d_model = h_bmd.dims()[2];
            let h0_bd = h_bmd.clone().narrow(1, 0, 1).reshape([b, d_model]);
            let prefix_bjd = keys_bvd.clone().narrow(1, 0, MAX_VOICES - 1);
            let u_bvd =
                self.roster_decoder_hidden(&h0_bd, Some(prefix_bjd), Some(&targets.style_tier_b));
            self.heads.roster_head.forward(u_bvd)
        });

        let h_dec_n1d = self.model_to_dec.forward(h_bmd).reshape([n, 1, d]);
        let delta_n1d = self
            .delta_embed
            .forward(targets.delta_bm.clone().reshape([n, 1]));
        let mut ctx_n1d = h_dec_n1d + delta_n1d;
        let dec_ctx_ns = targets.context_bms.clone().reshape([n, SLICE_CONTEXT_DIM]);
        if let Some(extra_n1d) = self.dec_ctx.forward(&dec_ctx_ns, d) {
            ctx_n1d = ctx_n1d + extra_n1d;
        }
        if let Some(style_b1d) = self.style_vec_batch(&targets.style_tier_b) {
            let style_n1d = style_b1d
                .reshape([b, 1, 1, d])
                .expand([b, m, 1, d])
                .reshape([n, 1, d]);
            ctx_n1d = ctx_n1d + style_n1d;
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
        let voice_nlc = self
            .heads
            .voice_logits(
                &u_nld.clone().reshape([b, m * l, d]),
                &keys_bvd,
                &targets.roster_active_bv,
            )
            .reshape([n, l, MAX_VOICES]);

        let e_voice_nld = self.event_embed.embed_voice(
            dec_targets.voice_bml.clone().reshape([n, l]),
            dec_targets.instr_bml.clone().reshape([n, l]),
            dec_targets.group_bml.clone().reshape([n, l]),
        );
        let u_pitch_nld = self
            .heads
            .pitch_norm
            .forward(u_nld.clone() + self.heads.cond_voice.forward(e_voice_nld));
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

        let tempo_nlc = self.heads.tempo_head.forward(u_nld.clone());
        let kit_nlc = self.heads.kit_head.forward(u_nld);

        SliceLogits {
            delta_bmc,
            kind_nlc,
            voice_nlc,
            pitch_nlc,
            dur_nlc,
            drum_nlc,
            tempo_nlc,
            kit_nlc,
            roster_bvc,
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
        style_tier: Option<u8>,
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
        if let Some(style_b1d) = self.style_vec_opt(style_tier, b, &h_bd.device()) {
            ctx_b1d = ctx_b1d + style_b1d;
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
    /// Inputs are steps `batch[0..seq - 1]`. Targets are steps `batch[1 - primed..seq]`. Start
    /// latents fire on a window that opens with the roster step. Then the last start latent
    /// predicts the roster, and the roster step predicts slice 0.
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
