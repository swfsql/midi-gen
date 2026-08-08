//! The **io autoregressor**: one Mamba-3 stack that reads a whole globally-aligned tick
//! (all 16 lanes' stacked io) and predicts the **next** tick's io logits.
//!
//! This is the whole model — there is no auto-encoder, no latent `z`, no codebook. The
//! stacked event representation (see `song::note_sequence`) *is* the command grammar: a
//! musical step where `c` fingers change is serialized into `c` ticks, one change each, so
//! the per-tick prediction problem is small and the factored output heads (per-finger
//! gate×key, restrike, instrument, stack) can be sampled independently without a joint
//! chord distribution.
//!
//! ```text
//! P_t[ch] = E_key(io_t[ch])                                  # shared key alphabet   → f_io
//! u_t[ch] = lane_in(P_t[ch])                                 # shared lane alphabet  → d_l
//! x       = RmsNorm( mamba( in_proj([u_t[0] … u_t[15] | clock_t]) ) )
//! q_t[ch] = lane_out(early_out_proj(x)[ch])                                          → f_io
//! g_tmp, g_copy = σ(path_gate_proj(x))                       # 2 × 16 × (fingers+2), init-open
//! g_sil[ch]     = σ(sil_proj(P_t[ch]))                       # memoryless per-finger veto
//! copy_t[ch]    = β ⊙ logit_view(io_t[ch])  [+ expand_nobias(combiner(P_t[ch]))]
//! y_t[ch] = g_sil ⊙ ( g_tmp ⊙ expand(q_t[ch]) + g_copy ⊙ copy_t[ch] )  [+ prev_to_out(P_t[ch])]
//! ```
//!
//! **Three alphabets are shared, so nothing is learned 16× or 8× over.** The key
//! embedding/readout is shared across fingers *and* lanes (pitch structure learned once);
//! `lane_in`/`lane_out` are shared across the 16 lanes (a lane-invariant io alphabet), with
//! lane identity carried by `in_proj`/`early_out_proj`'s per-lane columns.
//!
//! **The rim copy is load-bearing, not an optimization.** One `d_model` vector must serve
//! all 16 lanes; it can only do so because holds and freezes cost nothing. The io tick is a
//! hard 0/1 vector in exactly the logits' layout, so "the next tick repeats this one" is a
//! *fixed* affine map ([`logit_view`]) scaled by a learnable per-slot `β` — not something
//! the temporal path has to learn. From step 0 the model holds correctly and the temporal
//! path owes only the transition deltas. Watch `acc_changed_*`, never the hold-inflated
//! all-tick rate (see `regression::JointMetrics`).

use crate::song::clock::{ClockConfig, cat_clock3};
use crate::song::instruments::{DRUM_PROGRAMS, NON_DRUM_PROGRAMS};
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn_mamba::modules::LayersBuilder;
use burn_mamba::prelude::*;

pub mod regression;

/// Init-open gate bias: `sigmoid(4) ≈ 0.982`, so a freshly-initialized gate is ~open and
/// training learns to *close* it.
pub(crate) const GATE_OPEN_BIAS: f32 = 4.0;

/// How many MIDI channels ("lanes") the model reads and writes per tick. Fixed by MIDI.
pub const LANES: usize = 16;

#[derive(Config, Debug)]
pub struct IoArConfig {
    /// Number of [`Mamba3`] layers.
    pub n_layer: usize,
    /// Configuration for each [`Mamba3`] block.
    pub mamba_block: Mamba3Config,

    // ---- per-lane io layout (mirrors `IoConfig`; set via [`Self::with_io_layout`]) ----
    #[config(default = 8)]
    pub note_on_fingers: usize,
    #[config(default = 129)]
    pub note_on_bins: usize,
    #[config(default = "1 + NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len()")]
    pub instrument_bins: usize,
    #[config(default = 1)]
    pub stack_bins: usize,

    /// Synthetic positional clock concatenated onto the per-tick input (adds
    /// [`ClockConfig::dim`] columns to `in_proj`). The clock advances once per musical
    /// step — a stack freezes it (see `song::clock::ClockCursor`).
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,

    /// **Shared key alphabet** across fingers *and* lanes. With `Some(d_k)`, each finger's
    /// 128 key channels are compressed through one bias-free `Linear(keys → d_k)` on the
    /// input and read back through one `Linear(d_k → keys)` (per-key bias) on the output,
    /// so "key k" is learned once from every finger of every lane instead of `16 × fingers`
    /// times. The per-finger rest bin and the restrike/instrument/stack tails stay dense.
    /// `None` = dense projections. NOT record-compatible across the switch.
    #[config(default = "None")]
    pub key_factor_dim: Option<usize>,

    /// **Shared lane alphabet** on the input rim: with `Some(d_l)`, one bias-free
    /// `Linear(factored_io_dim → d_l)` embeds *every* lane's tick before `in_proj`. All 16
    /// slots speak the same io language, so the alphabet is lane-invariant by construction;
    /// lane identity is carried by `in_proj`'s per-lane columns. `None` = dense (each lane
    /// feeds `in_proj` its full factored width).
    #[config(default = "None")]
    pub lane_factor_dim: Option<usize>,

    /// Output-rim analogue of [`Self::lane_factor_dim`]: `early_out_proj` emits 16
    /// per-lane *queries* of width `d_q` and one shared `Linear(d_q → factored_io_dim)`
    /// maps every query back to io. `None` = dense.
    #[config(default = "None")]
    pub lane_out_dim: Option<usize>,

    /// **Structural rim copy** — "the next tick repeats this one", for free. The input io
    /// tick already lives in the logits' layout, so the copy path is the fixed
    /// [`logit_view`] affine times a learnable per-slot `β` (per finger + instrument +
    /// stack), gated by `g_copy`. Holds and freezes — the overwhelming majority of
    /// channel-ticks — are then correct from step 0 and the temporal path only owes the
    /// transition deltas. Turning this off makes the temporal path re-derive identity
    /// through state (the pre-rim behaviour). NOT record-compatible with `false`.
    #[config(default = true)]
    pub prev_copy: bool,

    /// Initial value of the copy path's per-slot `β`. Sets how sharp the "same again"
    /// prediction starts: a gate reads `σ(±β)`, a key softmax puts `e^β/(e^β + 127)` on the
    /// held key (≈0.76 at 6.0). Trainable — this is only the starting point.
    #[config(default = 6.0)]
    pub copy_scale_init: f32,

    /// Add a learnable **delta** on top of the structural copy: a zero-init
    /// `Linear(factored → factored)` (shared over lanes) whose output is expanded through
    /// the shared key readout *without* its per-key bias (the temporal path adds `b_k`
    /// once). Starts as an exact no-op. Requires [`Self::prev_copy`].
    #[config(default = false)]
    pub copy_combiner: bool,

    /// **Memoryless silence veto**: a per-finger `σ(Linear(factored_io → fingers))` read
    /// from the *input tick* (not from state) multiplying the combined rim output, so a
    /// silent previous tick can suppress both temporal hallucination and copy persistence
    /// without spending state. Instrument/stack tails are left ungated (the instrument
    /// persists through rests; the stack bit is a per-tick flag). Init-open.
    #[config(default = true)]
    pub silence_gate: bool,

    /// Always-on bias-free `Linear(factored_io → io)` skip from the input tick straight to
    /// the logits, added outside the gates. Overlaps the copy path; default off.
    #[config(default = false)]
    pub prev_to_out: bool,

    /// Diagnostic: bypass the temporal stack entirely, predicting the next tick from the
    /// current one with the memoryless rim alone (copy + skip). The "can a stateless
    /// copy+delta model do it?" baseline. Requires [`Self::prev_to_out`].
    #[config(default = false)]
    pub bypass: bool,
}

impl IoArConfig {
    /// Adopt the per-lane io layout from the data-side [`IoConfig`] — the single source of
    /// truth. Called at launch so the two configs can never drift.
    pub fn with_io_layout(self, io: &IoConfig) -> Self {
        self.with_note_on_fingers(io.note_on_fingers)
            .with_note_on_bins(io.note_on_bins)
            .with_instrument_bins(io.instrument_bins)
            .with_stack_bins(io.stack_width())
    }

    /// Keys per finger (the note-on classes minus the rest sentinel), canonically 128.
    pub const fn keys(&self) -> usize {
        self.note_on_bins - 1
    }

    /// One lane's io width: `[note_on (fingers·bins) | restrike (fingers) | instrument |
    /// stack]`. Must equal [`IoConfig::io_dim`].
    pub const fn io_dim(&self) -> usize {
        self.note_on_fingers * self.note_on_bins
            + self.note_on_fingers
            + self.instrument_bins
            + self.stack_bins
    }

    /// The tail after the note-on segment: `restrike | instrument | stack`, which the key
    /// factorization passes through untouched.
    pub const fn tail_dim(&self) -> usize {
        self.note_on_fingers + self.instrument_bins + self.stack_bins
    }

    /// One lane's width in the **factored** view: per finger `1 (rest) + d_k` instead of
    /// `1 + keys` when the key alphabet is on; identity otherwise.
    pub fn factored_io_dim(&self) -> usize {
        match self.key_factor_dim {
            Some(d_k) => {
                assert!(
                    d_k >= 1 && d_k < self.keys(),
                    "key_factor_dim must compress the key alphabet (1 ≤ d_k < keys = {})",
                    self.keys(),
                );
                self.note_on_fingers * (1 + d_k) + self.tail_dim()
            }
            None => self.io_dim(),
        }
    }

    /// Per-lane width `in_proj` reads (before the clock columns).
    pub fn lane_in_dim(&self) -> usize {
        self.lane_factor_dim
            .unwrap_or_else(|| self.factored_io_dim())
    }

    /// Per-lane query width `early_out_proj` emits.
    pub fn lane_query_dim(&self) -> usize {
        self.lane_out_dim.unwrap_or_else(|| self.factored_io_dim())
    }

    /// How many gate slots one lane needs: one per finger (broadcast over its key bins and
    /// its restrike bit) + one for the instrument tail + one for the stack bit.
    pub const fn gate_slots(&self) -> usize {
        self.note_on_fingers + 2
    }
}

#[derive(Module, Debug)]
pub struct IoAr {
    /// Shared key embedding `E: Linear(keys → d_k)` (bias-free), applied to every finger of
    /// every lane. `None` under the dense layout.
    pub key_embed: Option<Linear>,
    /// Shared key readout `E': Linear(d_k → keys)` (per-key bias). Untied from `key_embed`.
    pub key_unembed: Option<Linear>,
    /// Shared per-lane input embedding (see [`IoArConfig::lane_factor_dim`]).
    pub lane_in: Option<Linear>,
    /// Shared per-lane output map (see [`IoArConfig::lane_out_dim`]).
    pub lane_out: Option<Linear>,
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub norm_f: RmsNorm,
    pub early_out_proj: Linear,
    /// Rim path gates (`d_model → 2·16·gate_slots`, init-open): first half gates the
    /// temporal content, second half the copy path. The state emits the
    /// temporal-vs-copy *decision*; the copy *content* is memoryless.
    pub path_gate_proj: Option<Linear>,
    /// The copy path's per-slot scale `β` `[gate_slots]` (see [`IoArConfig::prev_copy`]).
    pub copy_scale: Option<Param<Tensor<1>>>,
    /// Optional zero-init learned delta on the copy path (see
    /// [`IoArConfig::copy_combiner`]).
    pub combiner: Option<Linear>,
    /// Optional memoryless silence veto (see [`IoArConfig::silence_gate`]).
    pub sil_proj: Option<Linear>,
    /// Optional always-on input→logits skip (see [`IoArConfig::prev_to_out`]).
    pub prev_out: Option<Linear>,
    // io layout, carried so the forward can slice/broadcast without the config.
    pub fingers: usize,
    pub bins: usize,
    pub instrument_bins: usize,
    pub stack_bins: usize,
    pub bypass: bool,
}

impl IoArConfig {
    pub fn init(&self, device: &Device) -> IoAr {
        let d_model = self.mamba_block.d_model;
        let keys = self.keys();
        let f_io = self.factored_io_dim();
        let d_l = self.lane_in_dim();
        let d_q = self.lane_query_dim();
        let slots = self.gate_slots();

        let key_embed = self
            .key_factor_dim
            .map(|d_k| LinearConfig::new(keys, d_k).with_bias(false).init(device));
        let key_unembed = self
            .key_factor_dim
            .map(|d_k| LinearConfig::new(d_k, keys).with_bias(true).init(device));
        let lane_in = self
            .lane_factor_dim
            .map(|d_l| LinearConfig::new(f_io, d_l).with_bias(false).init(device));
        let lane_out = self
            .lane_out_dim
            .map(|d_q| LinearConfig::new(d_q, f_io).with_bias(true).init(device));

        // Both rim paths are gated from the LAST Mamba layer's output; init-open, so from
        // step 0 the structural copy already contributes (holds are right immediately) and
        // training learns to CLOSE a path where it should not contribute.
        let (path_gate_proj, copy_scale) = if self.prev_copy {
            let mut gate = LinearConfig::new(d_model, 2 * LANES * slots)
                .with_bias(true)
                .init(device);
            let bias = Tensor::<1>::ones([2 * LANES * slots], device).mul_scalar(GATE_OPEN_BIAS);
            gate.bias = Some(Param::from_tensor(bias));
            let scale = Param::from_tensor(
                Tensor::<1>::ones([slots], device).mul_scalar(self.copy_scale_init),
            );
            (Some(gate), Some(scale))
        } else {
            (None, None)
        };
        let combiner = (self.copy_combiner).then(|| {
            assert!(
                self.prev_copy,
                "copy_combiner is a delta ON the structural copy path (prev_copy)"
            );
            LinearConfig::new(f_io, f_io)
                .with_initializer(Initializer::Zeros)
                .init(device)
        });
        let sil_proj = self.silence_gate.then(|| {
            let mut lin = LinearConfig::new(f_io, self.note_on_fingers)
                .with_bias(true)
                .init(device);
            let bias = Tensor::<1>::ones([self.note_on_fingers], device).mul_scalar(GATE_OPEN_BIAS);
            lin.bias = Some(Param::from_tensor(bias));
            lin
        });
        let prev_out = (self.prev_to_out || self.bypass).then(|| {
            LinearConfig::new(f_io, self.io_dim())
                .with_bias(false)
                .init(device)
        });
        assert!(
            !self.bypass || self.prev_to_out,
            "bypass predicts from the memoryless rim alone, so it needs prev_to_out"
        );

        IoAr {
            key_embed,
            key_unembed,
            lane_in,
            lane_out,
            in_proj: LinearConfig::new(LANES * d_l + self.clock.dim(), d_model)
                .with_bias(true)
                .init(device),
            layers: LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
                .init(device),
            norm_f: RmsNormConfig::new(d_model).init(device),
            early_out_proj: LinearConfig::new(d_model, LANES * d_q)
                .with_bias(true)
                .init(device),
            path_gate_proj,
            copy_scale,
            combiner,
            sil_proj,
            prev_out,
            fingers: self.note_on_fingers,
            bins: self.note_on_bins,
            instrument_bins: self.instrument_bins,
            stack_bins: self.stack_bins,
            bypass: self.bypass,
        }
    }
}

/// Fold the lane axis into the batch axis: `[b, seq, lanes·width] → [b·lanes, seq, width]`.
///
/// Every loss head and metric in [`regression`] (and in `crate::loss`) is written against
/// `[batch, sequence, *]` and is per-(batch, tick), so folding lanes into the batch is
/// exactly "score all 16 lanes with the same heads" — no per-lane loop, no head changes.
/// Used for the io logits/targets (`width = io_dim`), the per-lane loss weight
/// (`width = 1`) and the collection masks (`width = 12`).
pub fn fold_lanes(x: Tensor<3>, width: usize) -> Tensor<3> {
    let [b, seq, total] = x.dims();
    assert_eq!(
        0,
        total % width,
        "fold_lanes: {total} is not a whole number of {width}-wide lanes"
    );
    let lanes = total / width;
    x.reshape([b, seq, lanes, width])
        .swap_dims(1, 2)
        .reshape([b * lanes, seq, width])
}

/// Flatten `[b, seq, lanes·width]` into one row per (batch, tick, lane): `[b·seq·lanes,
/// width]`. Row-major, so lanes stay contiguous within a tick — the same order the aligned
/// grid is written in (`[t][ch][io]`), which is what makes [`unflatten_rows`] the exact
/// inverse.
fn flatten_rows(x: Tensor<3>, width: usize) -> Tensor<2> {
    let [b, seq, total] = x.dims();
    assert_eq!(0, total % width);
    x.reshape([b * seq * (total / width), width])
}

/// Inverse of [`flatten_rows`].
fn unflatten_rows(x: Tensor<2>, b: usize, seq: usize, lanes: usize) -> Tensor<3> {
    let [_rows, width] = x.dims();
    x.reshape([b, seq, lanes * width])
}

/// Compress each finger's key block through the shared key embedding `E` (identity when
/// `embed` is `None`): `[rows, fingers·bins | tail] → [rows, fingers·(1+d_k) | tail]`. The
/// per-finger rest bin and the restrike/instrument/stack tail pass through untouched.
fn embed_keys_rows(embed: Option<&Linear>, fingers: usize, bins: usize, x: Tensor<2>) -> Tensor<2> {
    let Some(embed) = embed else {
        return x;
    };
    let [rows, width] = x.dims();
    let keys = bins - 1;
    let [_keys, d_k] = embed.weight.dims();
    let head = x.clone().narrow(1, 0, fingers * bins);
    let tail = x.narrow(1, fingers * bins, width - fingers * bins);
    let head = head.reshape([rows * fingers, bins]);
    let rest = head.clone().narrow(1, 0, 1); // per-finger rest bin, kept dense
    // shared alphabet: the same E embeds every finger of every lane (onset one-hot,
    // Phase-B held key, or all-zeros before the finger's first strike).
    let emb = embed.forward(head.narrow(1, 1, keys));
    let head = Tensor::cat(vec![rest, emb], 1).reshape([rows, fingers * (1 + d_k)]);
    Tensor::cat(vec![head, tail], 1)
}

/// Expand the factored per-lane output back to full io logits through the shared key
/// readout (identity when `unembed` is `None`): per finger `[rest | query(d_k)] → [rest |
/// keys]` with `logits[f, k] = q_f · E'_k (+ b_k)`. `bias = false` drops `b_k` — the
/// temporal path adds it once, the copy delta is additive on top.
fn expand_keys_rows(
    unembed: Option<&Linear>,
    fingers: usize,
    bins: usize,
    y: Tensor<2>,
    bias: bool,
) -> Tensor<2> {
    let Some(unembed) = unembed else {
        return y;
    };
    let [rows, width] = y.dims();
    let [d_k, keys] = unembed.weight.dims();
    let head_w = fingers * (1 + d_k);
    let head = y
        .clone()
        .narrow(1, 0, head_w)
        .reshape([rows * fingers, 1 + d_k]);
    let tail = y.narrow(1, head_w, width - head_w);
    let rest = head.clone().narrow(1, 0, 1); // per-finger rest/gate logit, kept dense
    let q = head.narrow(1, 1, d_k);
    let k = if bias {
        unembed.forward(q)
    } else {
        q.matmul(unembed.weight.val())
    };
    assert_eq!([rows * fingers, keys], k.dims());
    let note_on = Tensor::cat(vec![rest, k], 1).reshape([rows, fingers * bins]);
    Tensor::cat(vec![note_on, tail], 1)
}

impl IoAr {
    /// One lane's io width (full, expanded).
    fn io_dim(&self) -> usize {
        self.fingers * self.bins + self.fingers + self.instrument_bins + self.stack_bins
    }

    fn embed_keys_rows(&self, x: Tensor<2>) -> Tensor<2> {
        embed_keys_rows(self.key_embed.as_ref(), self.fingers, self.bins, x)
    }

    fn expand_keys_rows(&self, y: Tensor<2>, bias: bool) -> Tensor<2> {
        expand_keys_rows(self.key_unembed.as_ref(), self.fingers, self.bins, y, bias)
    }

    /// Broadcast one lane's `[rows, gate_slots]` gate vector to its full io width: each
    /// finger's scalar over its key bins **and** its restrike bit, then one scalar over the
    /// instrument tail and one over the stack bit — the io layout order.
    fn gate_slice_rows(&self, g: Tensor<2>) -> Tensor<2> {
        let [rows, slots] = g.dims();
        let f = self.fingers;
        assert_eq!(f + 2, slots);
        let gf = g.clone().narrow(1, 0, f);
        let note_on = gf
            .clone()
            .reshape([rows, f, 1])
            .expand([rows, f, self.bins])
            .reshape([rows, f * self.bins]);
        let instr = g
            .clone()
            .narrow(1, f, 1)
            .expand([rows, self.instrument_bins]);
        let stack = g.narrow(1, f + 1, 1).expand([rows, self.stack_bins]);
        Tensor::cat(vec![note_on, gf, instr, stack], 1)
    }

    /// The **memoryless silence veto** at full io width (see
    /// [`IoArConfig::silence_gate`]): per-finger sigmoid from the input tick's factored
    /// embedding, broadcast over each finger's bins + restrike bit; instrument and stack
    /// tails pinned to `1`. `None` when the gate is disabled.
    fn silence_gate_rows(&self, p: &Tensor<2>) -> Option<Tensor<2>> {
        let proj = self.sil_proj.as_ref()?;
        let [rows, _] = p.dims();
        let device = p.device();
        let g = burn::tensor::activation::sigmoid(proj.forward(p.clone())); // [rows, fingers]
        let note_on = g
            .clone()
            .reshape([rows, self.fingers, 1])
            .expand([rows, self.fingers, self.bins])
            .reshape([rows, self.fingers * self.bins]);
        let instr = Tensor::<2>::ones([rows, self.instrument_bins], &device);
        let stack = Tensor::<2>::ones([rows, self.stack_bins], &device);
        Some(Tensor::cat(vec![note_on, g, instr, stack], 1))
    }

    /// The **structural copy** logits: the input io tick reinterpreted as "predict this
    /// same tick again", scaled by the learnable per-slot `β`. See [`logit_view`].
    fn copy_rows(&self, io: Tensor<2>) -> Tensor<2> {
        let scale = self
            .copy_scale
            .as_ref()
            .expect("the copy path requires copy_scale (prev_copy)");
        let view = logit_view(
            io,
            self.fingers,
            self.bins,
            self.instrument_bins,
            self.stack_bins,
        );
        let beta = self.gate_slice_rows(scale.val().unsqueeze_dim::<2>(0)); // [1, io]
        view * beta
    }

    /// The full output rim for one flattened batch of lane-ticks.
    ///
    /// `x` is the last Mamba layer's (normed) output `[b, seq, d_model]`; `p_rows` the
    /// input tick's factored embedding `[b·seq·lanes, f_io]`; `io_rows` the RAW input io
    /// `[b·seq·lanes, io]`. Returns the io logits `[b, seq, lanes·io]` and the diagnostic
    /// `[2]` gate means (`[mean g_tmp, mean g_copy]`, inner backend, over the pre-broadcast
    /// slot scalars) when the rim is on.
    fn output_logits(
        &self,
        x: Tensor<3>,
        p_rows: Tensor<2>,
        io_rows: Tensor<2>,
    ) -> (Tensor<3>, Option<Tensor<1>>) {
        let [b, seq, _d_model] = x.dims();
        let io_dim = self.io_dim();
        let slots = self.fingers + 2;

        // temporal content: per-lane query → shared lane map → shared key expansion.
        let mut y = if self.bypass {
            // Diagnostic: no temporal content at all, the memoryless rim is the model.
            Tensor::<2>::zeros([b * seq * LANES, io_dim], &x.device()).cast(x.dtype())
        } else {
            let q = self.early_out_proj.forward(x.clone());
            let d_q = q.dims()[2] / LANES;
            let q = flatten_rows(q, d_q);
            let q = match &self.lane_out {
                Some(lin) => lin.forward(q),
                None => q,
            };
            self.expand_keys_rows(q, true)
        };

        let mut gate_means = None;
        if let Some(gate_proj) = &self.path_gate_proj {
            // halves: `[b, seq, 2, lanes, slots]` — first half temporal, second copy.
            let g = burn::tensor::activation::sigmoid(gate_proj.forward(x));
            let g_m = crate::utils::strip_if(g.clone(), g.device().is_autodiff());
            gate_means = Some(Tensor::cat(
                vec![
                    g_m.clone().narrow(2, 0, LANES * slots).mean(),
                    g_m.narrow(2, LANES * slots, LANES * slots).mean(),
                ],
                0,
            ));
            let g = g.reshape([b * seq, 2, LANES, slots]);
            let take = |half: usize| -> Tensor<2> {
                g.clone()
                    .narrow(1, half, 1)
                    .reshape([b * seq * LANES, slots])
            };
            let g_tmp = self.gate_slice_rows(take(0));
            let g_copy = self.gate_slice_rows(take(1));
            let mut copy = self.copy_rows(io_rows);
            if let Some(combiner) = &self.combiner {
                copy = copy + self.expand_keys_rows(combiner.forward(p_rows.clone()), false);
            }
            y = y * g_tmp + copy * g_copy;
        }
        if let Some(g_sil) = self.silence_gate_rows(&p_rows) {
            y = y * g_sil;
        }
        if let Some(skip) = &self.prev_out {
            y = y + skip.forward(p_rows);
        }
        assert_eq!([b * seq * LANES, io_dim], y.dims());
        (unflatten_rows(y, b, seq, LANES), gate_means)
    }

    /// Shared input rim: raw io → per-lane factored embedding → the model width.
    /// Returns `(in_proj input [b, seq, d_model], p_rows, io_rows)`.
    fn input_rim(
        &self,
        io: Tensor<3>,
        clock: &Option<Tensor<3>>,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>) {
        let [b, seq, width] = io.dims();
        let io_dim = self.io_dim();
        assert_eq!(LANES * io_dim, width, "the AR reads all 16 lanes per tick");
        san(&io);
        let io_rows = flatten_rows(io, io_dim);
        let p_rows = self.embed_keys_rows(io_rows.clone());
        let u = match &self.lane_in {
            Some(lin) => lin.forward(p_rows.clone()),
            None => p_rows.clone(),
        };
        let x = cat_clock3(unflatten_rows(u, b, seq, LANES), clock);
        // A clock-enabled model widened `in_proj` by the clock columns at init, so a caller
        // that forgets to supply one would otherwise fail as an opaque matmul dim mismatch
        // deep inside burn (the synthetic phases are the easy place to get this wrong).
        assert_eq!(
            self.in_proj.weight.dims()[0],
            x.dims()[2],
            "in_proj expects {} input columns but got {} — a clock-enabled model needs its \
             clock passed at EVERY call site",
            self.in_proj.weight.dims()[0],
            x.dims()[2],
        );
        (self.in_proj.forward(x), p_rows, io_rows)
    }
}

/// Reinterpret a hard 0/1 io tick as the logits that would **re-emit it**.
///
/// The io row and the logits row have the same layout, but two segments read inverted:
/// - per finger, column 0 is the **rest sentinel** in io (`1` = resting) and the **ON-gate**
///   in the logits, so it maps `x ↦ 1 − 2x` (rest → −1, active → +1);
/// - the 128 key columns and the instrument one-hot feed *softmaxes*, which are
///   shift-invariant, so the one-hot passes through unchanged (`x ↦ x`);
/// - restrike and stack are sigmoid bits, so they map `x ↦ 2x − 1`.
///
/// Scaled by `β` this is an exact "hold" predictor, which is why the temporal path never
/// has to learn identity. Pure elementwise arithmetic on the input — no parameters.
///
/// # Shapes
///   - io `[rows, fingers·bins + fingers + instrument_bins + stack_bins]`
///   - output: same
pub fn logit_view(
    io: Tensor<2>,
    fingers: usize,
    bins: usize,
    instrument_bins: usize,
    stack_bins: usize,
) -> Tensor<2> {
    let [rows, width] = io.dims();
    let note_on_w = fingers * bins;
    assert_eq!(
        note_on_w + fingers + instrument_bins + stack_bins,
        width,
        "logit_view: the io layout must tile the row"
    );
    let mut parts = io.split_with_sizes(vec![note_on_w, fingers, instrument_bins, stack_bins], 1);
    let stack = parts.pop().unwrap();
    let instrument = parts.pop().unwrap();
    let restrike = parts.pop().unwrap();
    let note_on = parts.pop().unwrap().reshape([rows * fingers, bins]);
    // rest sentinel → ON-gate logit sign; keys pass through (softmax is shift-invariant).
    let gate = note_on
        .clone()
        .narrow(1, 0, 1)
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let keys = note_on.narrow(1, 1, bins - 1);
    let note_on = Tensor::cat(vec![gate, keys], 1).reshape([rows, note_on_w]);
    Tensor::cat(
        vec![
            note_on,
            restrike.mul_scalar(2.0).add_scalar(-1.0),
            instrument,
            stack.mul_scalar(2.0).add_scalar(-1.0),
        ],
        1,
    )
}

impl IoAr {
    /// Chunked/parallel forward over a window of ticks (training + teacher-forced eval).
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` — the input ticks
    ///   - clock `[batch_size, sequence, 2K]` (optional)
    ///   - Output.0 logits `[batch_size, sequence, 16 · io_dim]` — the NEXT tick per position
    ///   - Output.2 gate means `[2]` (diagnostic, inner backend)
    pub fn forward_with_caches(
        &self,
        io: Tensor<3>,
        clock: Option<Tensor<3>>,
        caches: Mamba3Caches,
    ) -> (Tensor<3>, Mamba3Caches, Option<Tensor<1>>) {
        let (x, p_rows, io_rows) = self.input_rim(io, &clock);
        san(&x);
        let (x, caches) = if self.bypass {
            // Caches pass through untouched — no state is read or written.
            (x, caches)
        } else {
            let (x, caches) =
                self.layers
                    .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
            (self.norm_f.forward(x), caches)
        };
        san(&x);
        let (y, gate_means) = self.output_logits(x, p_rows, io_rows);
        san(&y);
        (y, caches, gate_means)
    }

    /// Single-tick recurrent variant (generation).
    ///
    /// # Shapes
    ///   - io `[batch_size, 16 · io_dim]`; clock `[batch_size, 2K]` (optional)
    ///   - Output.0 logits `[batch_size, 16 · io_dim]`
    pub fn step(
        &self,
        io: Tensor<2>,
        clock: Option<Tensor<2>>,
        caches: Mamba3Caches,
        index: &mut usize,
        indexes: &mut Vec<usize>,
    ) -> (Tensor<2>, Mamba3Caches) {
        let clock3 = clock.map(|c| c.unsqueeze_dim::<3>(1));
        let (x, p_rows, io_rows) = self.input_rim(io.unsqueeze_dim::<3>(1), &clock3);
        let (x, caches) = if self.bypass {
            (x, caches)
        } else {
            let (x, caches) =
                self.layers
                    .step(x.squeeze_dim(1), Some(caches), Some(index), Some(indexes));
            (self.norm_f.forward(x).unsqueeze_dim::<3>(1), caches)
        };
        let (y, _gate_means) = self.output_logits(x, p_rows, io_rows);
        (y.squeeze_dim(1), caches)
    }

    /// **Teacher-forced next-tick prediction** over one window, with the full head stack.
    ///
    /// The window is both the input and the target: input ticks `0..T-1` predict target
    /// ticks `1..T`. The clock is **output-aligned** — input tick `i` is paired with
    /// `clock[i+1]`, the position of the tick being *predicted* — so the model is told where
    /// its answer sits instead of having to re-derive it by accumulation (generation feeds
    /// the same alignment).
    ///
    /// The 16 lanes are scored by folding the lane axis into the batch axis
    /// ([`fold_lanes`]), so every head sees a plain `[batch, sequence, io_dim]` stream.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` (`sequence > 1`)
    ///   - clock `[batch_size, sequence, 2K]` (optional)
    ///   - valid_mask / loss_weight `[batch_size, sequence - 1, 16]` (optional)
    ///   - collection `[batch_size, sequence - 1, 16 · 12]` (optional, inner backend)
    #[allow(clippy::too_many_arguments)]
    pub fn forward_regression(
        &self,
        io: Tensor<3>,
        clock: Option<Tensor<3>>,
        note_loss_scale: f32,
        valid_mask: Option<Tensor<3>>,
        loss_weight: Option<Tensor<3>>,
        collection: Option<Tensor<3>>,
        caches: Mamba3Caches,
        config: &IoConfig,
    ) -> (regression::RegressionOutputIo, Mamba3Caches) {
        let [_b, sequence, _w] = io.dims();
        assert!(
            sequence > 1,
            "a teacher-forced window needs at least one input tick and one target tick"
        );
        let n = sequence - 1;
        let inputs = io.clone().narrow(1, 0, n);
        let targets = io.narrow(1, 1, n);
        let clock = clock.map(|c| c.narrow(1, 1, n));

        let (logits, caches, gate_means) = self.forward_with_caches(inputs, clock, caches);
        let io_dim = self.io_dim();
        let mut output = regression::regression_loss(
            fold_lanes(targets, io_dim),
            fold_lanes(logits, io_dim),
            note_loss_scale,
            valid_mask.map(|w| fold_lanes(w, 1)),
            loss_weight.map(|w| fold_lanes(w, 1)),
            collection.map(|c| fold_lanes(c, 12)),
            config,
        );
        output.path_gate_means = gate_means;
        (output, caches)
    }
}

#[cfg(test)]
mod tests;
