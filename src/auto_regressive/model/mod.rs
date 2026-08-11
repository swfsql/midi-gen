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
//! [start latents]                                           # k learnable d_model rows, below in_proj
//! P_t[ch] = E_finger(io_t[ch])                               # shared finger alphabet → f_io
//! u_t[ch] = lane_in(P_t[ch])                                 # shared lane alphabet   → d_l
//! x       = RmsNorm( mamba( in_proj([u_t[0] … u_t[15] | clock_t]) ) )
//! q_t[ch] = early_out_proj(x)[ch]                            # the chain's context    → d_q
//! y_t[ch] = expand_fingers(lane_out(q_t[ch]))                                         → io
//! g_tmp, g_copy = σ(path_gate_proj(x))                       # 2 × 16 × (fingers+2), init-open
//! g_sil[ch]     = σ(sil_proj(P_t[ch]))                       # memoryless per-finger veto
//! copy_t[ch]    = β ⊙ logit_view(io_t[ch])  [+ expand_nobias(combiner(P_t[ch]))]
//! y_t[ch] = g_sil ⊙ ( g_tmp ⊙ y_t[ch] + g_copy ⊙ copy_t[ch] )  [+ prev_to_out(P_t[ch])]
//! y_t[ch][octave | member] += g_tmp ⊙ ChainCond(q_t[ch], first factor)   # see `ChainCond`
//! ```
//!
//! **Two alphabets are shared, so nothing is learned 16× or 8× over.** `lane_in`/`lane_out`
//! speak a lane-invariant io language (lane identity carried by
//! `in_proj`/`early_out_proj`'s per-lane columns), and `finger_embed`/`finger_unembed` a
//! finger-invariant *coordinate* language — see [`IoArConfig::finger_factor_dim`] for why
//! the factored keys still need that: the split makes a pitch class 12 columns instead of
//! 128, but without the shared alphabet it is still **12 columns per finger**, and
//! `MovingHand`'s register bands starve most `(finger, octave)` cells by construction.
//!
//! **The heads are chained, not independent** ([`ChainCond`]). A key is
//! `P(pitch class) · P(octave | pitch class)` and an instrument `P(group) · P(member |
//! group)`. Two *independent* softmaxes would be a rank-1 table: a model torn between C2 and
//! D4 puts equal mass on the phantoms C4 and D2. The chain rule is an identity, so the pair
//! represents exactly what one wide softmax does. Lane 9 is exempt from the key split — a GM
//! drum number names a sound, not a pitch — and keeps a flat softmax over
//! [`DRUM_KEYS`](crate::song::instruments::DRUM_KEYS).
//!
//! **The sequence opens on the start latents, not on a null tick.** `k` learnable `d_model`
//! rows ([`IoArConfig::start_latents`]) are spliced in below `in_proj`, and the **last** one's
//! output predicts grid tick 0 — so the song's opening is a supervised target like every other
//! tick, and generation bootstraps by emitting those same rows ([`IoAr::prime`]) instead of
//! being handed a synthetic input. The rim, being a function of *the previous tick*, reads the
//! pre-song row there ([`IoAr::null_rim_io`]).
//!
//! **The rim copy is load-bearing, not an optimization.** One `d_model` vector must serve
//! all 16 lanes; it can only do so because holds and freezes cost nothing. The io tick is a
//! hard 0/1 vector in exactly the logits' layout, so "the next tick repeats this one" is a
//! *fixed* affine map ([`logit_view`]) scaled by a learnable per-slot `β` — not something
//! the temporal path has to learn. From step 0 the model holds correctly and the temporal
//! path owes only the transition deltas. Watch `acc_changed_*`, never the hold-inflated
//! all-tick rate (see `regression::JointMetrics`).

use crate::song::clock::{ClockConfig, cat_clock3};
use crate::song::instruments::{DRUM_KEYS, INSTRUMENT_GROUP_BINS, INSTRUMENT_MEMBER_BINS};
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn_mamba::modules::LayersBuilder;
use burn_mamba::prelude::*;
use burn_mamba::utils::ClassCursors;
use burn_mamba::utils::ClassLatent;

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
    #[config(default = 12)]
    pub key_pc_bins: usize,
    #[config(default = 11)]
    pub key_octave_bins: usize,
    #[config(default = "DRUM_KEYS.len()")]
    pub drum_key_bins: usize,
    #[config(default = "INSTRUMENT_GROUP_BINS")]
    pub instrument_group_bins: usize,
    #[config(default = "INSTRUMENT_MEMBER_BINS")]
    pub instrument_member_bins: usize,
    #[config(default = 1)]
    pub stack_bins: usize,

    /// Synthetic positional clock concatenated onto the per-tick input (adds
    /// [`ClockConfig::dim`] columns to `in_proj`). The clock advances once per musical
    /// step — a stack freezes it (see `song::clock::ClockCursor`).
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,

    /// How many learnable **start latents** ([`ClassLatent::Start`]) open every sequence —
    /// the seedless bootstrap. They are `d_model`-wide rows spliced in *below* the first
    /// layer, so they bypass `in_proj` entirely: they are not io ticks and carry no io
    /// semantics at all, only state.
    ///
    /// **This is what makes the song's first tick a target.** Without them the grid's opening
    /// tick can only be an input (there is nothing before it to predict it from), so how a
    /// song opens is never supervised and a seedless free-run has to be handed a synthetic
    /// null tick training never showed. With them the recurrence is wound up by `k` learned
    /// rows and the **last** one's output predicts grid tick 0 — one extra leading prediction
    /// per sequence, in training (`forward`) and at generation (`prime`) alike. The earlier
    /// `k − 1` latents are pure state-shaping: their outputs are never read.
    ///
    /// `0` disables the bootstrap and restores the un-supervised opening (the A/B control).
    /// Incompatible with [`Self::bypass`], which runs no temporal path to splice them into.
    #[config(default = 2)]
    pub start_latents: usize,

    /// Adopted from [`IoConfig::opening_lead_in`] (see [`Self::with_io_layout`]) — the only
    /// data-side fact the model needs, and only for the **pre-song rim row**: the stack bit
    /// the structural copy reads at the primed position, where there is no previous tick.
    /// With the lead-in on, grid tick 0 opens a `LANES`-wide step, so "more ticks follow" is
    /// `1`.
    #[config(default = true)]
    pub opening_lead_in: bool,

    /// **Shared finger alphabet** across fingers *and* lanes. With `Some(d_f)`, every
    /// finger's coordinate columns — pitch class, octave and drum key, i.e. its whole block
    /// past the gate — are read through ONE bias-free `Linear(coords → d_f)` on the input rim
    /// and written back through ONE `Linear(d_f → coords)` (per-coordinate bias) on the
    /// output rim. The per-finger gate column and the restrike/instrument/stack tail stay
    /// dense. `None` = dense projections. NOT record-compatible across the switch.
    ///
    /// **Without it, "octave 4" is 8 unrelated columns of `lane_out`, one per finger.** The
    /// `MovingHand` layout relabels fingers so the index tracks pitch, which means finger 0
    /// essentially never sees a high octave and finger 7 never a low one: those `(finger,
    /// coordinate)` cells are starved by construction and a cold onset lands on near-init
    /// weights. The drum block is worse — 65 columns × 8 fingers, trained by lane 9 alone.
    /// Factored, every strike of a coordinate by ANY finger of ANY lane trains the same
    /// direction, and the per-finger query only supplies register and context.
    ///
    /// `d_f` must be **strictly below** the coordinate width: the sharing IS the bottleneck.
    /// At `d_f = coords` the shared map is invertible, each finger's downstream weights can
    /// undo it, and the constraint vanishes.
    ///
    /// The two maps are **untied** (an open ablation), but they are exact transposes in
    /// shape, so tying them later is a one-line change.
    #[config(default = "None")]
    pub finger_factor_dim: Option<usize>,

    /// Interaction capacity of the **octave** head's chaining on the pitch class — see
    /// [`ChainCond`]. `Some(0)` is a static bias table (context-free); `Some(r)` an
    /// `r`-dimensional learned basis of correction patterns; `None` the full map, which at
    /// `12 × 11` is only rank 132 anyway.
    ///
    /// Not an io-layout decision — the row is byte-identical at every setting, so this is
    /// the ablation dial for "how much does the joint need to depart from independence".
    #[config(default = "Some(16)")]
    pub octave_cond_rank: Option<usize>,

    /// The same dial for the instrument **member** head's chaining on the group. Full is
    /// rank 144 (`18 × 8`); the corpus changes instrument about once per lane per song, so
    /// there is far less signal here than for octaves.
    #[config(default = "Some(8)")]
    pub member_cond_rank: Option<usize>,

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
            .with_key_pc_bins(io.key_pc_bins)
            .with_key_octave_bins(io.key_octave_bins)
            .with_drum_key_bins(io.drum_key_bins)
            .with_instrument_group_bins(io.instrument_group_bins)
            .with_instrument_member_bins(io.instrument_member_bins)
            .with_stack_bins(io.stack_width())
            .with_opening_lead_in(io.opening_lead_in)
    }

    /// One note-on finger's block: `[rest/gate | pitch class | octave | drum key]`. Must
    /// equal [`IoConfig::note_on_finger_width`].
    pub const fn note_on_finger_width(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins + self.drum_key_bins
    }

    /// One finger's **coordinate** columns — its block minus the gate, i.e. everything the
    /// shared finger alphabet compresses (see [`Self::finger_factor_dim`]).
    pub const fn finger_coord_dim(&self) -> usize {
        self.note_on_finger_width() - 1
    }

    /// One lane's io width: `[note_on (fingers·block) | restrike (fingers) |
    /// instrument group | instrument member | stack]`. Must equal [`IoConfig::io_dim`].
    pub const fn io_dim(&self) -> usize {
        self.note_on_fingers * self.note_on_finger_width()
            + self.note_on_fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
    }

    /// The row after the note-on segment — `restrike | group | member | stack` — which the
    /// finger alphabet passes through untouched.
    pub const fn tail_dim(&self) -> usize {
        self.note_on_fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
    }

    /// One lane's width in the **factored** view: per finger `1 (gate) + d_f` instead of the
    /// full block when the shared finger alphabet is on; identity otherwise.
    pub fn factored_io_dim(&self) -> usize {
        match self.finger_factor_dim {
            Some(d_f) => {
                assert!(
                    d_f >= 1 && d_f < self.finger_coord_dim(),
                    "finger_factor_dim must compress the coordinate columns \
                     (1 ≤ d_f < coords = {}); at d_f = coords the map is invertible and \
                     shares nothing",
                    self.finger_coord_dim(),
                );
                self.note_on_fingers * (1 + d_f) + self.tail_dim()
            }
            None => self.io_dim(),
        }
    }

    /// Per-lane width `in_proj` reads (before the clock columns).
    pub fn lane_in_dim(&self) -> usize {
        self.lane_factor_dim
            .unwrap_or_else(|| self.factored_io_dim())
    }

    /// Per-lane query width `early_out_proj` emits — also the context width the chained
    /// conditioning heads read (see [`ChainCond`]).
    pub fn lane_query_dim(&self) -> usize {
        self.lane_out_dim.unwrap_or_else(|| self.factored_io_dim())
    }

    /// How many gate slots one lane needs: one per finger (broadcast over its key block and
    /// its restrike bit) + one for the instrument (both axes together — they move as one
    /// event) + one for the stack bit.
    pub const fn gate_slots(&self) -> usize {
        self.note_on_fingers + 2
    }
}

/// A **chained** head's conditioning: the correction the first factor's outcome applies to
/// the second factor's logits.
///
/// `P(a, b) = P(a) · P(b | a)` is the chain rule — an identity, not an approximation — so a
/// pair of narrow softmaxes represents exactly what one wide softmax over the `G × M` joint
/// does, provided the second factor can actually see the first. That is this module: the
/// `M` logits the rim emits are corrected by
///
/// ```text
/// Δ[g, m] = (code(q) · U)[g, m] + A[g, m]        code(q) = V·q  (rank r)  or  q  (full)
/// ```
///
/// where `A` is a static table and `U` a learned basis of correction *patterns* scaled by
/// context. Both are **zero-init**, so training starts at the plain independent product —
/// maximal sharing between the two factors — and pays weight decay for every interaction it
/// introduces. "Independent unless the data earns otherwise": a phantom costs NLL directly
/// (mass on C4/D2 is mass not on C2/D4), so the loss pulls interaction in exactly where it
/// belongs.
///
/// `r` caps how many independent correction patterns the head can keep. Full is
/// `min(d_q, G·M)` — 132 for octaves, 144 for members — and past that extra rank buys
/// nothing, since the correction has nowhere else to live. Below that, `G` of the
/// directions are invisible anyway (a constant added to a row survives no softmax) and `M`
/// are already covered by the base logits, leaving `G·M − G − M + 1` genuinely new.
///
/// **Not per-finger.** The octave head shares one `[12, 11]` table across the 8 fingers; a
/// finger's own register preference already lives in `lane_out`'s per-finger columns, which
/// produce the base octave logits.
#[derive(Module, Debug)]
pub struct ChainCond {
    /// Context projection `V: Linear(d_q → r)`, bias-free. `None` at full rank (the query
    /// *is* the code) and at rank 0 (there is no code).
    pub proj: Option<Linear>,
    /// Interaction basis `U [code, groups, members]`, zero-init. `None` at rank 0, which
    /// leaves the head a static bias table.
    pub basis: Option<Param<Tensor<3>>>,
    /// Static correction `A [groups, members]`, zero-init.
    pub bias: Param<Tensor<2>>,
}

impl ChainCond {
    /// `rank`: `Some(0)` bias-only, `Some(r)` rank-`r`, `None` full (a direct `d_q`-wide
    /// basis, which is *cheaper* than the factored form once `r` passes
    /// `d_q · G · M / (d_q + G · M)` — about 87 for the octave head).
    fn init(rank: Option<usize>, d_q: usize, groups: usize, members: usize, device: &Device) -> Self {
        let code = match rank {
            Some(0) => None,
            Some(r) => Some(r),
            None => Some(d_q),
        };
        let proj = match rank {
            Some(r) if r > 0 => Some(LinearConfig::new(d_q, r).with_bias(false).init(device)),
            _ => None,
        };
        let basis = code.map(|c| Param::from_tensor(Tensor::<3>::zeros([c, groups, members], device)));
        Self {
            proj,
            basis,
            bias: Param::from_tensor(Tensor::<2>::zeros([groups, members], device)),
        }
    }

    /// The per-row context code `[rows, code]`, or `None` for a bias-only head.
    fn code(&self, q: Tensor<2>) -> Option<Tensor<2>> {
        self.basis.as_ref()?;
        Some(match &self.proj {
            Some(v) => v.forward(q),
            None => q,
        })
    }

    /// The correction table `[rows, groups, members]` for every possible first-factor
    /// outcome. Materialized whole only at generation (one tick, ~17k floats); the training
    /// path gathers instead — see [`Self::gather`].
    fn table(&self, code: Option<Tensor<2>>, rows: usize, device: &Device) -> Tensor<3> {
        let [groups, members] = self.bias.dims();
        let bias = self.bias.val().unsqueeze_dim::<3>(0);
        match (&self.basis, code) {
            (Some(u), Some(c)) => {
                let [k, _g, _m] = u.dims();
                let cu = c
                    .matmul(u.val().reshape([k, groups * members]))
                    .reshape([rows, groups, members]);
                cu + bias
            }
            _ => bias.expand([rows, groups, members]).to_device(device),
        }
    }

    /// The correction for the outcomes actually selected: `sel [rows, slots, groups]`
    /// one-hots (one "slot" per finger for octaves, a single slot for members) against the
    /// table, giving `[rows, slots, members]`.
    ///
    /// Gathers rather than materializing the table per slot, so a training window costs one
    /// `[rows, G, M]` intermediate instead of `rows · slots · G · M`.
    fn gather(&self, code: Option<Tensor<2>>, sel: Tensor<3>) -> Tensor<3> {
        let [rows, slots, groups] = sel.dims();
        let [_g, members] = self.bias.dims();
        // static part: `sel · A`, one shared table for every row and slot.
        let mut out = sel
            .clone()
            .reshape([rows * slots, groups])
            .matmul(self.bias.val())
            .reshape([rows, slots, members]);
        // context part: `sel · (c · U)`, a per-ROW table batched over the slots.
        if let (Some(u), Some(c)) = (&self.basis, code) {
            let [k, _g, _m] = u.dims();
            let cu = c
                .matmul(u.val().reshape([k, groups * members]))
                .reshape([rows, groups, members]);
            out = out + sel.matmul(cu);
        }
        out
    }
}

/// What the chained heads need to finish a logits row once their first factors are known —
/// produced by the forward, consumed by [`IoAr::condition_logits`] (training / metrics) or
/// [`IoAr::cond_tables`] (generation).
///
/// Rows are `batch · sequence · lanes`, in the io row's own order.
#[derive(Clone, Debug)]
pub struct ChainInputs {
    /// Context code for the octave head, `[rows, r]`. `None` for a bias-only head or under
    /// [`IoArConfig::bypass`].
    pub octave: Option<Tensor<2>>,
    /// Context code for the instrument member head, `[rows, r]`.
    pub member: Option<Tensor<2>>,
    /// The temporal path's per-slot gate `[rows, fingers + 2]`. A correction is temporal
    /// content, so it rides this gate and vanishes wherever the rim defers to the structural
    /// copy. `None` when the rim copy is off (the temporal path is then the whole output).
    pub temporal_gate: Option<Tensor<2>>,
}

#[derive(Module, Debug)]
pub struct IoAr {
    /// Shared finger embedding `E: Linear(coords → d_f)` (bias-free), applied to every
    /// finger of every lane. `None` under the dense layout.
    pub finger_embed: Option<Linear>,
    /// Shared finger readout `E': Linear(d_f → coords)` (per-coordinate bias). Untied from
    /// [`Self::finger_embed`].
    pub finger_unembed: Option<Linear>,
    /// Chains the **octave** logits on the pitch class (see [`ChainCond`]).
    pub octave_cond: ChainCond,
    /// Chains the instrument **member** logits on the group.
    pub member_cond: ChainCond,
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
    /// One finger's block width, `1 + pc + octave + drum key`.
    pub finger_width: usize,
    pub key_pc_bins: usize,
    pub key_octave_bins: usize,
    pub drum_key_bins: usize,
    pub instrument_group_bins: usize,
    pub instrument_member_bins: usize,
    pub stack_bins: usize,
    pub bypass: bool,
    /// Whether the data carries the opening lead-in — read only by [`IoAr::null_rim_io`].
    pub opening_lead_in: bool,
}

impl IoArConfig {
    pub fn init(&self, device: &Device) -> IoAr {
        let d_model = self.mamba_block.d_model;
        let coords = self.finger_coord_dim();
        let f_io = self.factored_io_dim();
        let d_l = self.lane_in_dim();
        let d_q = self.lane_query_dim();
        let slots = self.gate_slots();

        let finger_embed = self.finger_factor_dim.map(|d_f| {
            LinearConfig::new(coords, d_f)
                .with_bias(false)
                .init(device)
        });
        let finger_unembed = self
            .finger_factor_dim
            .map(|d_f| LinearConfig::new(d_f, coords).with_bias(true).init(device));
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
        assert!(
            !self.bypass || self.start_latents == 0,
            "bypass runs no temporal path, so there is nothing to splice start latents into"
        );

        IoAr {
            finger_embed,
            finger_unembed,
            octave_cond: ChainCond::init(
                self.octave_cond_rank,
                d_q,
                self.key_pc_bins,
                self.key_octave_bins,
                device,
            ),
            member_cond: ChainCond::init(
                self.member_cond_rank,
                d_q,
                self.instrument_group_bins,
                self.instrument_member_bins,
                device,
            ),
            lane_in,
            lane_out,
            in_proj: LinearConfig::new(LANES * d_l + self.clock.dim(), d_model)
                .with_bias(true)
                .init(device),
            layers: LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
                // The bootstrap: `k` learnable `d_model` rows opening the sequence, below
                // `in_proj` (see [`IoArConfig::start_latents`]). burn-mamba owns their
                // embedding param and their placement; midi-gen only carries the cursor.
                .with_class_latents(vec![ClassLatent::Start; self.start_latents])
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
            finger_width: self.note_on_finger_width(),
            key_pc_bins: self.key_pc_bins,
            key_octave_bins: self.key_octave_bins,
            drum_key_bins: self.drum_key_bins,
            instrument_group_bins: self.instrument_group_bins,
            instrument_member_bins: self.instrument_member_bins,
            stack_bins: self.stack_bins,
            bypass: self.bypass,
            opening_lead_in: self.opening_lead_in,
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

/// Compress each finger's **coordinate** columns through the shared alphabet `E` (identity
/// when `embed` is `None`): `[rows, fingers·width | tail] → [rows, fingers·(1+d_f) | tail]`.
/// The per-finger gate column and the restrike/instrument/stack tail pass through untouched.
fn embed_fingers_rows(
    embed: Option<&Linear>,
    fingers: usize,
    width: usize,
    x: Tensor<2>,
) -> Tensor<2> {
    let Some(embed) = embed else {
        return x;
    };
    let [rows, total] = x.dims();
    let coords = width - 1;
    let [_coords, d_f] = embed.weight.dims();
    let head = x.clone().narrow(1, 0, fingers * width);
    let tail = x.narrow(1, fingers * width, total - fingers * width);
    let head = head.reshape([rows * fingers, width]);
    let gate = head.clone().narrow(1, 0, 1); // per-finger gate column, kept dense
    // shared alphabet: the same E embeds every finger of every lane — a melodic pitch
    // class + octave pair, a drum vocabulary slot, a Phase-B held key, or all-zeros before
    // the finger's first strike.
    let emb = embed.forward(head.narrow(1, 1, coords));
    let head = Tensor::cat(vec![gate, emb], 1).reshape([rows, fingers * (1 + d_f)]);
    Tensor::cat(vec![head, tail], 1)
}

/// Expand the factored per-lane output back to full io logits through the shared finger
/// readout (identity when `unembed` is `None`): per finger `[gate | query(d_f)] →
/// [gate | coords]` with `logits[f, c] = q_f · E'_c (+ b_c)`. `bias = false` drops `b_c` —
/// the temporal path adds it once, the copy delta is additive on top.
fn expand_fingers_rows(
    unembed: Option<&Linear>,
    fingers: usize,
    width: usize,
    y: Tensor<2>,
    bias: bool,
) -> Tensor<2> {
    let Some(unembed) = unembed else {
        return y;
    };
    let [rows, total] = y.dims();
    let [d_f, coords] = unembed.weight.dims();
    let head_w = fingers * (1 + d_f);
    let head = y
        .clone()
        .narrow(1, 0, head_w)
        .reshape([rows * fingers, 1 + d_f]);
    let tail = y.narrow(1, head_w, total - head_w);
    let gate = head.clone().narrow(1, 0, 1); // per-finger gate logit, kept dense
    let q = head.narrow(1, 1, d_f);
    let c = if bias {
        unembed.forward(q)
    } else {
        q.matmul(unembed.weight.val())
    };
    assert_eq!([rows * fingers, coords], c.dims());
    let note_on = Tensor::cat(vec![gate, c], 1).reshape([rows, fingers * width]);
    Tensor::cat(vec![note_on, tail], 1)
}

impl IoAr {
    fn embed_fingers_rows(&self, x: Tensor<2>) -> Tensor<2> {
        embed_fingers_rows(
            self.finger_embed.as_ref(),
            self.fingers,
            self.finger_width,
            x,
        )
    }

    fn expand_fingers_rows(&self, y: Tensor<2>, bias: bool) -> Tensor<2> {
        expand_fingers_rows(
            self.finger_unembed.as_ref(),
            self.fingers,
            self.finger_width,
            y,
            bias,
        )
    }

    /// One lane's io width.
    fn io_dim(&self) -> usize {
        self.fingers * self.finger_width
            + self.fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
    }

    /// Broadcast one lane's `[rows, gate_slots]` gate vector to its full io width: each
    /// finger's scalar over its key block **and** its restrike bit, then one scalar over
    /// **both** instrument axes (group and member name one event, so they share a gate) and
    /// one over the stack bit — the io layout order.
    fn gate_slice_rows(&self, g: Tensor<2>) -> Tensor<2> {
        let [rows, slots] = g.dims();
        let f = self.fingers;
        assert_eq!(f + 2, slots);
        let gf = g.clone().narrow(1, 0, f);
        let note_on = gf
            .clone()
            .reshape([rows, f, 1])
            .expand([rows, f, self.finger_width])
            .reshape([rows, f * self.finger_width]);
        let instr = g
            .clone()
            .narrow(1, f, 1)
            .expand([rows, self.instrument_group_bins + self.instrument_member_bins]);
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
            .expand([rows, self.fingers, self.finger_width])
            .reshape([rows, self.fingers * self.finger_width]);
        let instr = Tensor::<2>::ones(
            [rows, self.instrument_group_bins + self.instrument_member_bins],
            &device,
        );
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
        let view = logit_view(io, self.fingers, self.finger_width, self.stack_bins);
        let beta = self.gate_slice_rows(scale.val().unsqueeze_dim::<2>(0)); // [1, io]
        view * beta
    }

    /// Slice the **pitch-class** one-hots out of a raw io row's note-on segment:
    /// `[rows, io] → [rows, fingers, pc]`. The first factor of the chained key head, and
    /// what [`ChainCond::gather`] selects the octave correction with.
    fn pc_selector_rows(&self, io_rows: Tensor<2>) -> Tensor<2> {
        let [rows, _] = io_rows.dims();
        io_rows
            .narrow(1, 0, self.fingers * self.finger_width)
            .reshape([rows * self.fingers, self.finger_width])
            .narrow(1, 1, self.key_pc_bins)
            .reshape([rows, self.fingers * self.key_pc_bins])
    }

    /// Slice the instrument **group** one-hot out of a raw io row: `[rows, io] → [rows,
    /// groups]`. The first factor of the chained instrument head.
    fn group_selector_rows(&self, io_rows: Tensor<2>) -> Tensor<2> {
        let off = self.fingers * self.finger_width + self.fingers;
        io_rows.narrow(1, off, self.instrument_group_bins)
    }

    /// Add the chained corrections to a logits row, selecting each second factor's
    /// correction with the **given** first-factor one-hots.
    ///
    /// Callers supply the selection from whichever side they have: the loss and every
    /// metric pass the **target** row, generation passes what it just **sampled**. For
    /// joint correctness the two agree exactly — when the first factor's argmax is right
    /// both conditionings are the same table row, and when it is wrong the tick is already
    /// scored incorrect — so the training path never needs a second pass.
    ///
    /// `sel_io` is a raw 0/1 io row (`[rows, io]`); `code` the conditioning basis from
    /// [`Self::cond_code`]. Rows whose selector is all-zero (a resting finger, or the
    /// no-instrument group's absent member) get a zero correction, which is exactly right:
    /// there is nothing to condition on and their loss is masked anyway.
    fn apply_chain_cond(&self, y: Tensor<2>, sel_io: Tensor<2>, chain: &ChainInputs) -> Tensor<2> {
        let [rows, io_dim] = y.dims();
        let f = self.fingers;
        let (pc, oct) = (self.key_pc_bins, self.key_octave_bins);
        let (groups, members) = (self.instrument_group_bins, self.instrument_member_bins);

        // ---- octave | pitch class, per finger ----
        let sel_pc = self
            .pc_selector_rows(sel_io.clone())
            .reshape([rows, f, pc]);
        let mut d_oct = self.octave_cond.gather(chain.octave.clone(), sel_pc);
        if let Some(g) = &chain.temporal_gate {
            // The correction is temporal CONTENT, so it rides `g_tmp`: where the rim hands
            // the tick to the structural copy the correction switches off with it, and the
            // copy stays an exact hold predictor no matter what the interaction learns.
            d_oct = d_oct * g.clone().narrow(1, 0, f).reshape([rows, f, 1]);
        }
        let d_oct = d_oct.reshape([rows * f, oct]);
        // scatter back into each finger's octave sub-segment, leaving gate / pitch class /
        // drum key untouched.
        let note_on = y.clone().narrow(1, 0, f * self.finger_width);
        let tail = y.narrow(
            1,
            f * self.finger_width,
            io_dim - f * self.finger_width,
        );
        let blocks = note_on.reshape([rows * f, self.finger_width]);
        let before = blocks.clone().narrow(1, 0, 1 + pc);
        let octaves = blocks.clone().narrow(1, 1 + pc, oct) + d_oct;
        let after = blocks.narrow(1, 1 + pc + oct, self.drum_key_bins);
        let note_on = Tensor::cat(vec![before, octaves, after], 1)
            .reshape([rows, f * self.finger_width]);

        // ---- member | group ----
        let sel_group = self
            .group_selector_rows(sel_io)
            .reshape([rows, 1, groups]);
        let mut d_member = self.member_cond.gather(chain.member.clone(), sel_group);
        if let Some(g) = &chain.temporal_gate {
            d_member = d_member * g.clone().narrow(1, f, 1).reshape([rows, 1, 1]);
        }
        let d_member = d_member.reshape([rows, members]);
        let tail_len = tail.dims()[1];
        let pre = tail.clone().narrow(1, 0, f + groups); // restrike | group
        let member = tail.clone().narrow(1, f + groups, members) + d_member;
        let post = tail.narrow(
            1,
            f + groups + members,
            tail_len - f - groups - members,
        ); // stack
        Tensor::cat(vec![note_on, pre, member, post], 1)
    }

    /// Finish a logits row: add the octave and member corrections chosen by `selector_io`'s
    /// first factors. See [`Self::apply_chain_cond`] for why passing the **target** row here
    /// is exact for the loss and for every argmax metric.
    ///
    /// # Shapes
    ///   - logits / selector_io `[batch_size, sequence, 16 · io_dim]`
    ///   - output: same as logits
    pub fn condition_logits(
        &self,
        logits: Tensor<3>,
        selector_io: Tensor<3>,
        chain: &ChainInputs,
    ) -> Tensor<3> {
        let [b, seq, width] = logits.dims();
        assert_eq!([b, seq, width], selector_io.dims());
        let io_dim = self.io_dim();
        let y = self.apply_chain_cond(
            flatten_rows(logits, io_dim),
            flatten_rows(selector_io, io_dim),
            chain,
        );
        unflatten_rows(y, b, seq, LANES)
    }

    /// The chained corrections for **every** possible first-factor outcome, for a single
    /// tick — what the host-side sampler reads after drawing a pitch class / group.
    ///
    /// `rows` is `batch · lanes` for the tick being decoded. Returns
    /// `(octave [rows, fingers, pc, octave], member [rows, groups, members])`, both already
    /// scaled by the temporal gate. Materializing the whole table is what keeps generation at
    /// ONE device sync per tick: at 16 lanes that is ~17k + 2.3k floats, so the two-stage
    /// draw costs a slice lookup rather than a second forward.
    ///
    /// Every [`ChainInputs`] field can legitimately be `None` — a bias-only head under
    /// `Some(0)`, with the rim copy off — which is why the row count is passed in rather
    /// than recovered from whichever tensor happens to be present.
    pub fn cond_tables(&self, chain: &ChainInputs, rows: usize) -> (Tensor<4>, Tensor<3>) {
        let (f, pc, oct) = (self.fingers, self.key_pc_bins, self.key_octave_bins);
        let device = self.octave_cond.bias.device();
        let octave = self
            .octave_cond
            .table(chain.octave.clone(), rows, &device)
            .reshape([rows, 1, pc, oct])
            .expand([rows, f, pc, oct]);
        let member = self
            .member_cond
            .table(chain.member.clone(), rows, &device);
        match &chain.temporal_gate {
            Some(g) => (
                octave * g.clone().narrow(1, 0, f).reshape([rows, f, 1, 1]),
                member * g.clone().narrow(1, f, 1).reshape([rows, 1, 1]),
            ),
            None => (octave, member),
        }
    }

    /// The full output rim for one flattened batch of lane-ticks.
    ///
    /// `x` is the last Mamba layer's (normed) output `[b, seq, d_model]`; `io_rows` the RAW
    /// input io `[b·seq·lanes, io]`. Returns the io logits `[b, seq, lanes·io]`, the
    /// [`ChainInputs`] the chained heads need once their first factors are known, and the
    /// diagnostic `[2]` gate means (`[mean g_tmp, mean g_copy]`, inner backend, over the
    /// pre-broadcast slot scalars) when the rim is on.
    ///
    /// The logits are **unconditioned**: the octave and member segments still need
    /// [`Self::condition_logits`], because their correction depends on an outcome this
    /// forward does not have (the target during training, a draw during generation).
    fn output_logits(
        &self,
        x: Tensor<3>,
        p_rows: Tensor<2>,
        io_rows: Tensor<2>,
    ) -> (Tensor<3>, ChainInputs, Option<Tensor<1>>) {
        let [b, seq, _d_model] = x.dims();
        let io_dim = self.io_dim();
        let slots = self.fingers + 2;

        // temporal content: per-lane query → shared lane map → shared finger expansion. The
        // pre-`lane_out` query is also the context the chained heads condition on.
        let (mut y, chain_code) = if self.bypass {
            // Diagnostic: no temporal content at all, the memoryless rim is the model.
            let zeros = Tensor::<2>::zeros([b * seq * LANES, io_dim], &x.device()).cast(x.dtype());
            (zeros, (None, None))
        } else {
            let q = self.early_out_proj.forward(x.clone());
            let d_q = q.dims()[2] / LANES;
            let q_lane = flatten_rows(q, d_q);
            let code = (
                self.octave_cond.code(q_lane.clone()),
                self.member_cond.code(q_lane.clone()),
            );
            let y = match &self.lane_out {
                Some(lin) => lin.forward(q_lane),
                None => q_lane,
            };
            (self.expand_fingers_rows(y, true), code)
        };

        let mut temporal_gate = None;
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
            let g_tmp_slots = take(0);
            temporal_gate = Some(g_tmp_slots.clone());
            let g_tmp = self.gate_slice_rows(g_tmp_slots);
            let g_copy = self.gate_slice_rows(take(1));
            let mut copy = self.copy_rows(io_rows);
            if let Some(combiner) = &self.combiner {
                copy = copy + self.expand_fingers_rows(combiner.forward(p_rows.clone()), false);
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
        let chain = ChainInputs {
            octave: chain_code.0,
            member: chain_code.1,
            temporal_gate,
        };
        (unflatten_rows(y, b, seq, LANES), chain, gate_means)
    }

    /// The **pre-song rim row**, `[batch, ticks, LANES · io_dim]`: the canonical empty tick —
    /// every finger resting, the no-instrument group, no restrike — with the stack bit set
    /// iff the data carries the opening lead-in (grid tick 0 then opens a `LANES`-wide step,
    /// so "more ticks follow" is `1`).
    ///
    /// The rim is a function of *the previous tick*, and at a primed position there is no
    /// previous tick — so it reads this. It is a constant, never a grid tick and never a
    /// target: it costs no tick, is never scored, and only tells the structural copy "hold
    /// the silence", which is right for every lane the opening has not reached yet.
    fn null_rim_io(
        &self,
        batch: usize,
        ticks: usize,
        device: &Device,
        dtype: burn::tensor::DType,
    ) -> Tensor<3> {
        let io_dim = self.io_dim();
        let mut row = vec![0.0f32; io_dim];
        for f in 0..self.fingers {
            row[f * self.finger_width] = 1.0; // the REST sentinel (col 0 of the block)
        }
        // `none` = instrument group 0 with an all-zero member segment, as the row writer
        // spells it (there is no member to name).
        row[self.fingers * self.finger_width + self.fingers] = 1.0;
        if self.stack_bins > 0 && self.opening_lead_in {
            row[io_dim - self.stack_bins] = 1.0;
        }
        let host: Vec<f32> = row
            .iter()
            .copied()
            .cycle()
            .take(batch * ticks * LANES * io_dim)
            .collect();
        Tensor::<1>::from_data(
            burn::tensor::TensorData::new(host, [batch * ticks * LANES * io_dim]),
            device,
        )
        .reshape([batch, ticks, LANES * io_dim])
        .cast(dtype)
    }

    /// The rim's per-(batch, tick, lane) rows: `p_rows` the factored embedding (what the
    /// memoryless rim paths read) and `io_rows` the RAW io (what the structural copy and the
    /// chain's selectors read).
    fn rim_rows(&self, io: Tensor<3>) -> (Tensor<2>, Tensor<2>) {
        let [_b, _seq, width] = io.dims();
        let io_dim = self.io_dim();
        assert_eq!(LANES * io_dim, width, "the AR reads all 16 lanes per tick");
        san(&io);
        let io_rows = flatten_rows(io, io_dim);
        let p_rows = self.embed_fingers_rows(io_rows.clone());
        (p_rows, io_rows)
    }

    /// Shared input rim: raw io → the shared finger alphabet → the shared per-lane embedding
    /// → the model width. Returns `(in_proj input [b, seq, d_model], p_rows, io_rows)`.
    ///
    /// `io` is the rim's sequence, whose leading `primed` ticks are the pre-song rows
    /// ([`Self::null_rim_io`]) that belong to the class latents. Those latents enter the
    /// stack *below* `in_proj`, so they are dropped here and the temporal path sees the
    /// `seq − primed` real ticks alone — which is exactly why the rim sequence is the longer
    /// of the two.
    fn input_rim(
        &self,
        io: Tensor<3>,
        clock: &Option<Tensor<3>>,
        primed: usize,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>) {
        let [b, seq, _width] = io.dims();
        let (p_rows, io_rows) = self.rim_rows(io);
        let u = match &self.lane_in {
            Some(lin) => lin.forward(p_rows.clone()),
            None => p_rows.clone(),
        };
        let u = unflatten_rows(u, b, seq, LANES).narrow(1, primed, seq - primed);
        let x = cat_clock3(u, clock);
        // A clock-enabled model widened `in_proj` by the clock columns at init, so a caller
        // that forgets to supply one would otherwise fail as an opaque matmul dim mismatch
        // deep inside burn.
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
/// - every categorical segment — the finger's pitch class, octave and drum key, and the
///   instrument's group and member — feeds a *softmax*, which is shift-invariant, so a
///   one-hot passes through unchanged (`x ↦ x`);
/// - restrike and stack are sigmoid bits, so they map `x ↦ 2x − 1`.
///
/// Scaled by `β` this is an exact "hold" predictor, which is why the temporal path never
/// has to learn identity. Pure elementwise arithmetic on the input — no parameters.
///
/// The chained corrections never touch it: they are temporal content gated by `g_tmp` (see
/// [`IoAr::apply_chain_cond`]), so no interaction the octave or member head learns can
/// erode the copy.
///
/// # Shapes
///   - io `[rows, fingers·finger_width + fingers + groups + members + stack_bins]`
///   - output: same
pub fn logit_view(io: Tensor<2>, fingers: usize, finger_width: usize, stack_bins: usize) -> Tensor<2> {
    let [rows, width] = io.dims();
    let note_on_w = fingers * finger_width;
    let instrument_w = width - note_on_w - fingers - stack_bins;
    assert!(
        note_on_w + fingers + stack_bins <= width,
        "logit_view: the io layout must tile the row"
    );
    let mut parts =
        io.split_with_sizes(vec![note_on_w, fingers, instrument_w, stack_bins], 1);
    let stack = parts.pop().unwrap();
    // group and member are adjacent softmax segments and both pass through, so the two are
    // handled as one slice.
    let instrument = parts.pop().unwrap();
    let restrike = parts.pop().unwrap();
    let note_on = parts.pop().unwrap().reshape([rows * fingers, finger_width]);
    // rest sentinel → ON-gate logit sign; the key coordinates pass through (each is a
    // softmax, which is shift-invariant).
    let gate = note_on
        .clone()
        .narrow(1, 0, 1)
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let keys = note_on.narrow(1, 1, finger_width - 1);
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
    /// How many **start latents** open the sequence (see [`IoArConfig::start_latents`]).
    pub fn start_latents(&self) -> usize {
        self.layers.class_latents.len()
    }

    /// How many extra **leading** predictions the next call on `cursors` yields from the
    /// start latents: `1` while the cursor still sits at the sequence start (they have not
    /// been emitted yet), `0` for every later call.
    ///
    /// The single source of truth for the offset the whole pipeline shifts by: `forward`
    /// pairs that prediction with the pre-song rim row, the trainer slices one more target
    /// tick for it, and generation reads it out of [`Self::prime`] instead.
    pub fn primed_rows(&self, cursors: &ClassCursors) -> usize {
        usize::from(!self.bypass && self.start_latents() > 0 && cursors.stack == 0)
    }

    /// Chunked/parallel forward over a window of ticks (training + teacher-forced eval).
    ///
    /// The logits are **unconditioned** on the chained heads' first factors — see
    /// [`Self::condition_logits`] / [`Self::cond_tables`], which the returned
    /// [`ChainInputs`] feeds.
    ///
    /// `cursors` places the start latents and is advanced past this call, so passing the same
    /// value to a song's consecutive windows splices them exactly once, at the first — see
    /// [`Self::primed_rows`], which is also how many extra leading predictions come back.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` — the input ticks
    ///   - clock `[batch_size, sequence, 2K]` (optional) — one per input tick
    ///   - Output.0 logits `[batch_size, sequence + primed, 16 · io_dim]` — the NEXT tick per
    ///     position, the leading `primed` of them predicting the FIRST input tick
    ///   - Output.3 gate means `[2]` (diagnostic, inner backend)
    pub fn forward_with_caches(
        &self,
        io: Tensor<3>,
        clock: Option<Tensor<3>>,
        caches: Mamba3Caches,
        cursors: &mut ClassCursors,
    ) -> (Tensor<3>, Mamba3Caches, ChainInputs, Option<Tensor<1>>) {
        let [b, seq, _width] = io.dims();
        let primed = self.primed_rows(cursors);
        // The rim runs one tick ahead of the temporal path when the latents fire: its extra
        // leading row is the pre-song tick the primed prediction is arbitrated against.
        let io = if primed > 0 {
            let null = self.null_rim_io(b, primed, &io.device(), io.dtype());
            Tensor::cat(vec![null, io], 1)
        } else {
            io
        };
        let (x, p_rows, io_rows) = self.input_rim(io, &clock, primed);
        san(&x);
        let (x, caches) = if self.bypass {
            // Caches pass through untouched — no state is read or written. Nothing splices
            // any latents either, so the cursor is walked past this chunk by hand.
            cursors.stack += seq;
            (x, caches)
        } else {
            let before = cursors.stack;
            let (x, caches) = self.layers.forward(
                x,
                Some(caches),
                Mamba3SsdPath::SerialRecalculated(None),
                Some(cursors),
            );
            // The cursor counts user tokens AND emitted latents, so the difference is what
            // this chunk spliced — all of them (`Start`, so they lead the output) or none.
            let inserted = cursors.stack - before - seq;
            assert_eq!(
                if primed > 0 { self.start_latents() } else { 0 },
                inserted,
                "the start latents must be spliced exactly once, at the sequence start"
            );
            // Keep the LAST latent's output — the one `prime` hands back, so the recurrent
            // and chunked paths predict tick 0 from the same row — and every tick's own.
            let x = match inserted {
                0 => x,
                k => x.narrow(1, k - primed, seq + primed),
            };
            (self.norm_f.forward(x), caches)
        };
        san(&x);
        let (y, chain, gate_means) = self.output_logits(x, p_rows, io_rows);
        san(&y);
        (y, caches, chain, gate_means)
    }

    /// **Emit the start latents alone** — no io tick at all — and read the logits they
    /// predict: the seedless bootstrap, and the recurrent twin of the leading prediction
    /// [`Self::forward_with_caches`] returns.
    ///
    /// `prime` then `step` runs exactly the sequence a bare `step` would (burn-mamba's
    /// contract), so a rollout that primes once and steps thereafter is tick-for-tick what
    /// training's chunked window is.
    ///
    /// `None` when no latents were waiting — none configured, [`IoArConfig::bypass`], or the
    /// cursor already past them — and the caches then come back untouched.
    ///
    /// # Shapes
    ///   - Output.0 logits `[batch, 16 · io_dim]` (unconditioned — see [`Self::cond_tables`])
    pub fn prime(
        &self,
        batch: usize,
        caches: Mamba3Caches,
        cursors: &mut ClassCursors,
    ) -> (Option<(Tensor<2>, ChainInputs)>, Mamba3Caches) {
        if self.bypass {
            return (None, caches);
        }
        let (out, caches) = self.layers.prime(batch, Some(caches), Some(cursors));
        // Given caches, `prime` always returns them (unchanged when nothing ran).
        let caches = caches.expect("prime was handed caches, so it hands them back");
        let Some(out) = out else {
            return (None, caches);
        };
        let x = self.norm_f.forward(out).unsqueeze_dim::<3>(1);
        san(&x);
        // No previous tick exists yet, so the rim reads the pre-song row.
        let null = self.null_rim_io(batch, 1, &x.device(), x.dtype());
        let (p_rows, io_rows) = self.rim_rows(null);
        let (y, chain, _gate_means) = self.output_logits(x, p_rows, io_rows);
        san(&y);
        (Some((y.squeeze_dim(1), chain)), caches)
    }

    /// Single-tick recurrent variant (generation).
    ///
    /// Any latents still waiting on `cursors` are emitted *before* this tick and only shape
    /// the state — the returned logits are always this tick's. Read them out with
    /// [`Self::prime`] instead, which is the same emission split off as its own call.
    ///
    /// # Shapes
    ///   - io `[batch_size, 16 · io_dim]`; clock `[batch_size, 2K]` (optional)
    ///   - Output.0 logits `[batch_size, 16 · io_dim]` (unconditioned — see
    ///     [`Self::cond_tables`])
    pub fn step(
        &self,
        io: Tensor<2>,
        clock: Option<Tensor<2>>,
        caches: Mamba3Caches,
        cursors: &mut ClassCursors,
    ) -> (Tensor<2>, Mamba3Caches, ChainInputs) {
        let clock3 = clock.map(|c| c.unsqueeze_dim::<3>(1));
        let (x, p_rows, io_rows) = self.input_rim(io.unsqueeze_dim::<3>(1), &clock3, 0);
        let (x, caches) = if self.bypass {
            cursors.stack += 1;
            (x, caches)
        } else {
            let (x, caches) =
                self.layers
                    .step(x.squeeze_dim(1), Some(caches), Some(cursors));
            (self.norm_f.forward(x).unsqueeze_dim::<3>(1), caches)
        };
        let (y, chain, _gate_means) = self.output_logits(x, p_rows, io_rows);
        (y.squeeze_dim(1), caches, chain)
    }

    /// **Teacher-forced next-tick prediction** over one window, with the full head stack.
    ///
    /// The window is both the input and the target: input ticks `0..T-1` predict target
    /// ticks `1..T`. The clock is **output-aligned** — input tick `i` is paired with
    /// `clock[i+1]`, the position of the tick being *predicted* — so the model is told where
    /// its answer sits instead of having to re-derive it by accumulation (generation feeds
    /// the same alignment).
    ///
    /// **The start latents add one target at the front.** On the call that splices them
    /// ([`Self::primed_rows`] — a song's first window) tick `0` is a target too, predicted
    /// from the latents rather than from a tick, so the target range opens at `0` instead of
    /// `1`. The primed row rides no clock: it enters below `in_proj`, and its position is `0`
    /// by construction.
    ///
    /// The 16 lanes are scored by folding the lane axis into the batch axis
    /// ([`fold_lanes`]), so every head sees a plain `[batch, sequence, io_dim]` stream.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` (`sequence > 1`)
    ///   - clock `[batch_size, sequence, 2K]` (optional)
    ///   - valid_mask / loss_weight `[batch_size, sequence - 1 + primed, 16]` (optional)
    ///   - collection `[batch_size, sequence - 1 + primed, 16 · 12]` (optional, inner backend)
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
        cursors: &mut ClassCursors,
        config: &IoConfig,
    ) -> (regression::RegressionOutputIo, Mamba3Caches) {
        let [b, sequence, _w] = io.dims();
        assert!(
            sequence > 1,
            "a teacher-forced window needs at least one input tick and one target tick"
        );
        let n = sequence - 1;
        let primed = self.primed_rows(cursors);
        let inputs = io.clone().narrow(1, 0, n);
        // one target per prediction: the `n` tick outputs, plus the primed one when the
        // latents fire — then the window's opening tick is supervised too.
        let targets = io.narrow(1, 1 - primed, n + primed);
        let clock = clock.map(|c| c.narrow(1, 1, n));
        for (name, side) in [
            ("valid_mask", &valid_mask),
            ("loss_weight", &loss_weight),
            ("collection", &collection),
        ] {
            if let Some(side) = side {
                assert_eq!(
                    n + primed,
                    side.dims()[1],
                    "{name} carries one row per TARGET tick, and the start latents add one \
                     (see IoAr::primed_rows)"
                );
            }
        }

        let (logits, caches, chain, gate_means) =
            self.forward_with_caches(inputs, clock, caches, cursors);
        assert_eq!(n + primed, logits.dims()[1]);
        // Finish the chained heads against the TARGET row. Exact for both jobs: the loss
        // wants `P(octave | true pitch class)` by definition, and for argmax correctness the
        // target and predicted conditionings coincide whenever the first factor is right —
        // and when it is wrong the tick is already counted incorrect.
        let logits = self.condition_logits(logits, targets.clone().detach(), &chain);
        let io_dim = self.io_dim();
        // Which folded batch rows are the drum lane. `fold_lanes` lays rows out as
        // `batch · LANES + lane`, so it is every 16th row. A loss-side constant, created on
        // the logits' device (never lifted onto it — see CLAUDE.md §Autodiff device
        // discipline); `regression_loss` strips its own metric copy.
        let drum_mask = {
            let rows = b * LANES;
            let flags: Vec<f32> = (0..rows)
                .map(|r| f32::from(r % LANES == crate::song::instruments::DRUM_LANE))
                .collect();
            Tensor::<1>::from_data(burn::tensor::TensorData::new(flags, [rows]), &logits.device())
                .reshape([rows, 1])
                .cast(logits.dtype())
        };
        let mut output = regression::regression_loss(
            fold_lanes(targets, io_dim),
            fold_lanes(logits, io_dim),
            note_loss_scale,
            valid_mask.map(|w| fold_lanes(w, 1)),
            loss_weight.map(|w| fold_lanes(w, 1)),
            collection.map(|c| fold_lanes(c, 12)),
            Some(drum_mask),
            config,
        );
        output.path_gate_means = gate_means;
        (output, caches)
    }
}

#[cfg(test)]
mod tests;
