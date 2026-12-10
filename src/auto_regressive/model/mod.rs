//! The **io autoregressor**: one Mamba-3 layer stack. It reads a whole tick of the grid (the
//! stacked io of all 16 lanes). It predicts the io logits of the **next** tick.
//!
//! This is the whole model. The stacked grammar (see `song::note_sequence`) is the command
//! grammar of the model. A musical step in which `c` fingers change becomes `c` ticks, with one
//! change in each tick. So the prediction problem of one tick is small. The output heads need
//! no joint distribution over all the changes of a musical step. These heads are the note gate
//! and the key of each finger, the restrike, the instrument and the stack bit.
//!
//! ```text
//! P_t[ch] = E_finger(io_t[ch])                  # per finger [note gate | coords·E]      → f_io
//! u_t[ch] = lane_in(P_t[ch])                    # shared Linear(f_io → d_l)              → d_l
//! x       = RmsNorm( mamba([S_0 … S_{k-1} | in_proj([u_t[0] … u_t[15] | clock_t])]) )
//!                                               # S_i = start latents, d_model wide, no in_proj.
//!                                               # Spliced once (cursor at 0). The output at
//!                                               # S_{k-1} predicts tick 0 against the pre-song io
//! q_t[ch] = early_out_proj(x)[ch]               # d_model → 16·d_q, the context of the chains
//! y_t[ch] = expand_fingers(lane_out(q_t[ch]))   # Linear(d_q → f_io), then E' per finger → io
//! g_tmp, g_rim_copy = σ(rim_gate_proj(x))       # 2 × 16 × (fingers+4) column groups, init-open
//! v_t[ch] = softplus(veto_proj(q_t[ch]))        # rectified veto, 2·fingers+1 columns, no rim gate
//! rim_copy_t[ch] = β ⊙ logit_view(io_t[ch])     # the rim copy
//!                  [+ expand_nobias(combiner(P_t[ch]))]       # optional zero-init delta
//! y_t[ch] = g_tmp ⊙ y_t[ch] + g_rim_copy ⊙ rim_copy_t[ch] − scatter(v_t[ch])
//!           [+ prev_to_out(P_t[ch])]                          # optional always-on skip
//!
//! f_io    = fingers·(1 + d_f) + tail = 8·(1 + 48) + 45 = 437 # the factored view, d_f = 48
//! coords  = 1 + pc + octave + drum − 1 = 88                  # what d_f compresses
//! ```
//!
//! `scatter` writes the veto into the sigmoid columns only (each note gate, each restrike bit,
//! the stack bit). It writes zeros over the softmax columns, where a constant shift changes
//! nothing. `veto_proj` starts at `W = 0` and `b = −2` (ADR-0003, [`IoArConfig::silence_veto`]).
//! The io width and its layout are in [`crate::song::io`].
//!
//! [`logit_view`] reads the io of a lane tick as the logits that give the same io again. Its
//! doc gives the reason of each line:
//!
//! ```text
//! note gate (column 0 of a finger)              : x ↦ 1 − 2x     # io rest sentinel → logit
//! pc | octave | drum | group | member | change  : x ↦ x          # softmax, shift-invariant
//! stack, acting                                 : x ↦ 2x − 1     # single centered columns
//! restrike                                      : x ↦ 2·stack·x − 1
//!                                                 = stack·(2x − 1) + (1 − stack)·(−1)
//! ```
//!
//! **The chained heads** ([`ChainCond`], [`IoArConfig::named_cond`]) then correct the second
//! factor of each chain, given the outcome of the first factor:
//!
//! ```text
//! Δoct[f] = (code(q)·U_oct)[pc_f] + A_oct[pc_f]  # code(q) = V·q (rank r), or q (full rank)
//! Δmem    = (code(q)·U_mem)[group] + A_mem[group]
//! Δnamed  = expand_fingers(named_out(q))         # zero-init Linear(d_q → f_io), io-wide
//! y[octave columns of finger f] += g_tmp[f] · Δoct[f]
//! y[member columns]             += g_tmp[instr] · Δmem
//! y                             += g_tmp ⊙ named_mask(acting, change) ⊙ Δnamed
//! ```
//!
//! `U`, `A` and `named_out` start at zero, so training starts at the independent product. The
//! selector is the target tick in training and the drawn outcome in generation. The
//! corrections are temporal content, so `g_tmp` scales them and the rim copy stays an exact
//! hold. `named_mask` is the `acting` column of the lane times its `change` one-hot. It
//! selects only the columns of the named slot: the key block and the restrike bit of one
//! finger, or both instrument axes. The scheduler columns (stack, acting, change) get
//! nothing, because a correction of the scheduler on its own draw is circular.
//!
//! **Two alphabets are shared, so the model learns nothing 16 times or 8 times.** `lane_in`
//! and `lane_out` are the lane alphabet: one io language for all the lanes. The per-lane
//! columns of `in_proj` and `early_out_proj` carry the identity of the lane.
//!
//! `finger_embed` and `finger_unembed` are the finger alphabet: one *coordinate* language for
//! all the fingers. The chained keys still need it (see [`IoArConfig::finger_factor_dim`]).
//! The split makes a pitch class 12 columns instead of 128. But without the shared alphabet,
//! it is still **12 columns for each finger**, and the register bands of `MovingHand` starve
//! most `(finger, octave)` cells by construction.
//!
//! **The two maps of each alphabet can also be TIED across the rims**
//! ([`IoArConfig::tie_finger_alphabet`], [`IoArConfig::tie_lane_alphabet`]). A coordinate (or
//! an io feature) is then one direction, not two. Each occurrence of it trains that direction,
//! as an input *and* as a target. A tie shares weights only: the output map keeps its own bias
//! and one learnable output scale ([`TiedOut`]).
//!
//! Three more knobs share the state rim:
//!
//! - [`IoArConfig::tie_rims`] ties the state rim in the same way.
//! - [`IoArConfig::rim_gate_from_query`] reads the rim gates from the query of each lane, not
//!   from the state. Then the 16 lanes do not learn 16 different arbitration policies.
//! - [`IoArConfig::lane_address_rank`] factors the per-lane rim blocks into a per-lane address
//!   into ONE shared `r`-dimensional bottleneck. Under `LaneOrder::Random`, the 15 lanes that
//!   are not the drum lane are exchangeable, and this knob uses that fact.
//!
//! ```text
//! tie_finger_alphabet : E'       = Eᵀ                      owner finger_embed  (needs d_f)
//! tie_lane_alphabet   : lane_out = lane_inᵀ                owner lane_in       (needs d_l = d_q)
//! tie_rims            : early_out_proj = in_proj[lanes]ᵀ   owner in_proj       (clock rows free)
//! rim_gate_from_query : σ(Linear(d_q → 2·rim_gate_slots)) on q_t[ch], shared over the 16 lanes
//! lane_address_rank r : a_t = Σ_c N_c u_t[c] ;  x = in_proj([a_t | clock]) ;  q_t[c] = M_c·read(x)
//!                       N_c : d_l → r,  M_c : r → d_q  (per lane; M_c = N_cᵀ under tie_rims)
//! ```
//!
//! The mirrored side of a tie owns no weight. It reads the weight of the owner, transposed,
//! at the use site. So one [`Param`] exists for each pair. Each knob is its own A/B knob,
//! and each one changes the param set.
//!
//! **The output heads are chained, not independent** ([`ChainCond`]). A key is
//! `P(pitch class) · P(octave | pitch class)` and an instrument `P(group) · P(member |
//! group)`. Two *independent* softmaxes give a rank-1 table. A model that hesitates between C2
//! and D4 then puts the same mass on the phantoms C4 and D2. The chain rule is an identity, so
//! the pair holds exactly what one wide softmax holds.
//!
//! The drum lane (lane 9) has no key split, because a GM drum number names a sound, not a
//! pitch. It keeps a flat softmax over [`DRUM_KEYS`].
//!
//! **The sequence opens on the start latents.** The layer stack inserts `k` learnable
//! `d_model` vectors ([`IoArConfig::start_latents`]) below `in_proj`. The output at the
//! **last** start latent predicts grid tick 0. So the first tick of the song is a supervised
//! target like each other tick. Generation primes the same start latents ([`IoAr::prime`]),
//! and needs no synthetic input. The rim is a function of *the previous tick*, so at that
//! position it reads the pre-song io (`IoAr::pre_song_io`).
//!
//! **The model needs the rim copy.** One `d_model` vector must serve all 16 lanes. It can do
//! this only because the holds cost nothing, on the frozen lanes too. The io tick is a hard
//! 0/1 vector in exactly the layout of the logits. So "the next tick repeats this one" is a
//! *fixed* affine map ([`logit_view`]), times a learnable scale `β` for each column group. The
//! temporal path does not have to learn it.
//!
//! From training step 0 the model predicts the holds correctly, and the temporal path owes
//! only the changed ticks. Read `joint/changed`, never the rate over all lane ticks, which the
//! holds make high (see `regression::JointMetrics`).
//!
//! **The layer stack** is burn-stack's `Layers<Mamba3>`, built through
//! `LayersBuilder::<Mamba3Config>`. The experiment config sets `RotationKind::Complex2D` at a
//! rotation range of 2.0. The model sets each `LayersBuilder` knob that it does not use to
//! off, and it gives the stack no padding mask. So no default of burn-stack decides the layer
//! stack of a run.
//!
//! Two knobs of the layer stack are A/B knobs: a feed-forward part in each layer
//! ([`IoArConfig::mlp_dim`]) and Multi-Gate Residuals ([`IoArConfig::residuals`]). Both are
//! point-wise in the sequence, so they keep the parity below. Two tests hold it:
//! `the_mlp_knob_allocates_one_sub_block_per_layer_and_keeps_step_parity` and
//! `the_multi_gate_knob_replaces_the_additive_skip_and_keeps_every_path_in_parity`.
//!
//! **Three calls must agree tick for tick.** [`IoAr::forward_with_caches`] is the chunked
//! call of training, with the scan options of [`IoArConfig::scan_options`]. [`IoAr::step`] is
//! the recurrent decode of generation. [`IoAr::prime`] emits the start latents alone, with no
//! io. `prime` then `step` runs what a bare `step` runs.
//!
//! The tests `step_matches_the_chunked_forward_tick_by_tick` and
//! `prime_then_step_matches_the_chunked_forward_under_start_latents` hold this, with a chunk
//! length of 2, so that they cross chunk boundaries. The cache of the stack is one
//! `Mamba3Cache` for each layer, from `Layers::zero_caches`. The trainer carries it from one
//! window to the next with burn-stack's `cache_detach`.
//!
//! **The caller carries the class-latent cursors.** burn-stack's layer stack owns the
//! parameter of the start latents and their place in the sequence. This crate owns one
//! `ClassCursors` for each sequence, and gives it to each forward, `step` and `prime` of
//! that sequence. So the latents fire once, at the start of the song.
//!
//! The trainer creates one set for each epoch, with the grid length of the song as the
//! length hint. A rollout creates one `ClassCursors::stream()` for each song.
//! [`IoAr::primed_predictions`] is the one source of truth for the extra leading prediction
//! of a call.

use crate::song::clock::{ClockConfig, cat_clock3};
use crate::song::instruments::{DRUM_KEYS, INSTRUMENT_GROUP_BINS, INSTRUMENT_MEMBER_BINS};
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;

pub mod regression;

/// The init bias of a rim gate: `sigmoid(4) ≈ 0.982`. So a new rim gate is almost open, and
/// training learns to *close* it.
pub(crate) const RIM_GATE_OPEN_BIAS: f32 = 4.0;

/// The init bias of the **rectified veto** ([`IoArConfig::silence_veto`]), inside the softplus.
///
/// This bias is NOT so negative that the term goes to zero. `softplus' = σ`, so in the left
/// tail the value and the gradient are the *same* number. An "exact no-op at init" costs as
/// many orders of magnitude of gradient as it gains in no-op. At init, the term must have no
/// **structure**, and the zero-init weight gives that. At `b = −2` the term is a *constant*
/// `softplus(−2) = 0.1269` on each column, lane and tick. That constant is a bias, and the own
/// bias of the output rim absorbs it in one or two training steps.
///
/// But `∂v/∂W = σ(−2)·q = 0.119·q ≠ 0`, so the weight moves at once. For this reason the veto
/// has no learnable output scale (the [`TiedOut`] / ReZero idiom). A scale with init 0 also
/// makes the gradient of the weight zero. It also gives the SIGN of the term to one global
/// scalar statistic in the first training steps. [`IoArConfig::silence_veto`] tells why the
/// sign is the important part.
pub(crate) const VETO_INIT_BIAS: f32 = -2.0;

/// The number of lanes that the model reads and writes at each tick. MIDI has 16 channels, so
/// this number is fixed.
pub const LANES: usize = 16;

/// The config of [`IoAr`]: the layer stack, the io layout of a lane, the rims and the output
/// heads. Each field is an A/B knob or a layout fact.
#[derive(Config, Debug)]
pub struct IoArConfig {
    /// Number of [`Mamba3`] layers.
    pub n_layer: usize,
    /// Configuration for each [`Mamba3`] block.
    pub mamba_block: Mamba3Config,
    /// The **scan options** of the chunked forward: burn-mamba's [`Mamba3ScanOptions`]. They
    /// set the SSD path, the chunk length of the scan and the pathway. The training windows
    /// and the teacher-forced span (`generation::chunked_span`) run that forward. The
    /// recurrent `step` and `prime` do not chunk, so they never read this field.
    ///
    /// This is a cost knob, not a model knob. The scan pads the sequence to a multiple of the
    /// chunk length with positions that change nothing. Each set of scan options computes the
    /// same values and gradients, to float rounding. Only the shape of the work changes (speed,
    /// VRAM), and the param set does not change. It is a config field, so a model config that
    /// does not have it does not load (the Code rules of `CLAUDE.md`).
    ///
    /// A chunk length of `None` gives the choice to the optimum of burn-mamba (about
    /// `√(state_rank · per_head_dim) / mimo_rank`). That rule can change upstream, so a
    /// production config sets a length. The tiny test configs set `Some(2)`, so the parity
    /// tests cross the chunk boundaries and the padding of the scan.
    #[config(default = "Mamba3ScanOptions::new(SsdPath::SerialRecalculated)")]
    pub scan_options: Mamba3ScanOptions,

    // ---- the io layout of one lane (a copy of `IoConfig`, set by [`Self::with_io_layout`]) ----
    /// The number of note-on fingers of a lane.
    #[config(default = 8)]
    pub note_on_fingers: usize,
    /// The number of pitch-class columns of a finger.
    #[config(default = 12)]
    pub key_pc_bins: usize,
    /// The number of octave columns of a finger.
    #[config(default = 11)]
    pub key_octave_bins: usize,
    /// The number of drum-key columns of a finger (one for each key of [`DRUM_KEYS`]).
    #[config(default = "DRUM_KEYS.len()")]
    pub drum_key_bins: usize,
    /// The number of instrument-group columns of a lane.
    #[config(default = "INSTRUMENT_GROUP_BINS")]
    pub instrument_group_bins: usize,
    /// The number of instrument-member columns of a lane.
    #[config(default = "INSTRUMENT_MEMBER_BINS")]
    pub instrument_member_bins: usize,
    /// The width of the stack bit (1).
    #[config(default = 1)]
    pub stack_bins: usize,
    /// The width of the acting column (1).
    #[config(default = 1)]
    pub acting_bins: usize,
    /// The width of the change slot one-hot: the instrument, then one column for each finger.
    #[config(default = 9)]
    pub change_bins: usize,

    /// The synthetic positional clock. The model concatenates it to the input of each tick,
    /// so it adds [`ClockConfig::dim`] columns to `in_proj`. The clock advances once for each
    /// musical step. A stack does not advance it (see `song::clock::ClockCursor`).
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,

    /// The number of learnable **start latents** ([`ClassLatent::Start`]) that open each
    /// sequence. They are `d_model`-wide vectors that the layer stack inserts *below* the first
    /// layer, so they do not go through `in_proj`. They are not io ticks and have no io
    /// meaning. They carry only state.
    ///
    /// **The start latents make the first tick of the song a target.** Without them, the
    /// first tick of the grid can only be an input, because nothing comes before it. Then no
    /// loss supervises how a song opens, and a free run needs a synthetic first input that
    /// training never showed. With them, `k` learned vectors prepare the state, and the output
    /// at the **last** one predicts grid tick 0. This gives one extra leading prediction for
    /// each sequence, in training (`forward`) and in generation (`prime`). The first `k − 1`
    /// latents only shape the state: nothing reads their outputs.
    ///
    /// `0` turns the start latents off, and the first tick is then an input only (the A/B
    /// control). [`Self::bypass`] runs no temporal path, so it needs `0`.
    #[config(default = 2)]
    pub start_latents: usize,

    /// A copy of [`IoConfig::opening_lead_in`] (see [`Self::with_io_layout`]). It is the only
    /// fact of the data that the model needs. The model needs it only for the **pre-song io**:
    /// the stack bit that the rim copy reads at the primed position, with no previous tick.
    /// With the lead-in on, grid tick 0 opens a musical step of `LANES` ticks, so "more ticks
    /// follow" is `1`.
    #[config(default = true)]
    pub opening_lead_in: bool,

    /// The **finger alphabet**, shared by all the fingers *and* all the lanes. With
    /// `Some(d_f)`, the input rim reads the coordinate columns of each finger through ONE
    /// bias-free `Linear(coords → d_f)`. The coordinate columns are the pitch class, the
    /// octave and the drum key: all of the block after the note gate. The output rim writes
    /// them through ONE `Linear(d_f → coords)`, with a bias for each coordinate. The note-gate
    /// column of each finger and the restrike/instrument/stack tail stay dense.
    ///
    /// `None` gives dense projections. A record does not load across a change of this field.
    ///
    /// **Without it, "octave 4" is 8 unrelated columns of `lane_out`, one for each finger.**
    /// The `MovingHand` layout gives the fingers new labels, so that the index follows the
    /// pitch. So finger 0 almost never sees a high octave, and finger 7 almost never sees a low
    /// one. Those `(finger, coordinate)` cells starve by construction, and a cold onset falls
    /// on weights near their init. The drum block is worse: 65 columns × 8 fingers, and only
    /// lane 9 trains them.
    ///
    /// With the alphabet, each strike of a coordinate by ANY finger of ANY lane trains the
    /// same direction. The query of the finger then gives only the register and the context.
    ///
    /// `d_f` must be **strictly less** than the coordinate width, because the sharing IS the
    /// bottleneck. At `d_f = coords` the shared map is invertible. The weights of each finger
    /// after it can then undo it, and the constraint is lost.
    ///
    /// The two maps are **untied** unless [`Self::tie_finger_alphabet`] ties them.
    #[config(default = "None")]
    pub finger_factor_dim: Option<usize>,

    /// The interaction capacity of the chain from the pitch class to the **octave** head (see
    /// [`ChainCond`]). `Some(0)` is a static bias table, with no context. `Some(r)` is an
    /// `r`-dimensional learned basis of correction patterns. `None` is the full map, which at
    /// `12 × 11` has a rank of only 132.
    ///
    /// This is not an io-layout decision. The io is the same, byte for byte, at each setting.
    /// So this knob is the ablation dial for "how far must the joint move from independence".
    #[config(default = "Some(16)")]
    pub octave_cond_rank: Option<usize>,

    /// The same dial for the chain from the group to the instrument **member** head. Full is
    /// rank 144 (`18 × 8`). The corpus changes the instrument about once for each lane in each
    /// song, so this chain gets much less signal than the octave chain.
    #[config(default = "Some(8)")]
    pub member_cond_rank: Option<usize>,

    /// The **lane alphabet** on the input rim. With `Some(d_l)`, one bias-free
    /// `Linear(factored_io_dim → d_l)` embeds the tick of *each* lane before `in_proj`. All 16
    /// lanes use the same io language, so the alphabet is the same for each lane by
    /// construction. The per-lane columns of `in_proj` carry the identity of the lane. `None`
    /// is dense: each lane gives `in_proj` its full factored width.
    #[config(default = "None")]
    pub lane_factor_dim: Option<usize>,

    /// The output-rim twin of [`Self::lane_factor_dim`]. `early_out_proj` emits one *query*
    /// of width `d_q` for each of the 16 lanes, and one shared `Linear(d_q → factored_io_dim)`
    /// maps each query back to io. `None` is dense.
    #[config(default = "None")]
    pub lane_out_dim: Option<usize>,

    /// **Tie the two maps of the finger alphabet**: the output map becomes `E' = Eᵀ`. Then a
    /// coordinate has ONE direction in the alphabet, and each strike of it trains that
    /// direction, as an input *and* as a target. This is the usual tied embedding, one level
    /// down. [`Self::finger_factor_dim`] shares across the fingers and the lanes. This knob
    /// also shares across the two rims.
    ///
    /// Only the **weights** are shared. The output map keeps its own bias for each coordinate
    /// and one learnable output scale ([`TiedOut`]). The input side reads hard 0/1 io and the
    /// output side emits logits. The tie makes the weight magnitude that of the input side.
    /// Needs [`Self::finger_factor_dim`]. A record does not load across a change of this
    /// field.
    #[config(default = false)]
    pub tie_finger_alphabet: bool,

    /// **Tie the two maps of the lane alphabet**: `lane_out = lane_inᵀ`. This is the same
    /// argument, one level up. The io language of the lanes gets one direction for each io
    /// feature, not two.
    ///
    /// It works together with [`Self::tie_finger_alphabet`]. With both on, the code of a tick
    /// and the query that emits it again are in the same basis. So "the next tick repeats this
    /// one" is the identity direction there. The rim copy uses this property, and the tie
    /// lets the temporal path use it too.
    ///
    /// Needs `lane_factor_dim == lane_out_dim` (both `Some`). While the tie is on, the two
    /// fields are one value and cannot change apart.
    #[config(default = false)]
    pub tie_lane_alphabet: bool,

    /// **Tie the state rim**: `early_out_proj` becomes the lane rows of `in_proj`, transposed.
    /// *A lane reads from the same residual-stream direction that it writes into.* The clock
    /// rows (input only, so they have no output twin) and the two biases stay untied. The tied
    /// `early_out_proj` keeps its own scale.
    ///
    /// This is a **stronger claim** than the two alphabet ties. Those tie a vocabulary (the
    /// same io language at the two ends). This knob ties the read/write subspace of the state
    /// across the whole Mamba stack. So it needs its own A/B.
    ///
    /// Needs [`Self::rim_in_width`] `==` [`Self::rim_out_width`]. When dense, that is
    /// `lane_factor_dim == lane_out_dim`. Under [`Self::lane_address_rank`] it is always true,
    /// because the two widths are the address rank. Under that factorization the tie holds at
    /// **both** levels. It ties the shared write to the shared read. It ties the address of
    /// each lane to its own read map.
    #[config(default = false)]
    pub tie_rims: bool,

    /// Read the rim gates from the **query** of each lane (`Linear(d_q → 2·rim_gate_slots)`,
    /// shared by the 16 lanes), not from the shared state (`Linear(d_model →
    /// 2·16·rim_gate_slots)`, with per-lane columns).
    ///
    /// Without this knob, `rim_gate_proj` is the last rim part with per-lane columns of its
    /// own. Then each of the 16 lanes learns its own arbitration policy between the temporal
    /// path and the rim copy, from zero.
    ///
    /// The other rim parts obey the rule that makes lane sharing safe. *All the lanes can
    /// share a map of the code or the query of a lane.* The reason is that `in_proj` /
    /// `early_out_proj` already put the identity of the lane in. The rectified veto reads the
    /// query of its lane, and the rim gate does not.
    ///
    /// At `d_q = 256` and `d_model = 384`, this knob gives about 6k parameters instead of
    /// about 148k (`rim_gate_slots = 12`). The rim gate then goes through the same `d_q`
    /// bottleneck as the content of its lane. [`Self::bypass`] computes no query, so it cannot
    /// use this knob.
    #[config(default = false)]
    pub rim_gate_from_query: bool,

    /// The **addressing × decoding** factorization of the per-lane state rim. The model does
    /// not use 16 independent `d_l → d_model` writes and 16 independent `d_model → d_q` reads.
    /// Each lane addresses one shared `r`-dimensional bottleneck.
    ///
    /// ```text
    /// in :  a_t = Σ_c N_c · u_t[c]              N_c : d_l → r     (per lane)
    ///       x   = in_proj([a_t | clock_t])      in_proj : r → d_model  (SHARED write)
    /// out:  c_t = early_out_proj(x)             early_out_proj : d_model → r (SHARED read)
    ///       q_t[c] = M_c · c_t                  M_c : r → d_q     (per lane)
    /// ```
    ///
    /// **The reason**: under [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random),
    /// each parse puts the 15 lanes that are not the drum lane in a uniform permutation. So
    /// they are exchangeable by construction. Their per-lane rim blocks are 15 copies that
    /// learn the same statistics. At the production config, they are about 2.9M of the 3.17M
    /// parameters of the rim.
    ///
    /// To tie these blocks directly collapses the model. The same read columns give the same
    /// queries, and all 15 lanes then predict the same notes. So the sharing goes into the
    /// *decode*. All the lanes write into and read from ONE `r`-dimensional subspace of the
    /// state. The identity of a lane is only the address that selects the part of that lane.
    ///
    /// This is a **real bottleneck on the two rims**. The model sums the 16-lane input of a
    /// tick into `r` numbers before it enters the state. The output rim reads `r` of the
    /// `d_model` dimensions of the state. `r` must stay strictly less than `d_model`. At
    /// `r = d_model` the shared write is invertible and the per-lane maps can undo it, so the
    /// lanes share nothing (the same argument as [`Self::finger_factor_dim`]).
    #[config(default = "None")]
    pub lane_address_rank: Option<usize>,

    /// The **rim copy**: "the next tick repeats this one", at no cost. The input io tick has
    /// the layout of the logits already. So the rim copy is the fixed affine map
    /// [`logit_view`], times a learnable scale `β` for each column group, times the rim gate
    /// `g_rim_copy`. The column groups are each finger, the instrument, the stack bit, the
    /// acting column and the change slot.
    ///
    /// The holds (most of the lane ticks, the frozen lanes too) are then correct from training
    /// step 0. The temporal path owes only the changed ticks. With `false`, the temporal
    /// path must learn the identity through the state. A record does not load across a change
    /// of this field.
    #[config(default = true)]
    pub rim_copy: bool,

    /// The initial value of the scale `β` of the rim copy, for each column group. It sets how
    /// sharp the "same again" prediction is at the start. A sigmoid column reads `σ(±β)`. A
    /// softmax of `n` columns puts `e^β/(e^β + n − 1)` on the held column (≈0.97 for the 12
    /// pitch classes at 6.0). Training changes `β`. This is only the starting point.
    #[config(default = 6.0)]
    pub rim_copy_scale_init: f32,

    /// Add a learnable **delta** to the rim copy: a zero-init `Linear(factored → factored)`
    /// (shared by the lanes). The shared finger output map expands its output *without* the
    /// bias of each coordinate (the temporal path adds `b_k` once). At init it is an exact
    /// no-op. Needs [`Self::rim_copy`].
    #[config(default = false)]
    pub rim_copy_combiner: bool,

    /// The **rectified veto**: an additive correction in one direction that no rim gate
    /// scales. The term `−softplus(Linear(d_q → 2·fingers + stack))` reads the query of each
    /// lane. The output rim subtracts it from each **sigmoid** logit of the lane tick
    /// (ADR-0003). These are the note gate and the restrike bit of each finger, and the stack
    /// bit.
    ///
    /// **A multiplicative silence gate cannot veto.** It scales a logit by `σ ∈ (0, 1)`, and
    /// a scale only moves a logit toward **0**, where `σ(0) = 0.5`. So a "fully closed" gate
    /// gives maximum doubt, not silence. On a resting finger at the `ℓ ≈ −9` of the rim copy,
    /// it *increases* the probability of a note by about 4000×. On a false positive, the best
    /// it can get is a coin flip.
    ///
    /// On the softmax segments, `×g` is a **temperature**: a closing gate makes the key more
    /// random. Such a gate also acts before [`IoAr::condition_logits`]. So it makes the
    /// octave/member *base* flat but keeps the zero-init chain correction at full size. The
    /// two factors of a chained head then disagree.
    ///
    /// Four properties make the veto work:
    ///
    /// - **Additive and rectified.** The output rim subtracts `softplus ≥ 0`. So the term is
    ///   off most of the time and has no upper limit when it is on. It can push a logit past
    ///   the decision boundary, which is what a "veto" must do.
    /// - **Outside the rim gates.** No rim gate scales it. When `g_rim_copy` is wide open, the
    ///   rim copy argues to hold: a sounding finger keeps its sound, and a restrike repeats.
    ///   The temporal path can oppose it only through `g_tmp`, and the model can close `g_tmp`
    ///   on that same column group. A downward term outside the rim gates is the one term that
    ///   can always oppose a wide-open rim copy. A note that the rim copy holds and that must
    ///   stop is the most audible failure of a free run.
    /// - **One fixed sign.** A term in *two directions* outside the rim gates, on the
    ///   note-gate column, takes that column out of the rim gates. The free holds of the rim
    ///   copy then go too, and the whole design needs them.
    /// - **It reads `q`, not the input tick.** An onset in one lane can bleed into another
    ///   lane at the same tick. A function of the previous io of the lane itself is the same
    ///   for the two populations, so it cannot show the bleed. Only the state has that
    ///   information. Also, `q` is smaller (`d_q < f_io`) and adds new information:
    ///   `rim_copy_t` already encodes "the finger was resting" by its structure.
    ///
    /// **Each sigmoid column gets a veto. The softmax segments get nothing, because a veto
    /// there does nothing.** A uniform additive shift on a softmax is the exact identity. So a
    /// veto on the pitch class, octave, drum key, group or member is a no-op with parameters.
    ///
    /// The note-gate column and the restrike column of a finger get **separate** veto columns.
    /// They encode different predicates (the note exists, versus the attack of a note that
    /// exists) over different populations. The restrike loss reads only the fingers that
    /// sound in the target. With one shared value, the many sustains with no restrike can
    /// push the veto *up* on the note gate of a correct note.
    ///
    /// On the stack bit, the fixed sign of the veto points toward **settling sooner**. The
    /// runaway guard of [`crate::auto_regressive::generation`] already defends that direction.
    /// So the risk that the veto adds is stacks that end too soon, not stacks with no end.
    ///
    /// [`Self::bypass`] has no temporal query to read, so the veto does nothing under it.
    /// `false` is the A/B control.
    #[config(default = true)]
    pub silence_veto: bool,

    /// **The scheduler → content chain.** A zero-init `Linear(d_q → factored_io)`. The shared
    /// finger alphabet expands its output. The model adds it to the logits **of the one named
    /// slot**: the `acting` column of the lane times its `change` one-hot. The other columns
    /// of the lane tick do not change.
    ///
    /// The stacked grammar needs this chain. `acting` × `change` tells which change slot of
    /// which lane moves at this tick. The content heads tell the value of each change slot.
    ///
    /// Without the chain, generation draws the two from the logits of one lane tick, and
    /// nothing joins them. The content head then answers a MARGINAL: "does finger f sound at
    /// the next tick?". The correct answer to it is "it holds", because 15 lanes of 16 hold.
    /// But generation reads a CONDITIONAL: "finger f changes, so to what?".
    ///
    /// A measurement without the chain: 88 of 248 teacher-forced change ticks decoded a named
    /// slot that does not move. 79 of them were missed onsets. On each of those 79, the
    /// pitch-class head gave the correct class, and only the note gate refused, at a median
    /// logit of −1.22.
    ///
    /// This is the construction of [`Self::octave_cond_rank`] / [`Self::member_cond_rank`],
    /// one level up (ADR-0004). The base logits stay the marginal. The rim copy predicts the
    /// marginal at low cost, `joint/changed` scores it, and the other fifteen lanes need it.
    /// A **zero-init** correction carries "you are the change, so here is the difference".
    /// Only the ticks where the change slot is named train it. So training starts at the
    /// plain independent product, and weight decay charges for each move away from it.
    ///
    /// The selector is the target tick in training and the drawn `(acting, change)` in
    /// generation, as in the other two chains. The two are columns of the io, so no new
    /// plumbing carries them. The correction is temporal CONTENT, so `g_tmp` scales it. Where
    /// the rim gives the tick to the rim copy, the correction goes to zero, and the rim copy
    /// still predicts each hold exactly.
    ///
    /// The legality projection of the decode
    /// ([`crate::sampling::fingers::collapse_named_finger_host`]) stays with either value. It
    /// removes an outcome that the grammar forbids, and that is correct for each model. With a
    /// trained correction, that outcome can carry little mass, and the renormalization then
    /// changes little.
    ///
    /// [`Self::bypass`] has no temporal query to read, so this chain does nothing under it.
    /// `false` is the A/B control.
    #[config(default = true)]
    pub named_cond: bool,

    /// A bias-free `Linear(factored_io → io)` skip from the input tick to the logits. It is
    /// always on, and the output rim adds it outside the rim gates. It overlaps the rim copy.
    /// Off by default.
    #[config(default = false)]
    pub prev_to_out: bool,

    /// A diagnostic: do not run the layer stack. The memoryless rim alone (the rim copy and
    /// the skip) predicts the next tick from the current tick. It is the baseline for "can a
    /// stateless rim copy and a delta model do it?". Needs [`Self::prev_to_out`].
    #[config(default = false)]
    pub bypass: bool,

    /// **A SwiGLU feed-forward sub-block in each layer** (burn-stack's [`GatedMlp`]). With
    /// `Some(d_ff)`, each Mamba layer runs a second Pre-LN residual sub-block after its mixer:
    ///
    /// ```text
    /// h₁ = mixer(norm1(x))                 the SSM sub-block (always)
    /// h₂ = mlp(norm2(x + h₁))              [v | g] = fc1(·) ; mlp = fc2(v ⊙ silu(g))
    /// out = x + h₁ + h₂
    /// ```
    ///
    /// `None` (the default, and the A/B control) gives layers with the mixer only: the
    /// `d_intermediate = 0` of the reference configs.
    ///
    /// **Why it can help here**: the SSM mixer handles *time*, and this model asks one
    /// `d_model` vector to serve all 16 lanes at once. The work of a tick that is *not*
    /// temporal combines the codes of the 16 lanes with the clock into "which lane changes what
    /// next". Without the MLP, only the point-wise projections of the mixer can do that work.
    /// The MLP adds that capacity, point-wise in the sequence. So it costs no state and keeps
    /// each recurrence contract: the `forward` / `step` / `prime` parity holds by construction,
    /// because the map is the same at each rank.
    ///
    /// **Cost**: `3 · d_model · d_ff` parameters *for each layer*, and their activations.
    /// (`fc1` is the fused `d_model → 2·d_ff`, and `fc2` is `d_ff → d_model`.) At
    /// `n_layer = 12`, `d_model = 384` and the usual `d_ff = 2·d_model`, this is about 10.6M
    /// parameters (without the biases). So watch the VRAM limit of 4.6 GB.
    ///
    /// The model gives `d_intermediate` **with no rounding** (`multiple_of = 1`). midi-gen
    /// trains from zero and matches the shape of no reference checkpoint. So the configured
    /// width is the allocated width. The biases follow [`Mamba3Config::has_proj_bias`] of the
    /// block.
    ///
    /// [`Self::bypass`] runs no layers, so this field does nothing under it. A change of this
    /// field changes the param set. A record then does not load, and the run needs a fresh
    /// `<artifacts>/<name>--NNN`.
    #[config(default = "None")]
    pub mlp_dim: Option<usize>,

    /// How the [`Layers`] stack carries the **residual between the layers**.
    /// [`ResidualsConfig::Standard`] (the default, and the A/B control) is the plain additive
    /// Pre-LN skip. [`ResidualsConfig::MultiGate`] uses the Multi-Gate Residuals of burn-stack
    /// in its place:
    ///
    /// 1. There are `n_stream` parallel residual streams. Over the first `n_stream − 1` layers
    ///    they grow by *accumulation*: stream 1 is the stack input, and the output of each
    ///    layer becomes a new stream.
    /// 2. After that, a sigmoid gate of each stream moves it toward the output of the current
    ///    layer (a lerp).
    /// 3. An attention pool over the streams gives the input of the next layer.
    ///
    /// **Why it can help here**: one additive stream makes the depth a single running sum. So
    /// a feature that layer 2 writes and layer 11 needs must survive the contribution of each
    /// layer between them.
    ///
    /// MGR keeps more than one stream, with *different* gate biases, so
    /// more than one depth timescale at once. A slow stream carries the stack input (the lane
    /// codes and the clock) up with almost no change. A fast stream does the work of each
    /// layer. The rim copy makes the same argument, "inertia gives continuity", along *time*.
    /// MGR applies it along *depth*.
    ///
    /// **Cost**: `2 · d_model + n_stream` parameters for each layer, which is very small. But
    /// the streams tensor is `[batch, sequence, n_stream, d_model]`, so the activation memory
    /// of a window scales with `n_stream`. Watch the limit of 4.6 GB before you increase it.
    ///
    /// **Output scale**: each MGR update is a convex combination. So the output of the stack
    /// stays `O(1)`, but the additive skip makes it grow with the depth. This model always runs
    /// `norm_f` (an [`RmsNorm`]) before the output rim, so the two are interchangeable there.
    /// No output head needs a new tuning for the switch. The warning in the module docs of
    /// burn-stack is for an output map with no norm before it, so it does not apply here.
    ///
    /// [`Self::bypass`] runs no layers, so this field does nothing under it. A change of this
    /// field changes the param set. A record then does not load, and the run needs a fresh
    /// `<artifacts>/<name>--NNN`. Use [`Self::with_multi_gate_streams`]: it computes the
    /// carry bias from the depth of this config, so the bias cannot come from the wrong
    /// `n_layer`.
    #[config(default = "ResidualsConfig::Standard")]
    pub residuals: ResidualsConfig,
}

impl IoArConfig {
    /// Copy the io layout of a lane from the data-side [`IoConfig`], which is the source of
    /// truth. The launch calls it, so the two configs cannot disagree.
    pub fn with_io_layout(self, io: &IoConfig) -> Self {
        self.with_note_on_fingers(io.note_on_fingers)
            .with_key_pc_bins(io.key_pc_bins)
            .with_key_octave_bins(io.key_octave_bins)
            .with_drum_key_bins(io.drum_key_bins)
            .with_instrument_group_bins(io.instrument_group_bins)
            .with_instrument_member_bins(io.instrument_member_bins)
            .with_stack_bins(io.stack_width())
            .with_acting_bins(io.acting_width())
            .with_change_bins(io.change_bins())
            .with_opening_lead_in(io.opening_lead_in)
    }

    /// Make the residuals of the stack **Multi-Gate Residuals** over `n_stream` streams (see
    /// [`Self::residuals`]). The two bias knobs come from the depth of this config:
    ///
    /// - `init_bias` is the [`MultiGateResidualConfig::depth_init_bias`] of burn-stack over
    ///   the layers that *mix*: `n_layer − (n_stream − 1)`, the stack less the layers that
    ///   accumulate the streams. It is the Highway-Networks carry bias, scaled so that the
    ///   increment of a layer stays `O(1)` at this depth. A bias from the wrong depth is the
    ///   reason that this is a method and not a literal in the experiment config.
    /// - `init_bias_offset` spreads the streams over that bias, down to `0`. So they start on
    ///   **different depth timescales**. A carry-biased stream carries the stack input with
    ///   almost no change. An update-biased stream follows the current layer. The uniform
    ///   init of the paper (all the streams equal) is the `init_bias_offset = 0` control. Set
    ///   [`Self::residuals`] directly to get it.
    ///
    /// The method sets `per_virtual_layer`, but it has no effect. This model configures no
    /// virtual-layer schedule, so the virtual depth and the real depth are the same `n_layer`.
    ///
    /// Panics when `n_stream < 2`, or when the stack has too few layers for `n_stream`
    /// streams. Then use fewer streams, or set [`Self::residuals`] with an explicit bias.
    pub fn with_multi_gate_streams(self, n_stream: usize) -> Self {
        assert!(
            n_stream >= 2,
            "multi-gate residuals need at least 2 streams. 1 stream is the standard skip, \
             `ResidualsConfig::Standard`"
        );
        assert!(
            self.n_layer > n_stream - 1,
            "a {n_stream}-stream MGR uses {} of the {} layers to accumulate the streams. No \
             layer is left to mix",
            n_stream - 1,
            self.n_layer,
        );
        let init_bias =
            MultiGateResidualConfig::depth_init_bias(self.n_layer - (n_stream - 1), n_stream);
        self.with_residuals(ResidualsConfig::MultiGate {
            n_stream,
            init_bias,
            // Stream `i` starts at `init_bias · (1 − i/(n−1))`. The first stream is
            // carry-biased, and the last starts at `σ(0) = 0.5`.
            init_bias_offset: -init_bias / (n_stream - 1) as f64,
            per_virtual_layer: true,
        })
    }

    /// The width of the block of one note-on finger: `[rest/note gate | pitch class | octave |
    /// drum key]`. It must be equal to [`IoConfig::note_on_finger_width`].
    pub const fn note_on_finger_width(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins + self.drum_key_bins
    }

    /// The number of **coordinate** columns of one finger: its block less the note gate. The
    /// finger alphabet compresses these columns (see [`Self::finger_factor_dim`]).
    pub const fn finger_coord_dim(&self) -> usize {
        self.note_on_finger_width() - 1
    }

    /// The io width of one lane: `[note_on (fingers·block) | restrike (fingers) |
    /// instrument group | instrument member | stack | acting | change]`. It must be equal to
    /// [`IoConfig::io_dim`].
    pub const fn io_dim(&self) -> usize {
        self.note_on_fingers * self.note_on_finger_width() + self.tail_dim()
    }

    /// The width of the io after the note-on segment (`restrike | group | member | stack |
    /// acting | change`). The finger alphabet does not change these columns.
    pub const fn tail_dim(&self) -> usize {
        self.note_on_fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
            + self.acting_bins
            + self.change_bins
    }

    /// The width of one lane in the **factored** view. With the finger alphabet on, each
    /// finger has `1 (note gate) + d_f` columns in place of its full block. With it off, this
    /// is the io width.
    pub fn factored_io_dim(&self) -> usize {
        match self.finger_factor_dim {
            Some(d_f) => {
                assert!(
                    d_f >= 1 && d_f < self.finger_coord_dim(),
                    "finger_factor_dim must compress the coordinate columns \
                     (1 ≤ d_f < coords = {}). At d_f = coords the map is invertible and \
                     shares nothing",
                    self.finger_coord_dim(),
                );
                self.note_on_fingers * (1 + d_f) + self.tail_dim()
            }
            None => self.io_dim(),
        }
    }

    /// The width that `in_proj` reads for each lane (before the clock columns).
    pub fn lane_in_dim(&self) -> usize {
        self.lane_factor_dim
            .unwrap_or_else(|| self.factored_io_dim())
    }

    /// The width of the query that `early_out_proj` emits for each lane. The chained output
    /// heads read the same width as their context (see [`ChainCond`]).
    pub fn lane_query_dim(&self) -> usize {
        self.lane_out_dim.unwrap_or_else(|| self.factored_io_dim())
    }

    /// The number of rim-gate column groups of one lane:
    ///
    /// - one for each finger, over its key block and its restrike bit
    /// - one for the instrument, over the two axes, because they move as one change
    /// - one for the stack bit
    /// - one for the `acting` column
    /// - one for the `change` one-hot
    ///
    /// `acting` and `change` also name one change, but they get **separate** column groups.
    /// `acting` is one column that the model reads jointly across the lanes, and `change` is a
    /// per-lane softmax segment. So the two need different rim copy scales `β`. The rim copy
    /// helps for a lane in the middle of its turn, and it helps almost nothing at the tick
    /// where its turn ends.
    pub const fn rim_gate_slots(&self) -> usize {
        self.note_on_fingers + 4
    }

    /// The width that `in_proj` reads for the lanes, **before** the clock columns: the 16
    /// per-lane codes side by side, or the one summed address under
    /// [`Self::lane_address_rank`].
    pub fn rim_in_width(&self) -> usize {
        self.lane_address_rank
            .unwrap_or_else(|| LANES * self.lane_in_dim())
    }

    /// The width that `early_out_proj` emits: the 16 per-lane queries side by side, or the
    /// shared read under [`Self::lane_address_rank`].
    pub fn rim_out_width(&self) -> usize {
        self.lane_address_rank
            .unwrap_or_else(|| LANES * self.lane_query_dim())
    }

    /// Check each constraint that the tie and factorization knobs put on the layout. Init
    /// calls it once, so a bad combination fails at launch, and not as a matmul dim mismatch
    /// deep in a forward.
    fn assert_sharing(&self) {
        assert!(
            !self.tie_finger_alphabet || self.finger_factor_dim.is_some(),
            "tie_finger_alphabet ties the output map of the finger alphabet to its embedding. \
             Set finger_factor_dim to make the alphabet"
        );
        if self.tie_lane_alphabet {
            assert_eq!(
                self.lane_factor_dim, self.lane_out_dim,
                "tie_lane_alphabet makes lane_out the transpose of lane_in, so the two lane \
                 dims are one dim. Set them equal, and both Some"
            );
            assert!(
                self.lane_factor_dim.is_some(),
                "tie_lane_alphabet ties the two maps of the lane alphabet. Set \
                 lane_factor_dim and lane_out_dim to make the alphabet"
            );
        }
        assert!(
            !self.tie_rims || self.rim_in_width() == self.rim_out_width(),
            "tie_rims makes early_out_proj the transpose of the lane rows of in_proj, so the two \
             widths are one width. Got {} in and {} out. Set lane_factor_dim == lane_out_dim, \
             or set lane_address_rank, which makes the two widths the rank",
            self.rim_in_width(),
            self.rim_out_width(),
        );
        assert!(
            !self.rim_gate_from_query || !self.bypass,
            "rim_gate_from_query reads the rim gates from the temporal query, and bypass does \
             not compute that query"
        );
        if let Some(d_ff) = self.mlp_dim {
            assert!(
                d_ff >= 1,
                "mlp_dim is the inner width of the feed-forward sub-block. Use None, not 0, to \
                 turn it off"
            );
            assert!(
                !self.bypass,
                "bypass runs no layers, so a per-layer mlp only adds dead parameters"
            );
        }
        if let Some(r) = self.lane_address_rank {
            assert!(
                r >= 1 && r < self.mamba_block.d_model,
                "lane_address_rank must compress the state rim (1 ≤ r < d_model = {}). At \
                 r = d_model the shared write is invertible. The address of each lane can \
                 undo it, so the lanes share nothing",
                self.mamba_block.d_model,
            );
        }
    }
}

/// The conditioning of a **chained head**: the correction that the outcome of the first factor
/// applies to the logits of the second factor (ADR-0004).
///
/// `P(a, b) = P(a) · P(b | a)` is the chain rule: an identity, not an approximation. So a
/// pair of narrow softmaxes holds exactly what one wide softmax over the `G × M` joint holds,
/// if the second factor can see the first. This module gives it that view. It corrects the
/// `M` logits that the rim emits by
///
/// ```text
/// Δ[g, m] = (code(q) · U)[g, m] + A[g, m]        code(q) = V·q  (rank r)  or  q  (full)
/// ```
///
/// where `A` is a static table and `U` is a learned basis of correction *patterns*, scaled by
/// the context. The two are **zero-init**. So training starts at the plain independent
/// product (the most sharing between the two factors), and weight decay charges for each
/// interaction that training adds. The rule is "independent until the data pays for more". A
/// phantom costs NLL directly (mass on C4/D2 is mass that is not on C2/D4). So the loss adds
/// an interaction exactly where it belongs.
///
/// `r` limits the number of independent correction patterns that the chained head can keep.
/// Full is `min(d_q, G·M)`: 132 for octaves, 144 for members. More rank than that gives
/// nothing, because the correction has no other place to go. Of those directions, no softmax
/// sees `G` (a constant added to a row), and the base logits already cover `M`. That leaves
/// `G·M − G − M + 1` directions that are new.
///
/// **Not per finger.** The octave head shares one `[12, 11]` table across the 8 fingers. The
/// register preference of a finger is already in the per-finger columns of `lane_out`, which
/// give the base octave logits.
#[derive(Module, Debug)]
pub struct ChainCond {
    /// The context projection `V: Linear(d_q → r)`, bias-free. `None` at full rank (the
    /// query *is* the code) and at rank 0 (there is no code).
    pub proj: Option<Linear>,
    /// The interaction basis `U [code, groups, members]`, zero-init. `None` at rank 0, which
    /// makes the chained head a static bias table.
    pub basis: Option<Param<Tensor<3>>>,
    /// The static correction `A [groups, members]`, zero-init.
    pub bias: Param<Tensor<2>>,
}

impl ChainCond {
    /// `rank`: `Some(0)` is bias-only, `Some(r)` is rank `r`, and `None` is full. Full is a
    /// direct `d_q`-wide basis. It is *smaller* than the factored form when `r` is more than
    /// `d_q · G · M / (d_q + G · M)`, which is about 87 for the octave head.
    fn init(
        rank: Option<usize>,
        d_q: usize,
        groups: usize,
        members: usize,
        device: &Device,
    ) -> Self {
        let code = match rank {
            Some(0) => None,
            Some(r) => Some(r),
            None => Some(d_q),
        };
        let proj = match rank {
            Some(r) if r > 0 => Some(LinearConfig::new(d_q, r).with_bias(false).init(device)),
            _ => None,
        };
        let basis =
            code.map(|c| Param::from_tensor(Tensor::<3>::zeros([c, groups, members], device)));
        Self {
            proj,
            basis,
            bias: Param::from_tensor(Tensor::<2>::zeros([groups, members], device)),
        }
    }

    /// The context code of each lane tick `[lane_ticks, code]`, or `None` for a bias-only
    /// chained head.
    fn code(&self, q: Tensor<2>) -> Option<Tensor<2>> {
        self.basis.as_ref()?;
        Some(match &self.proj {
            Some(v) => v.forward(q),
            None => q,
        })
    }

    /// The correction table `[lane_ticks, groups, members]` for each possible outcome of the
    /// first factor. Only generation makes the whole table (one tick, about 17k floats).
    /// Training gathers from it (see [`Self::gather`]).
    fn table(&self, code: Option<Tensor<2>>, lane_ticks: usize, device: &Device) -> Tensor<3> {
        let [groups, members] = self.bias.dims();
        let bias = self.bias.val().unsqueeze_dim::<3>(0);
        match (&self.basis, code) {
            (Some(u), Some(c)) => {
                let [k, _g, _m] = u.dims();
                let cu = c
                    .matmul(u.val().reshape([k, groups * members]))
                    .reshape([lane_ticks, groups, members]);
                cu + bias
            }
            _ => bias.expand([lane_ticks, groups, members]).to_device(device),
        }
    }

    /// The correction for the selected outcomes: the one-hots `sel [lane_ticks, slots,
    /// groups]` against the table, which gives `[lane_ticks, slots, members]`. For octaves,
    /// `slots` has one entry for each finger. For members, it has one entry.
    ///
    /// It gathers, and does not make the table for each entry. So a training window costs one
    /// `[lane_ticks, G, M]` intermediate, not `lane_ticks · slots · G · M`.
    fn gather(&self, code: Option<Tensor<2>>, sel: Tensor<3>) -> Tensor<3> {
        let [lane_ticks, slots, groups] = sel.dims();
        let [_g, members] = self.bias.dims();
        // The static part: `sel · A`, one shared table for each lane tick and each entry.
        let mut out = sel
            .clone()
            .reshape([lane_ticks * slots, groups])
            .matmul(self.bias.val())
            .reshape([lane_ticks, slots, members]);
        // The context part: `sel · (c · U)`, one table for each LANE TICK, batched over the
        // entries.
        if let (Some(u), Some(c)) = (&self.basis, code) {
            let [k, _g, _m] = u.dims();
            let cu = c
                .matmul(u.val().reshape([k, groups * members]))
                .reshape([lane_ticks, groups, members]);
            out = out + sel.matmul(cu);
        }
        out
    }
}

/// What the chained heads need to finish the logits of a lane tick, when their first factors
/// are known. The forward makes it. [`IoAr::condition_logits`] (training and metrics) or
/// [`IoAr::cond_tables`] (generation) reads it.
///
/// The first axis holds one entry for each lane tick, `batch · sequence · lanes`, in the order
/// of the grid: the lanes of a tick are contiguous.
#[derive(Clone, Debug)]
pub struct ChainInputs {
    /// The context code of the octave head, `[lane_ticks, r]`. `None` for a bias-only chained
    /// head or under [`IoArConfig::bypass`].
    pub octave: Option<Tensor<2>>,
    /// The context code of the instrument member head, `[lane_ticks, r]`.
    pub member: Option<Tensor<2>>,
    /// The rim gate `g_tmp` of the temporal path, one value for each column group,
    /// `[lane_ticks, rim_gate_slots]`. A correction is temporal content, so this rim gate
    /// scales it. Where the rim gives the tick to the rim copy, the correction goes to zero.
    /// `None` when the rim copy is off (the temporal path is then the whole output).
    pub temporal_rim_gate: Option<Tensor<2>>,
    /// The **named-slot** correction, `[lane_ticks, io_dim]`. It is already expanded to the
    /// io width and already scaled by the rim gate `g_tmp` (see [`IoArConfig::named_cond`]).
    /// It is not a table like the two `ChainCond` tables: it is the output of one plain map.
    /// The delta for change slot `s` is in the own columns of `s`. So ONE io-wide vector
    /// carries each outcome at once, and the selector only has to mask it. `None` when the
    /// knob is off or under [`IoArConfig::bypass`].
    pub named: Option<Tensor<2>>,
}

/// The output side of a **tied pair**: `y = scale · (x · Wᵀ) + bias`. `W` is the weight
/// `[in, out]` of the paired *input* map, and this output map runs `out → in`.
///
/// A tie shares **weights only**. Two things stay private to the output map:
///
/// - its **bias**, which has no twin on the input side. It is zero-init: a logit bias of 0
///   is the neutral start, and each output head after it is a softmax or a sigmoid.
/// - one learnable **scale**, with init `1`. The input side sees hard 0/1 io and the output
///   side emits logits. The tie makes the weight magnitude the one that the input side
///   needs. One scalar for each tied output map gives the output magnitude back, and so
///   removes that failure.
///
/// This type never stores the weight. It reads the weight from the owner map where it uses
/// it (`w.val().transpose()`). So exactly one [`Param`] exists for each tied pair, and the
/// optimizer sees exactly one entry for it.
#[derive(Module, Debug)]
pub struct TiedOut {
    /// The bias of each output `[out]`, zero-init. `None` for a bias-free output map.
    pub bias: Option<Param<Tensor<1>>>,
    /// The own output scale of the output map `[1]`, with init `1`.
    pub scale: Param<Tensor<1>>,
}

impl TiedOut {
    fn init(out: usize, bias: bool, device: &Device) -> Self {
        Self {
            bias: bias.then(|| Param::from_tensor(Tensor::<1>::zeros([out], device))),
            scale: Param::from_tensor(Tensor::<1>::ones([1], device)),
        }
    }

    /// `x [lane_ticks, out] · Wᵀ` for the paired weight `w [in, out]`, scaled, and with the
    /// bias if `bias` is true. It is the transposed twin of `Linear::forward` on the same `w`.
    ///
    /// `bias = false` drops `b` for a caller that adds it once itself (the rim copy combiner
    /// adds to a path that already carries it).
    fn forward(&self, x: Tensor<2>, w: Tensor<2>, bias: bool) -> Tensor<2> {
        let y = x.matmul(w.transpose()) * self.scale.val().unsqueeze_dim::<2>(0);
        match (bias, &self.bias) {
            (true, Some(b)) => y + b.val().unsqueeze_dim::<2>(0),
            _ => y,
        }
    }
}

/// The io autoregressor: the input rim, the Mamba-3 layer stack and the output rim (see the
/// module header). [`IoArConfig::init`] builds it.
#[derive(Module, Debug)]
pub struct IoAr {
    /// The shared finger embedding `E: Linear(coords → d_f)` (bias-free), applied to each
    /// finger of each lane. `None` under the dense layout. Under
    /// [`IoArConfig::tie_finger_alphabet`] this is also the **output map**, transposed.
    pub finger_embed: Option<Linear>,
    /// The shared finger output map `E': Linear(d_f → coords)` (a bias for each coordinate).
    /// `None` when it is tied to [`Self::finger_embed`] (then [`Self::finger_unembed_tied`]
    /// carries the bias and the scale) or when there is no alphabet.
    pub finger_unembed: Option<Linear>,
    /// The own bias and scale of the finger output map under
    /// [`IoArConfig::tie_finger_alphabet`].
    pub finger_unembed_tied: Option<TiedOut>,
    /// Chains the **octave** logits on the pitch class (see [`ChainCond`]).
    pub octave_cond: ChainCond,
    /// Chains the instrument **member** logits on the group.
    pub member_cond: ChainCond,
    /// The shared input embedding of a lane (see [`IoArConfig::lane_factor_dim`]). Under
    /// [`IoArConfig::tie_lane_alphabet`] this is also the **output** map of a lane, transposed.
    pub lane_in: Option<Linear>,
    /// The shared output map of a lane (see [`IoArConfig::lane_out_dim`]). `None` when it is
    /// tied to [`Self::lane_in`] or when there is no lane alphabet.
    pub lane_out: Option<Linear>,
    /// The own bias and scale of the lane output map under [`IoArConfig::tie_lane_alphabet`].
    pub lane_out_tied: Option<TiedOut>,
    /// The state write: `[rim_in_width | clock] → d_model`. Under
    /// [`IoArConfig::tie_rims`] its lane rows are also the state **read**, transposed.
    pub in_proj: Linear,
    /// The burn-stack layer stack of `n_layer` Mamba-3 layers, with the start latents.
    pub layers: Layers<Mamba3>,
    /// The final norm on the output of the layer stack, before the output rim.
    pub norm_f: RmsNorm,
    /// The state read: `d_model → rim_out_width`. `None` when it is tied to
    /// [`Self::in_proj`].
    pub early_out_proj: Option<Linear>,
    /// The own bias and scale of the state read under [`IoArConfig::tie_rims`].
    pub early_out_tied: Option<TiedOut>,
    /// Per-lane **address** into the shared rim bottleneck, `[LANES, d_l, r]` (see
    /// [`IoArConfig::lane_address_rank`]). `None` under the dense rim.
    pub lane_addr_in: Option<Param<Tensor<3>>>,
    /// The **read** of each lane from that bottleneck, `[LANES, r, d_q]`. `None` under the
    /// dense rim, and also when it is tied: [`IoArConfig::tie_rims`] makes it
    /// [`Self::lane_addr_in`] transposed.
    pub lane_addr_out: Option<Param<Tensor<3>>>,
    /// The rim gates, init-open. The first half scales the temporal content, and the second
    /// half scales the rim copy. It is `d_model → 2·16·rim_gate_slots` (per-lane columns) or,
    /// under [`IoArConfig::rim_gate_from_query`], `d_q → 2·rim_gate_slots` shared by the
    /// lanes. In the two cases the *decision* comes from the state, and the *content* of the
    /// rim copy is memoryless.
    pub rim_gate_proj: Option<Linear>,
    /// The scale `β` of the rim copy, one value for each column group, `[rim_gate_slots]`
    /// (see [`IoArConfig::rim_copy`]).
    pub rim_copy_scale: Option<Param<Tensor<1>>>,
    /// The optional zero-init learned delta on the rim copy (see
    /// [`IoArConfig::rim_copy_combiner`]).
    pub combiner: Option<Linear>,
    /// The optional **named-slot** correction map, `d_q → factored_io`, with zero-init weight
    /// and bias (see [`IoArConfig::named_cond`]). The shared finger alphabet expands its
    /// output, and a mask keeps only the named slot.
    pub named_out: Option<Linear>,
    /// The optional rectified veto map, `d_q → 2·fingers + stack` (see
    /// [`IoArConfig::silence_veto`]). Zero-init weight, bias `VETO_INIT_BIAS`.
    pub veto_proj: Option<Linear>,
    /// The optional skip from the input to the logits, always on (see
    /// [`IoArConfig::prev_to_out`]).
    pub prev_out: Option<Linear>,
    // The io layout. The model keeps a copy, so the forward can slice and broadcast without
    // the config.
    /// The number of note-on fingers of a lane.
    pub fingers: usize,
    /// The block width of one finger, `1 + pc + octave + drum key`.
    pub finger_width: usize,
    /// The number of pitch-class columns of a finger.
    pub key_pc_bins: usize,
    /// The number of octave columns of a finger.
    pub key_octave_bins: usize,
    /// The number of drum-key columns of a finger.
    pub drum_key_bins: usize,
    /// The number of instrument-group columns of a lane.
    pub instrument_group_bins: usize,
    /// The number of instrument-member columns of a lane.
    pub instrument_member_bins: usize,
    /// The width of the stack bit.
    pub stack_bins: usize,
    /// The width of the acting column.
    pub acting_bins: usize,
    /// The width of the change slot one-hot.
    pub change_bins: usize,
    /// The query width `d_q` of a lane. The chained heads and (under
    /// [`IoArConfig::rim_gate_from_query`]) the rim gates read the same width.
    pub lane_query_dim: usize,
    /// The width that `in_proj` reads for the lanes, before its clock columns. These are the
    /// rows that [`IoArConfig::tie_rims`] gives to the state read (see
    /// [`IoArConfig::rim_in_width`]).
    pub rim_in_width: usize,
    /// See [`IoArConfig::rim_gate_from_query`].
    pub rim_gate_from_query: bool,
    /// See [`IoArConfig::bypass`].
    pub bypass: bool,
    /// Whether the data has the opening lead-in. Only `IoAr::pre_song_io` reads it.
    pub opening_lead_in: bool,
    /// See [`IoArConfig::scan_options`]. It is a config, not a record: it has no param, and
    /// nothing saves it.
    #[module(skip)]
    pub scan_options: Mamba3ScanOptions,
}

impl IoArConfig {
    /// Build a new [`IoAr`] on `device`. Panics on a bad combination of the knobs (see
    /// `Self::assert_sharing`).
    pub fn init(&self, device: &Device) -> IoAr {
        self.assert_sharing();
        let d_model = self.mamba_block.d_model;
        let coords = self.finger_coord_dim();
        let f_io = self.factored_io_dim();
        let d_l = self.lane_in_dim();
        let d_q = self.lane_query_dim();
        let slots = self.rim_gate_slots();
        let rim_in = self.rim_in_width();
        let rim_out = self.rim_out_width();

        let finger_embed = self
            .finger_factor_dim
            .map(|d_f| LinearConfig::new(coords, d_f).with_bias(false).init(device));
        // Tied: the output map IS `finger_embed` transposed, and owns only its bias + scale.
        let finger_unembed = self
            .finger_factor_dim
            .filter(|_| !self.tie_finger_alphabet)
            .map(|d_f| LinearConfig::new(d_f, coords).with_bias(true).init(device));
        let finger_unembed_tied = (self.finger_factor_dim.is_some() && self.tie_finger_alphabet)
            .then(|| TiedOut::init(coords, true, device));
        let lane_in = self
            .lane_factor_dim
            .map(|d_l| LinearConfig::new(f_io, d_l).with_bias(false).init(device));
        let lane_out = self
            .lane_out_dim
            .filter(|_| !self.tie_lane_alphabet)
            .map(|d_q| LinearConfig::new(d_q, f_io).with_bias(true).init(device));
        let lane_out_tied = self
            .tie_lane_alphabet
            .then(|| TiedOut::init(f_io, true, device));
        // The per-lane addresses into the shared rim bottleneck. Kaiming-uniform on the
        // fan-in of the map of ONE lane: the init that `Linear` gives the per-lane column block
        // of the dense rim.
        let addr_init = Initializer::KaimingUniform {
            gain: 1.0 / f64::sqrt(3.0),
            fan_out_only: false,
        };
        let lane_addr_in = self.lane_address_rank.map(|r| {
            addr_init
                .clone()
                .init_with([LANES, d_l, r], Some(d_l), Some(r), device)
        });
        let lane_addr_out = self
            .lane_address_rank
            .filter(|_| !self.tie_rims)
            .map(|r| addr_init.init_with([LANES, r, d_q], Some(r), Some(d_q), device));
        let early_out_proj = (!self.tie_rims).then(|| {
            LinearConfig::new(d_model, rim_out)
                .with_bias(true)
                .init(device)
        });
        let early_out_tied = self.tie_rims.then(|| TiedOut::init(rim_out, true, device));

        // The rim gates of the two rim paths read the output of the layer stack (or the query
        // of the lane under `rim_gate_from_query`). They are init-open. So from training step 0
        // the rim copy contributes and the holds are correct. Training learns to CLOSE a path
        // where it must not contribute.
        let (rim_gate_proj, rim_copy_scale) = if self.rim_copy {
            // From the shared state (per-lane columns), or from the query of each lane (one
            // projection, shared by the 16 lanes). See `rim_gate_from_query`.
            let (rim_gate_in, rim_gate_out) = match self.rim_gate_from_query {
                true => (d_q, 2 * slots),
                false => (d_model, 2 * LANES * slots),
            };
            let mut rim_gate = LinearConfig::new(rim_gate_in, rim_gate_out)
                .with_bias(true)
                .init(device);
            let bias = Tensor::<1>::ones([rim_gate_out], device).mul_scalar(RIM_GATE_OPEN_BIAS);
            rim_gate.bias = Some(Param::from_tensor(bias));
            let scale = Param::from_tensor(
                Tensor::<1>::ones([slots], device).mul_scalar(self.rim_copy_scale_init),
            );
            (Some(rim_gate), Some(scale))
        } else {
            (None, None)
        };
        let combiner = (self.rim_copy_combiner).then(|| {
            assert!(
                self.rim_copy,
                "rim_copy_combiner is a delta on the rim copy, so it needs rim_copy"
            );
            LinearConfig::new(f_io, f_io)
                .with_initializer(Initializer::Zeros)
                .init(device)
        });
        // The scheduler → content chain: a zero-init delta for the change slot that the
        // `acting` × `change` draw names. It is zero at init, so the model starts at the plain
        // marginal, and weight decay charges for each move away from it (see
        // `IoArConfig::named_cond`).
        let named_out = self.named_cond.then(|| {
            LinearConfig::new(d_q, f_io)
                .with_initializer(Initializer::Zeros)
                .init(device)
        });
        // The rectified veto: one column for each SIGMOID logit of a lane tick. These are the
        // note gate and the restrike bit of each finger, and the stack bit. The weight is zero,
        // so the veto has no structure at init. The bias keeps the derivative of `softplus`
        // alive, so the weight moves at training step 1 (see `VETO_INIT_BIAS`).
        let veto_proj = self.silence_veto.then(|| {
            let slots = 2 * self.note_on_fingers + self.stack_bins;
            let mut lin = LinearConfig::new(d_q, slots)
                .with_bias(true)
                .with_initializer(Initializer::Zeros)
                .init(device);
            let bias = Tensor::<1>::ones([slots], device).mul_scalar(VETO_INIT_BIAS);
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
            "bypass runs no temporal path, so it cannot insert start latents. Set start_latents \
             to 0"
        );

        IoAr {
            finger_embed,
            finger_unembed,
            finger_unembed_tied,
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
            lane_out_tied,
            in_proj: LinearConfig::new(rim_in + self.clock.dim(), d_model)
                .with_bias(true)
                .init(device),
            layers: LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
                // The start latents: `k` learnable `d_model` vectors that open the sequence,
                // below `in_proj` (see [`IoArConfig::start_latents`]). The burn-stack layer stack
                // owns their embedding param and their place. midi-gen only carries the cursor.
                .with_class_latents(vec![ClassLatent::Start; self.start_latents])
                // The optional SwiGLU sub-block of each layer (see [`IoArConfig::mlp_dim`]).
                // No rounding: nothing here must match the shape of a reference checkpoint.
                .with_mlp(self.mlp_dim.map(|d_ff| {
                    GatedMlpConfig::new(d_model, d_ff)
                        .with_multiple_of(1)
                        .with_has_proj_bias(self.mamba_block.has_proj_bias)
                }))
                // The plain additive skip, or Multi-Gate Residuals (see
                // [`IoArConfig::residuals`]).
                .with_residuals(self.residuals.clone())
                // The knobs that midi-gen does not use, set to off. Each of the `n_layer` layers
                // owns its weights and runs once. Each layer keeps its residual and
                // back-propagates. No layer holds a parameter once for each application.
                .with_n_virtual_layers(None)
                .with_ignore_first_residual(false)
                .with_ignore_last_residual(false)
                .with_grad_horizon(None)
                .with_untied(Vec::new())
                .init(device),
            norm_f: RmsNormConfig::new(d_model).init(device),
            early_out_proj,
            early_out_tied,
            lane_addr_in,
            lane_addr_out,
            rim_gate_proj,
            rim_copy_scale,
            combiner,
            named_out,
            veto_proj,
            prev_out,
            fingers: self.note_on_fingers,
            finger_width: self.note_on_finger_width(),
            key_pc_bins: self.key_pc_bins,
            key_octave_bins: self.key_octave_bins,
            drum_key_bins: self.drum_key_bins,
            instrument_group_bins: self.instrument_group_bins,
            instrument_member_bins: self.instrument_member_bins,
            stack_bins: self.stack_bins,
            acting_bins: self.acting_bins,
            change_bins: self.change_bins,
            lane_query_dim: d_q,
            rim_in_width: rim_in,
            rim_gate_from_query: self.rim_gate_from_query,
            bypass: self.bypass,
            opening_lead_in: self.opening_lead_in,
            scan_options: self.scan_options.clone(),
        }
    }
}

/// Fold the lane axis into the batch axis: `[b, seq, lanes·width] → [b·lanes, seq, width]`.
///
/// Each output-head loss and metric in [`regression`] (and in `crate::loss`) reads
/// `[batch, sequence, *]`, one value for each (batch, tick). So to fold the lanes into the
/// batch is exactly "score all 16 lanes with the same output heads". There is no per-lane
/// loop, and no output head needs a change.
///
/// The callers fold the io logits and targets (`width = io_dim`), the per-lane loss weight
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

/// Flatten `[b, seq, lanes·width]` into one entry for each lane tick (batch, tick, lane):
/// `[b·seq·lanes, width]`. The order is row-major, so the lanes of a tick stay contiguous.
/// The grid has the same order (`[t][lane][io]`), so [`unflatten_lane_ticks`] is the exact
/// inverse.
fn flatten_lane_ticks(x: Tensor<3>, width: usize) -> Tensor<2> {
    let [b, seq, total] = x.dims();
    assert_eq!(0, total % width);
    x.reshape([b * seq * (total / width), width])
}

/// The inverse of [`flatten_lane_ticks`].
fn unflatten_lane_ticks(x: Tensor<2>, b: usize, seq: usize, lanes: usize) -> Tensor<3> {
    let [_lane_ticks, width] = x.dims();
    x.reshape([b, seq, lanes * width])
}

/// Compress the **coordinate** columns of each finger through the shared alphabet `E` (the
/// identity when `embed` is `None`): `[lane_ticks, fingers·width | tail] →
/// [lane_ticks, fingers·(1+d_f) | tail]`.
///
/// The note-gate column of each finger and the restrike/instrument/stack tail go through with
/// no change.
fn embed_fingers(embed: Option<&Linear>, fingers: usize, width: usize, x: Tensor<2>) -> Tensor<2> {
    let Some(embed) = embed else {
        return x;
    };
    let [lane_ticks, total] = x.dims();
    let coords = width - 1;
    let [_coords, d_f] = embed.weight.dims();
    let finger_blocks = x.clone().narrow(1, 0, fingers * width);
    let tail = x.narrow(1, fingers * width, total - fingers * width);
    let finger_blocks = finger_blocks.reshape([lane_ticks * fingers, width]);
    let rest_sentinel = finger_blocks.clone().narrow(1, 0, 1); // per-finger column, kept dense
    // The shared alphabet: the same E embeds each finger of each lane. The input can be a
    // pitch class and octave pair, a drum key, or the last key of a resting finger. Before
    // the first strike of the finger, it is all zeros.
    let emb = embed.forward(finger_blocks.narrow(1, 1, coords));
    let finger_blocks =
        Tensor::cat(vec![rest_sentinel, emb], 1).reshape([lane_ticks, fingers * (1 + d_f)]);
    Tensor::cat(vec![finger_blocks, tail], 1)
}

/// Expand the factored per-lane output back to full io logits through the shared finger
/// output map (the identity when `d_f` is `None`). For each finger, `[note gate | query(d_f)]
/// → [note gate | coords]`, with `logits[f, c] = q_f · E'_c (+ b_c)`.
///
/// `output_map` is the shared map: its own `Linear`, or the transposed embedding under
/// [`IoArConfig::tie_finger_alphabet`]. It applies to each finger of each lane at once.
fn expand_fingers(
    d_f: Option<usize>,
    fingers: usize,
    width: usize,
    y: Tensor<2>,
    output_map: impl FnOnce(Tensor<2>) -> Tensor<2>,
) -> Tensor<2> {
    let Some(d_f) = d_f else {
        return y;
    };
    let [lane_ticks, total] = y.dims();
    let coords = width - 1;
    let finger_blocks_w = fingers * (1 + d_f);
    let finger_blocks = y
        .clone()
        .narrow(1, 0, finger_blocks_w)
        .reshape([lane_ticks * fingers, 1 + d_f]);
    let tail = y.narrow(1, finger_blocks_w, total - finger_blocks_w);
    let note_gate = finger_blocks.clone().narrow(1, 0, 1); // per-finger logit, kept dense
    let c = output_map(finger_blocks.narrow(1, 1, d_f));
    assert_eq!([lane_ticks * fingers, coords], c.dims());
    let note_on = Tensor::cat(vec![note_gate, c], 1).reshape([lane_ticks, fingers * width]);
    Tensor::cat(vec![note_on, tail], 1)
}

impl IoAr {
    /// The width of the shared finger alphabet, `None` under the dense layout.
    fn finger_factor_dim(&self) -> Option<usize> {
        self.finger_embed.as_ref().map(|e| e.weight.dims()[1])
    }

    fn embed_fingers(&self, x: Tensor<2>) -> Tensor<2> {
        embed_fingers(
            self.finger_embed.as_ref(),
            self.fingers,
            self.finger_width,
            x,
        )
    }

    /// The shared finger output map, applied to `[lane_ticks·fingers, d_f]` queries. It uses
    /// its own weights, or the transpose of `E` under [`IoArConfig::tie_finger_alphabet`].
    /// `bias = false` drops the bias of each coordinate: the temporal path adds it once, and the
    /// delta on the rim copy adds to that.
    fn finger_output_map(&self, q: Tensor<2>, bias: bool) -> Tensor<2> {
        match (&self.finger_unembed, &self.finger_unembed_tied) {
            (Some(lin), _) if bias => lin.forward(q),
            (Some(lin), _) => q.matmul(lin.weight.val()),
            (None, Some(tied)) => {
                let e = self
                    .finger_embed
                    .as_ref()
                    .expect("a tied finger output map reuses the embedding it is tied to");
                tied.forward(q, e.weight.val(), bias)
            }
            (None, None) => q,
        }
    }

    fn expand_fingers(&self, y: Tensor<2>, bias: bool) -> Tensor<2> {
        expand_fingers(
            self.finger_factor_dim(),
            self.fingers,
            self.finger_width,
            y,
            |q| self.finger_output_map(q, bias),
        )
    }

    /// The shared lane output map, applied to `[lane_ticks, d_q]` queries. It uses its own
    /// weights, or the transpose of `lane_in` under [`IoArConfig::tie_lane_alphabet`]. It is
    /// the identity under the dense layout.
    fn lane_output_map(&self, q: Tensor<2>) -> Tensor<2> {
        match (&self.lane_out, &self.lane_out_tied) {
            (Some(lin), _) => lin.forward(q),
            (None, Some(tied)) => {
                let lane_in = self
                    .lane_in
                    .as_ref()
                    .expect("a tied lane output map reuses the embedding it is tied to");
                tied.forward(q, lane_in.weight.val(), true)
            }
            (None, None) => q,
        }
    }

    /// The per-lane **read** maps `[LANES, r, d_q]` under
    /// [`IoArConfig::lane_address_rank`]: their own maps, or the address of each lane,
    /// transposed, under [`IoArConfig::tie_rims`]. `None` under the dense rim.
    fn lane_read_maps(&self) -> Option<Tensor<3>> {
        match (&self.lane_addr_out, &self.lane_addr_in) {
            (Some(m), _) => Some(m.val()),
            (None, Some(n)) => Some(n.val().swap_dims(1, 2)),
            (None, None) => None,
        }
    }

    /// The state **read** of a `[b, seq, d_model]` batch. It gives one query for each lane
    /// tick (batch, tick, lane): `[b·seq·LANES, d_q]`.
    ///
    /// Dense: `early_out_proj` emits all 16 queries at once (its per-lane columns ARE the
    /// identity of the lane). Factored: it emits the shared `r`-wide read, and the own map of
    /// each lane selects its part (see [`IoArConfig::lane_address_rank`]).
    fn state_queries(&self, x: Tensor<3>) -> Tensor<2> {
        let [b, seq, d_model] = x.dims();
        let x2 = x.reshape([b * seq, d_model]);
        let read = match (&self.early_out_proj, &self.early_out_tied) {
            (Some(lin), _) => lin.forward(x2),
            (None, Some(tied)) => {
                // The owner of the tie is `in_proj`. Its clock rows are input only, so only the
                // lane rows have an output twin.
                let w = self.in_proj.weight.val().narrow(0, 0, self.rim_in_width);
                tied.forward(x2, w, true)
            }
            (None, None) => unreachable!("the state read must be its own map or a tied map"),
        };
        let d_q = self.lane_query_dim;
        match self.lane_read_maps() {
            None => read.reshape([b * seq * LANES, d_q]),
            Some(m) => {
                let [_lanes, r, _d_q] = m.dims();
                read.reshape([1, b * seq, r])
                    .expand([LANES, b * seq, r])
                    .matmul(m)
                    .swap_dims(0, 1)
                    .reshape([b * seq * LANES, d_q])
            }
        }
    }

    /// The io width of one lane.
    fn io_dim(&self) -> usize {
        self.fingers * self.finger_width
            + self.fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
            + self.acting_bins
            + self.change_bins
    }

    /// Broadcast a vector with one value for each column group, `[lane_ticks, rim_gate_slots]`
    /// (a rim gate, or the rim copy scale `β`), to the full io width. In the order of the io
    /// layout:
    ///
    /// - the value of each finger goes over its key block **and** its restrike bit
    /// - one value goes over the **two** instrument axes (group and member name one change, so
    ///   they share a rim gate)
    /// - one value goes over the stack bit, one over the `acting` column, and one over the
    ///   `change` one-hot
    fn expand_slots(&self, g: Tensor<2>) -> Tensor<2> {
        let [lane_ticks, slots] = g.dims();
        let f = self.fingers;
        assert_eq!(f + 4, slots);
        let gf = g.clone().narrow(1, 0, f);
        let note_on = gf
            .clone()
            .reshape([lane_ticks, f, 1])
            .expand([lane_ticks, f, self.finger_width])
            .reshape([lane_ticks, f * self.finger_width]);
        let instr = g.clone().narrow(1, f, 1).expand([
            lane_ticks,
            self.instrument_group_bins + self.instrument_member_bins,
        ]);
        let stack = g
            .clone()
            .narrow(1, f + 1, 1)
            .expand([lane_ticks, self.stack_bins]);
        let acting = g
            .clone()
            .narrow(1, f + 2, 1)
            .expand([lane_ticks, self.acting_bins]);
        let change = g.narrow(1, f + 3, 1).expand([lane_ticks, self.change_bins]);
        Tensor::cat(vec![note_on, gf, instr, stack, acting, change], 1)
    }

    /// The io-column mask of the **named slot**, read directly from a raw io. It is the
    /// `acting` column of the lane times its `change` one-hot, scattered to the columns of the
    /// named slot. `[lane_ticks, io] → [lane_ticks, io]`, all zeros on each lane that is not
    /// the acting lane.
    ///
    /// The change slot `Instrument` owns the group **and** member segments (they name one
    /// change). The change slot `Finger(f)` owns the key block **and** the restrike bit of
    /// finger `f`. The scheduler columns (stack, `acting`, `change`) get nothing. To condition
    /// the scheduler on its own draw is circular, and the stack bit belongs to the tick, not
    /// to the change slot.
    fn named_mask(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let [lane_ticks, _] = io_flat.dims();
        let f = self.fingers;
        let (groups, members) = (self.instrument_group_bins, self.instrument_member_bins);
        let change_at = self.io_dim() - self.change_bins;
        let acting_at = change_at - self.acting_bins;
        // `acting` is one column. `change` is `[instrument | finger 0 .. finger F-1]`.
        let acting = io_flat.clone().narrow(1, acting_at, self.acting_bins);
        let sel = io_flat.narrow(1, change_at, self.change_bins)
            * acting.expand([lane_ticks, self.change_bins]);
        let instr_slot = sel.clone().narrow(1, 0, 1);
        let finger_slots = sel.narrow(1, 1, f);
        let note_on = finger_slots
            .clone()
            .reshape([lane_ticks, f, 1])
            .expand([lane_ticks, f, self.finger_width])
            .reshape([lane_ticks, f * self.finger_width]);
        let instr = instr_slot.expand([lane_ticks, groups + members]);
        let tail = Tensor::<2>::zeros(
            [
                lane_ticks,
                self.stack_bins + self.acting_bins + self.change_bins,
            ],
            &note_on.device(),
        )
        .cast(note_on.dtype());
        Tensor::cat(vec![note_on, finger_slots, instr, tail], 1)
    }

    /// The **rectified veto**, scattered to the full io width (see
    /// [`IoArConfig::silence_veto`]). The caller SUBTRACTS it from the logits. The
    /// `2·fingers + stack` columns of `softplus(veto_proj(q))` go to the note-gate column of
    /// each finger, the restrike bit of each finger and the stack bit. **Each other column is
    /// exactly zero.** The softmax segments (pitch class, octave, drum key, group, member) are
    /// shift-invariant, so a veto there is a no-op with parameters.
    ///
    /// `None` when the veto is off. `q` is `[lane_ticks, d_q]`, the same per-lane query that
    /// the chained heads read.
    fn veto(&self, q: &Tensor<2>) -> Option<Tensor<2>> {
        let proj = self.veto_proj.as_ref()?;
        let [lane_ticks, _] = q.dims();
        let (f, device) = (self.fingers, q.device());
        // `beta = 1`: the plain softplus, whose derivative is `sigmoid`.
        let v = burn::tensor::activation::softplus(proj.forward(q.clone()), 1.0);
        assert_eq!([lane_ticks, 2 * f + self.stack_bins], v.dims());
        let zeros = |w: usize| Tensor::<2>::zeros([lane_ticks, w], &device).cast(v.dtype());
        // The block of each finger is `[note gate | pitch class | octave | drum key]`. The veto
        // takes column 0 and nothing else.
        let note_on = Tensor::cat(
            vec![
                v.clone().narrow(1, 0, f).reshape([lane_ticks, f, 1]),
                zeros(f * (self.finger_width - 1)).reshape([lane_ticks, f, self.finger_width - 1]),
            ],
            2,
        )
        .reshape([lane_ticks, f * self.finger_width]);
        let restrike = v.clone().narrow(1, f, f);
        let instr = zeros(self.instrument_group_bins + self.instrument_member_bins);
        let stack = v.clone().narrow(1, 2 * f, self.stack_bins);
        // `acting` and `change` are the scheduler, not a silence decision. `acting` is one
        // column of a categorical that the model reads ACROSS the lanes. A per-lane push down
        // there changes the weights of the lanes, and is not a veto. `change` is a
        // shift-invariant softmax. The two stay exactly zero, like the other softmax segments.
        let tail = zeros(self.acting_bins + self.change_bins);
        Some(Tensor::cat(
            vec![note_on, restrike, instr, stack, tail],
            1,
        ))
    }

    /// The **rim copy** logits: the input io tick, read as "predict this same tick again",
    /// times the learnable scale `β` of each column group. See [`logit_view`].
    fn rim_copy(&self, io: Tensor<2>) -> Tensor<2> {
        let scale = self
            .rim_copy_scale
            .as_ref()
            .expect("the rim copy needs rim_copy_scale, so set rim_copy");
        let view = logit_view(
            io,
            self.fingers,
            self.finger_width,
            self.stack_bins,
            self.acting_bins,
            self.change_bins,
        );
        let beta = self.expand_slots(scale.val().unsqueeze_dim::<2>(0)); // [1, io]
        view * beta
    }

    /// Slice the **pitch-class** one-hots from the note-on segment of a raw io:
    /// `[lane_ticks, io] → [lane_ticks, fingers·pc]`. They are the first factor of the chained
    /// key head, and [`ChainCond::gather`] selects the octave correction with them.
    fn pc_selector(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let [lane_ticks, _] = io_flat.dims();
        io_flat
            .narrow(1, 0, self.fingers * self.finger_width)
            .reshape([lane_ticks * self.fingers, self.finger_width])
            .narrow(1, 1, self.key_pc_bins)
            .reshape([lane_ticks, self.fingers * self.key_pc_bins])
    }

    /// Slice the instrument **group** one-hot from a raw io: `[lane_ticks, io] →
    /// [lane_ticks, groups]`. It is the first factor of the chained instrument head.
    fn group_selector(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let off = self.fingers * self.finger_width + self.fingers;
        io_flat.narrow(1, off, self.instrument_group_bins)
    }

    /// Add the chained corrections to the logits of each lane tick. The **given** one-hots of
    /// the first factors select the correction of each second factor.
    ///
    /// Each caller gives the selection that it has. The loss and each metric give the
    /// **target** tick. Generation gives what it **sampled**.
    ///
    /// For joint correctness the two agree exactly. When the argmax of the first factor is
    /// correct, the two conditionings are the same table row. When it is wrong, the tick is
    /// already scored incorrect. So the training path never needs a second pass.
    ///
    /// `sel_io` is a raw 0/1 io (`[lane_ticks, io]`). `chain` carries the conditioning codes
    /// from the forward. Some lane ticks have an all-zero selector: a finger before its first
    /// strike, or the absent member of the no-instrument group. They get a zero correction.
    /// That is correct, because there is nothing to condition on.
    fn apply_chain_cond(&self, y: Tensor<2>, sel_io: Tensor<2>, chain: &ChainInputs) -> Tensor<2> {
        let [lane_ticks, io_dim] = y.dims();
        let sel_io_named = sel_io.clone();
        let f = self.fingers;
        let (pc, oct) = (self.key_pc_bins, self.key_octave_bins);
        let (groups, members) = (self.instrument_group_bins, self.instrument_member_bins);

        // ---- octave | pitch class, per finger ----
        let sel_pc = self
            .pc_selector(sel_io.clone())
            .reshape([lane_ticks, f, pc]);
        let mut d_oct = self.octave_cond.gather(chain.octave.clone(), sel_pc);
        if let Some(g) = &chain.temporal_rim_gate {
            // The correction is temporal CONTENT, so `g_tmp` scales it. Where the rim gives
            // the tick to the rim copy, the correction goes to zero too. The rim copy then
            // still predicts each hold exactly, for each interaction that the chain learns.
            d_oct = d_oct * g.clone().narrow(1, 0, f).reshape([lane_ticks, f, 1]);
        }
        let d_oct = d_oct.reshape([lane_ticks * f, oct]);
        // Scatter back into the octave sub-segment of each finger. The note gate, the pitch
        // class and the drum key do not change.
        let note_on = y.clone().narrow(1, 0, f * self.finger_width);
        let tail = y.narrow(1, f * self.finger_width, io_dim - f * self.finger_width);
        let blocks = note_on.reshape([lane_ticks * f, self.finger_width]);
        let before = blocks.clone().narrow(1, 0, 1 + pc);
        let octaves = blocks.clone().narrow(1, 1 + pc, oct) + d_oct;
        let after = blocks.narrow(1, 1 + pc + oct, self.drum_key_bins);
        let note_on = Tensor::cat(vec![before, octaves, after], 1)
            .reshape([lane_ticks, f * self.finger_width]);

        // ---- member | group ----
        let sel_group = self.group_selector(sel_io).reshape([lane_ticks, 1, groups]);
        let mut d_member = self.member_cond.gather(chain.member.clone(), sel_group);
        if let Some(g) = &chain.temporal_rim_gate {
            d_member = d_member * g.clone().narrow(1, f, 1).reshape([lane_ticks, 1, 1]);
        }
        let d_member = d_member.reshape([lane_ticks, members]);
        let tail_len = tail.dims()[1];
        let pre = tail.clone().narrow(1, 0, f + groups); // restrike | group
        let member = tail.clone().narrow(1, f + groups, members) + d_member;
        // All the columns after the member segment: stack | acting | change. The width comes
        // from what is LEFT, not from the names, so this code cannot drop a new tail segment.
        let post = tail.narrow(1, f + groups + members, tail_len - f - groups - members);
        let y = Tensor::cat(vec![note_on, pre, member, post], 1);

        // ---- the named slot | (acting, change) ----
        // One io-wide delta, masked to the named slot. The rim gate already scaled it (see
        // `ChainInputs::named`), so this is a plain add.
        match &chain.named {
            Some(d) => y + d.clone() * self.named_mask(sel_io_named),
            None => y,
        }
    }

    /// Finish the logits. Add the octave and member corrections that the first factors of
    /// `selector_io` select, and the named-slot correction that its `acting` × `change`
    /// selects. `Self::apply_chain_cond` tells why the **target** tick here is exact for the
    /// loss and for each argmax metric.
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
            flatten_lane_ticks(logits, io_dim),
            flatten_lane_ticks(selector_io, io_dim),
            chain,
        );
        unflatten_lane_ticks(y, b, seq, LANES)
    }

    /// The chained corrections for **each** possible outcome of the first factor, for one
    /// tick. The host-side sampler reads them after it draws a pitch class or a group.
    ///
    /// `lane_ticks` is `batch · lanes` for the tick of the decode. Returns
    /// `(octave [lane_ticks, fingers, pc, octave], member [lane_ticks, groups, members],
    /// named [lane_ticks, io_dim])`. The temporal rim gate already scales all three. `named` is
    /// [`ChainInputs::named`], `None` when that knob is off. The whole table keeps generation
    /// at ONE device sync for each tick. At 16 lanes it is about 17k + 2.3k floats, so the
    /// two-stage draw costs a slice lookup, not a second forward.
    ///
    /// Each field of [`ChainInputs`] can be `None`: a bias-only chained head under `Some(0)`,
    /// with the rim copy off. For this reason the caller gives the lane-tick count, and the
    /// method does not read it from a tensor.
    pub fn cond_tables(
        &self,
        chain: &ChainInputs,
        lane_ticks: usize,
    ) -> (Tensor<4>, Tensor<3>, Option<Tensor<2>>) {
        let (f, pc, oct) = (self.fingers, self.key_pc_bins, self.key_octave_bins);
        let device = self.octave_cond.bias.device();
        let octave = self
            .octave_cond
            .table(chain.octave.clone(), lane_ticks, &device)
            .reshape([lane_ticks, 1, pc, oct])
            .expand([lane_ticks, f, pc, oct]);
        let member = self
            .member_cond
            .table(chain.member.clone(), lane_ticks, &device);
        // The named-slot delta needs no table. The correction for change slot `s` is in the
        // own columns of `s`. So this one io-wide vector already carries each outcome, and the
        // host reads the columns of the change slot that it drew. The rim gate already scaled
        // it (see `ChainInputs::named`).
        let named = chain.named.clone();
        match &chain.temporal_rim_gate {
            Some(g) => (
                octave * g.clone().narrow(1, 0, f).reshape([lane_ticks, f, 1, 1]),
                member * g.clone().narrow(1, f, 1).reshape([lane_ticks, 1, 1]),
                named,
            ),
            None => (octave, member, named),
        }
    }

    /// The full output rim for one flattened batch of lane ticks.
    ///
    /// `x` is the (normed) output of the last Mamba layer, `[b, seq, d_model]`. `p_flat` is the
    /// factored embedding of the input io, and `io_flat` is the RAW input io
    /// `[b·seq·lanes, io]`. Returns:
    ///
    /// 1. the io logits `[b, seq, lanes·io]`
    /// 2. the [`ChainInputs`] that the chained heads need when their first factors are known
    /// 3. when the rim copy is on, the diagnostic `[2]` rim-gate means (`[mean g_tmp, mean
    ///    g_rim_copy]`, on the inner backend, over the values of the column groups before the
    ///    broadcast)
    ///
    /// The logits are **unconditioned**. The octave and member segments still need
    /// [`Self::condition_logits`]. Their correction depends on an outcome that this forward
    /// does not have (the target in training, a draw in generation).
    ///
    /// **That correction is not small, and the returned segments are not a usable prediction
    /// alone.** Do not read them as "the answer, plus a small change". They are the FIRST factor
    /// of the chain, and the second factor is *entirely* in the correction. The register
    /// decision is there in particular.
    ///
    /// A measurement gave these values: an octave argmax from this raw segment scores
    /// **53%**, and the conditioned decode scores **100%**. The raw segment carries only the
    /// *marginal* of the octave. The true octave is a median **13.8 logits** below the max
    /// until the correction adds to it. The static tables (`octave_cond.bias`, about 0.13)
    /// look very small next to that. But the dynamic term is `code(q) · U` and it scales with
    /// `‖q‖`, so do not estimate it from the parameters alone.
    ///
    /// Each consumer that decodes, scores or dumps these logits must apply
    /// [`Self::condition_logits`], or send [`Self::cond_tables`] with them (as `--lane-diag`
    /// does). If not, it measures a marginal, and the result looks correct but is not.
    ///
    /// The same is true one level up, for the scheduler → content chain
    /// ([`IoArConfig::named_cond`]). These segments answer "what is the value of this change
    /// slot", over all the change slots that the scheduler can name. A separate
    /// [`ChainInputs`] term gives the correction for "this change slot is the one that
    /// changes".
    fn output_logits(
        &self,
        x: Tensor<3>,
        p_flat: Tensor<2>,
        io_flat: Tensor<2>,
    ) -> (Tensor<3>, ChainInputs, Option<Tensor<1>>) {
        let [b, seq, _d_model] = x.dims();
        let io_dim = self.io_dim();
        let slots = self.fingers + 4;

        // The temporal content: per-lane query → shared lane map → shared finger expansion. The
        // query before `lane_out` is also the context of the chained heads, and (under
        // `rim_gate_from_query`) the input of the rim gates.
        let (mut y, chain_code, q_lane) = if self.bypass {
            // The diagnostic: no temporal content. The memoryless rim is the model.
            let zeros = Tensor::<2>::zeros([b * seq * LANES, io_dim], &x.device()).cast(x.dtype());
            (zeros, (None, None), None)
        } else {
            let q_lane = self.state_queries(x.clone());
            let code = (
                self.octave_cond.code(q_lane.clone()),
                self.member_cond.code(q_lane.clone()),
            );
            let y = self.lane_output_map(q_lane.clone());
            (self.expand_fingers(y, true), code, Some(q_lane))
        };

        let mut temporal_rim_gate = None;
        let mut rim_gate_means = None;
        let mut g_tmp_io: Option<Tensor<2>> = None;
        if let Some(rim_gate_proj) = &self.rim_gate_proj {
            let (g_tmp_slots, g_rim_copy_slots, means) = if self.rim_gate_from_query {
                // One projection, shared by the 16 lanes, reads the query of each lane:
                // `[lane_ticks, 2·slots]`. The first half is temporal, the second the rim copy.
                let q = q_lane
                    .clone()
                    .expect("rim_gate_from_query reads the rim gates from the temporal query");
                let g = burn::tensor::activation::sigmoid(rim_gate_proj.forward(q));
                let g_m = g.clone().inner();
                let means = Tensor::cat(
                    vec![
                        g_m.clone().narrow(1, 0, slots).mean(),
                        g_m.narrow(1, slots, slots).mean(),
                    ],
                    0,
                );
                (
                    g.clone().narrow(1, 0, slots),
                    g.narrow(1, slots, slots),
                    means,
                )
            } else {
                // Per-lane columns from the shared state. The halves: `[b·seq, 2, lanes, slots]`.
                let g = burn::tensor::activation::sigmoid(rim_gate_proj.forward(x));
                let g_m = g.clone().inner();
                let means = Tensor::cat(
                    vec![
                        g_m.clone().narrow(2, 0, LANES * slots).mean(),
                        g_m.narrow(2, LANES * slots, LANES * slots).mean(),
                    ],
                    0,
                );
                let g = g.reshape([b * seq, 2, LANES, slots]);
                let take = |half: usize| -> Tensor<2> {
                    g.clone()
                        .narrow(1, half, 1)
                        .reshape([b * seq * LANES, slots])
                };
                (take(0), take(1), means)
            };
            rim_gate_means = Some(means);
            temporal_rim_gate = Some(g_tmp_slots.clone());
            let g_tmp = self.expand_slots(g_tmp_slots);
            let g_rim_copy = self.expand_slots(g_rim_copy_slots);
            let mut rim_copy = self.rim_copy(io_flat);
            if let Some(combiner) = &self.combiner {
                rim_copy = rim_copy + self.expand_fingers(combiner.forward(p_flat.clone()), false);
            }
            g_tmp_io = Some(g_tmp.clone());
            y = y * g_tmp + rim_copy * g_rim_copy;
        }

        // The named-slot correction (see `IoArConfig::named_cond`). The rim gate `g_tmp` scales
        // it with the rest of the temporal content, so the rim copy still predicts each hold
        // exactly. This forward does NOT add it: the selector of its change slot is an outcome
        // that this forward does not have. So `ChainInputs` carries it to `condition_logits` /
        // `cond_tables`, as for the other two chains. The expansion drops the bias, because
        // the base logits already carry it once and this is a delta on top.
        let named = match (&self.named_out, &q_lane) {
            (Some(proj), Some(q)) => {
                let d = self.expand_fingers(proj.forward(q.clone()), false);
                Some(match &g_tmp_io {
                    Some(g) => d * g.clone(),
                    None => d,
                })
            }
            _ => None,
        };
        // The rectified veto, OUTSIDE the two rim gates: it is the only term that can oppose a
        // wide-open `g_rim_copy`. It changes only sigmoid columns. `condition_logits` adds its
        // corrections later. The two are additive, so their order does not matter. Under
        // `bypass` there is no temporal query, and the veto does nothing.
        if let Some(q) = &q_lane
            && let Some(veto) = self.veto(q)
        {
            y = y - veto;
        }
        if let Some(skip) = &self.prev_out {
            y = y + skip.forward(p_flat);
        }
        assert_eq!([b * seq * LANES, io_dim], y.dims());
        let chain = ChainInputs {
            octave: chain_code.0,
            member: chain_code.1,
            temporal_rim_gate,
            named,
        };
        (
            unflatten_lane_ticks(y, b, seq, LANES),
            chain,
            rim_gate_means,
        )
    }

    /// The **pre-song io**, `[batch, ticks, LANES · io_dim]`: the canonical empty tick. Each
    /// finger rests, the group is the no-instrument group, and no restrike is set. The stack
    /// bit is 1 only if the data has the opening lead-in. Grid tick 0 then opens a musical
    /// step of `LANES` ticks, so "more ticks follow" is `1`.
    ///
    /// The rim is a function of *the previous tick*. At a primed position there is no
    /// previous tick, so the rim reads this io. It is a constant: never a grid tick and never a
    /// target. It costs no tick, nothing scores it, and it only tells the rim copy "hold the
    /// silence". That is correct for each lane that the opening has not reached.
    fn pre_song_io(
        &self,
        batch: usize,
        ticks: usize,
        device: &Device,
        dtype: burn::tensor::DType,
    ) -> Tensor<3> {
        let io_dim = self.io_dim();
        let mut lane_io = vec![0.0f32; io_dim];
        for f in 0..self.fingers {
            lane_io[f * self.finger_width] = 1.0; // the REST sentinel (col 0 of the block)
        }
        // "No instrument" is instrument group 0 with an all-zero member segment, as the io
        // writer writes it (there is no member to name).
        lane_io[self.fingers * self.finger_width + self.fingers] = 1.0;
        // The pre-song io has no acting lane and names no change. So `acting` stays 0 and the
        // `change` segment stays all zero. The io writer writes the same for each lane that
        // is not the acting lane.
        if self.stack_bins > 0 && self.opening_lead_in {
            lane_io[io_dim - self.stack_bins - self.acting_bins - self.change_bins] = 1.0;
        }
        let host: Vec<f32> = lane_io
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

    /// The lane ticks of the rim, one for each (batch, tick, lane). `p_flat` is the factored
    /// embedding, which the memoryless rim paths read. `io_flat` is the RAW io, which the rim
    /// copy and the selectors of the chains read.
    fn rim_lane_ticks(&self, io: Tensor<3>) -> (Tensor<2>, Tensor<2>) {
        let [_b, _seq, width] = io.dims();
        let io_dim = self.io_dim();
        assert_eq!(LANES * io_dim, width, "the model reads all 16 lanes at each tick");
        san(&io);
        let io_flat = flatten_lane_ticks(io, io_dim);
        let p_flat = self.embed_fingers(io_flat.clone());
        (p_flat, io_flat)
    }

    /// The shared input rim: raw io → the shared finger alphabet → the shared per-lane
    /// embedding → the model width. Returns `(in_proj output [b, seq − primed, d_model],
    /// p_flat, io_flat)`.
    ///
    /// `io` is the sequence of the rim. Its first `primed` ticks are the pre-song io
    /// ([`Self::pre_song_io`]) of the class latents. Those latents go into the stack *below*
    /// `in_proj`, so this method drops these ticks, and the temporal path sees only the
    /// `seq − primed` real ticks. For this reason the rim sequence is the longer of the two.
    fn input_rim(
        &self,
        io: Tensor<3>,
        clock: &Option<Tensor<3>>,
        primed: usize,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>) {
        let [b, seq, _width] = io.dims();
        let (p_flat, io_flat) = self.rim_lane_ticks(io);
        let u = match &self.lane_in {
            Some(lin) => lin.forward(p_flat.clone()),
            None => p_flat.clone(),
        };
        // Dense: the 16 lane codes side by side, and the per-lane columns of `in_proj` do the
        // addressing. Factored: each lane addresses the shared bottleneck, the addresses sum,
        // and `in_proj` writes that one vector into the state.
        let u = match &self.lane_addr_in {
            None => unflatten_lane_ticks(u, b, seq, LANES),
            Some(addr) => {
                let [_lanes, d_l, r] = addr.dims();
                u.reshape([b * seq, LANES, d_l])
                    .swap_dims(0, 1)
                    .matmul(addr.val())
                    .sum_dim(0)
                    .reshape([b, seq, r])
            }
        };
        let u = u.narrow(1, primed, seq - primed);
        let x = cat_clock3(u, clock);
        // A model with a clock has the clock columns in `in_proj` from init. Without this
        // check, a caller that gives no clock fails with an unclear matmul dim mismatch deep in
        // burn.
        assert_eq!(
            self.in_proj.weight.dims()[0],
            x.dims()[2],
            "in_proj expects {} input columns but got {}. A clock-enabled model needs its \
             clock at EVERY call site",
            self.in_proj.weight.dims()[0],
            x.dims()[2],
        );
        (self.in_proj.forward(x), p_flat, io_flat)
    }
}

/// Read a hard 0/1 io tick as the logits that **emit it again**.
///
/// The io and the logits of a lane tick have the same layout, but the segments read
/// differently:
///
/// - For each finger, column 0 is the **rest sentinel** in the io (`1` = resting) and the
///   **note gate** in the logits. So it maps `x ↦ 1 − 2x` (rest → −1, sounding → +1).
/// - Each categorical segment feeds a *softmax*, which is shift-invariant. So a one-hot goes
///   through with no change (`x ↦ x`). These segments are the pitch class, octave and drum
///   key of a finger, the group and member of the instrument, and the `change` one-hot.
/// - The stack bit and `acting` are single centered columns, so they map `x ↦ 2x − 1`. The
///   `acting` columns of the 16 lanes are one categorical, not 16 softmaxes. So a shift of
///   one lane changes the distribution.
/// - **The restrike is conditional.** A restrike bit lives for one musical step, and a new
///   musical step clears it. So the rim copy predicts it only while the musical step
///   continues: `x ↦ 2·stack·x − 1`. The factor is the own stack bit of the lane tick. It
///   tells exactly whether the predicted tick is still in this musical step. So the map stays
///   a fixed function of the input io, with no parameters.
///
/// Three places write a restrike bit, and they must agree on its life: this map, the grid
/// ([`LaneTickOverlay::waiting`](crate::song::note_sequence::LaneTickOverlay::waiting)) and
/// generation (`pin_schedule_columns`). Each one ends the pulse exactly at the boundary of the
/// musical step. A round-trip test holds this:
/// `the_rollout_feedback_reproduces_the_aligned_grid_tick_for_tick` (`integration`). It
/// feeds the real grid through the legality projection, the freeze and the overlay. Then it
/// compares the result with the grid, lane tick by lane tick.
///
/// Times `β`, this map is the rim copy. The rim copy predicts each hold exactly, so the
/// temporal path never has to learn the identity. The map is plain elementwise arithmetic on
/// the input, with no parameters.
///
/// The chained corrections never change it. They are temporal content that the rim gate
/// `g_tmp` scales (see `IoAr::apply_chain_cond`). So no interaction that the octave or member
/// head learns can change the rim copy.
///
/// # Shapes
///   - io `[lane_ticks, fingers·finger_width + fingers + groups + members + stack + acting +
///     change]`
///   - output: same
pub fn logit_view(
    io: Tensor<2>,
    fingers: usize,
    finger_width: usize,
    stack_bins: usize,
    acting_bins: usize,
    change_bins: usize,
) -> Tensor<2> {
    let [lane_ticks, width] = io.dims();
    let note_on_w = fingers * finger_width;
    let tail_w = fingers + stack_bins + acting_bins + change_bins;
    let instrument_w = width - note_on_w - tail_w;
    assert!(
        note_on_w + tail_w <= width,
        "logit_view: the io layout must tile the io width"
    );
    assert_eq!(1, stack_bins, "the conditional restrike view reads one bit");
    let mut parts = io.split_with_sizes(
        vec![
            note_on_w,
            fingers,
            instrument_w,
            stack_bins,
            acting_bins,
            change_bins,
        ],
        1,
    );
    let change = parts.pop().unwrap();
    let acting = parts.pop().unwrap();
    let stack = parts.pop().unwrap();
    // The group and the member are adjacent softmax segments and both go through, so the code
    // handles the two as one slice.
    let instrument = parts.pop().unwrap();
    // Restrike bits accumulate across a musical step and reset when the next one opens. So
    // "repeat this lane tick" repeats them only while `stack` says that the musical step
    // continues: `stack·(2r − 1) + (1 − stack)·(−1)` = `2·stack·r − 1`.
    let restrike = parts
        .pop()
        .unwrap()
        .mul(stack.clone().expand([lane_ticks, fingers]))
        .mul_scalar(2.0)
        .add_scalar(-1.0);
    let note_on = parts
        .pop()
        .unwrap()
        .reshape([lane_ticks * fingers, finger_width]);
    // The rest sentinel gives the sign of the note-gate logit. The key coordinates go through
    // (each one is a softmax, which is shift-invariant).
    let note_gate = note_on
        .clone()
        .narrow(1, 0, 1)
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let keys = note_on.narrow(1, 1, finger_width - 1);
    let note_on = Tensor::cat(vec![note_gate, keys], 1).reshape([lane_ticks, note_on_w]);
    Tensor::cat(
        vec![
            note_on,
            restrike,
            instrument,
            stack.mul_scalar(2.0).add_scalar(-1.0),
            acting.mul_scalar(2.0).add_scalar(-1.0),
            change,
        ],
        1,
    )
}

impl IoAr {
    /// The number of **start latents** that open the sequence (see
    /// [`IoArConfig::start_latents`]).
    pub fn start_latents(&self) -> usize {
        self.layers.class_latents.len()
    }

    /// The number of extra **leading** predictions that the start latents give in the next
    /// call on `cursors`. It is `1` while the cursor is at the start of the sequence (the
    /// latents did not fire yet), and `0` for each later call.
    ///
    /// It is the one source of truth for the offset of the whole pipeline. `forward` pairs
    /// that prediction with the pre-song io, the trainer slices one more target tick for it,
    /// and generation reads it from [`Self::prime`].
    pub fn primed_predictions(&self, cursors: &ClassCursors) -> usize {
        usize::from(!self.bypass && self.start_latents() > 0 && cursors.stack == 0)
    }

    /// The chunked (parallel) forward over a window of ticks, for training and the
    /// teacher-forced span.
    ///
    /// The logits are **unconditioned** on the first factors of the chained heads. See
    /// [`Self::condition_logits`] / [`Self::cond_tables`], which read the returned
    /// [`ChainInputs`].
    ///
    /// `cursors` places the start latents, and this call advances it. So when the windows of
    /// a song get the same value in order, the latents go in exactly once, at the first
    /// window. [`Self::primed_predictions`] gives the number of extra leading predictions.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]`: the input ticks
    ///   - clock `[batch_size, sequence, 2K]` (optional): one for each input tick
    ///   - Output.0 logits `[batch_size, sequence + primed, 16 · io_dim]`: the NEXT tick for
    ///     each position. The first `primed` of them predict the FIRST input tick
    ///   - Output.3 rim-gate means `[2]` (diagnostic, inner backend)
    pub fn forward_with_caches(
        &self,
        io: Tensor<3>,
        clock: Option<Tensor<3>>,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Tensor<3>, Vec<Mamba3Cache>, ChainInputs, Option<Tensor<1>>) {
        let [b, seq, _width] = io.dims();
        let primed = self.primed_predictions(cursors);
        // When the start latents fire, the rim has one more tick than the temporal path. Its
        // extra leading tick is the pre-song io, which the rim copy of the primed prediction
        // reads.
        let io = if primed > 0 {
            let pre_song = self.pre_song_io(b, primed, &io.device(), io.dtype());
            Tensor::cat(vec![pre_song, io], 1)
        } else {
            io
        };
        let (x, p_flat, io_flat) = self.input_rim(io, &clock, primed);
        san(&x);
        let (x, caches) = if self.bypass {
            // The caches go through with no change: nothing reads or writes the state. Nothing
            // inserts latents either, so this code moves the cursor past this chunk.
            cursors.stack += seq;
            (x, caches)
        } else {
            let before = cursors.stack;
            let (x, caches) = self.layers.forward(
                x,
                Some(caches),
                self.scan_options.clone(),
                Some(cursors),
                // No padding mask. The tail fill of a window already has zero weight in the
                // loss. Nothing reads the state after the last tick of a song.
                None,
            );
            // The cursor counts the user tokens AND the fired latents. So the difference is the
            // number of latents that this chunk inserted: all of them (`Start`, so they lead
            // the output) or none.
            let inserted = cursors.stack - before - seq;
            assert_eq!(
                if primed > 0 { self.start_latents() } else { 0 },
                inserted,
                "the start latents must go in exactly once, at the start of the sequence"
            );
            // Keep the output of the LAST latent, and the own output of each tick. `prime`
            // gives the same output, so the recurrent path and the chunked path predict tick 0
            // from the same output.
            let x = match inserted {
                0 => x,
                k => x.narrow(1, k - primed, seq + primed),
            };
            (self.norm_f.forward(x), caches)
        };
        san(&x);
        let (y, chain, rim_gate_means) = self.output_logits(x, p_flat, io_flat);
        san(&y);
        (y, caches, chain, rim_gate_means)
    }

    /// **Fire the start latents alone**, with no io tick, and read the logits that they
    /// predict. This is the seedless start of generation, and the recurrent twin of the
    /// leading prediction that [`Self::forward_with_caches`] returns.
    ///
    /// `prime` then `step` runs exactly the sequence that a bare `step` runs (the contract of
    /// burn-stack). So a rollout that primes once and then steps is, tick for tick, the
    /// chunked window of training.
    ///
    /// `None` when no latents wait: none configured, [`IoArConfig::bypass`], or the cursor is
    /// already past them. The method then returns the caches with no change.
    ///
    /// # Shapes
    ///   - Output.0 logits `[batch, 16 · io_dim]` (unconditioned, see [`Self::cond_tables`])
    pub fn prime(
        &self,
        batch: usize,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Option<(Tensor<2>, ChainInputs)>, Vec<Mamba3Cache>) {
        if self.bypass {
            return (None, caches);
        }
        let (out, caches) = self.layers.prime(batch, Some(caches), Some(cursors));
        // When it gets caches, `prime` always returns them (with no change when nothing ran).
        let caches = caches.expect("prime got caches, so it must return them");
        let Some(out) = out else {
            return (None, caches);
        };
        let x = self.norm_f.forward(out).unsqueeze_dim::<3>(1);
        san(&x);
        // No previous tick exists yet, so the rim reads the pre-song io.
        let pre_song = self.pre_song_io(batch, 1, &x.device(), x.dtype());
        let (p_flat, io_flat) = self.rim_lane_ticks(pre_song);
        let (y, chain, _rim_gate_means) = self.output_logits(x, p_flat, io_flat);
        san(&y);
        (Some((y.squeeze_dim(1), chain)), caches)
    }

    /// The recurrent call for one tick (generation).
    ///
    /// The latents that still wait on `cursors` fire *before* this tick, and they only shape
    /// the state. The returned logits are always the logits of this tick. To read the
    /// prediction of the latents, call [`Self::prime`] first: it fires the same latents as a
    /// separate call.
    ///
    /// # Shapes
    ///   - io `[batch_size, 16 · io_dim]`, clock `[batch_size, 2K]` (optional)
    ///   - Output.0 logits `[batch_size, 16 · io_dim]` (unconditioned, see
    ///     [`Self::cond_tables`])
    pub fn step(
        &self,
        io: Tensor<2>,
        clock: Option<Tensor<2>>,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Tensor<2>, Vec<Mamba3Cache>, ChainInputs) {
        let clock3 = clock.map(|c| c.unsqueeze_dim::<3>(1));
        let (x, p_flat, io_flat) = self.input_rim(io.unsqueeze_dim::<3>(1), &clock3, 0);
        let (x, caches) = if self.bypass {
            cursors.stack += 1;
            (x, caches)
        } else {
            let (x, caches) = self
                .layers
                .step(x.squeeze_dim(1), Some(caches), Some(cursors));
            (self.norm_f.forward(x).unsqueeze_dim::<3>(1), caches)
        };
        let (y, chain, _rim_gate_means) = self.output_logits(x, p_flat, io_flat);
        (y.squeeze_dim(1), caches, chain)
    }

    /// **The teacher-forced next-tick prediction** over one window, with all the output heads.
    ///
    /// The window is the input and the target. The input ticks `0..T-1` predict the target
    /// ticks `1..T`. The clock is **output-aligned**: input tick `i` goes with `clock[i+1]`,
    /// the position of the *predicted* tick. So the model gets the position of its answer, and
    /// does not have to find it by accumulation. Generation gives the same alignment.
    ///
    /// **The start latents add one target at the front.** In the call where they fire
    /// ([`Self::primed_predictions`], the first window of a song), tick `0` is a target too.
    /// The latents predict it, not a tick, so the target range starts at `0`, not at `1`. The
    /// primed prediction has no clock: the start latents go in below `in_proj`, and its
    /// position is `0` by construction.
    ///
    /// The method scores the 16 lanes by folding the lane axis into the batch axis
    /// ([`fold_lanes`]). So each output head sees a plain `[batch, sequence, io_dim]` stream.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` (`sequence > 1`)
    ///   - clock `[batch_size, sequence, 2K]` (optional)
    ///   - valid_mask / loss_weight / frontier_mask `[batch_size, sequence - 1 + primed, 16]`
    ///     (optional. `frontier_mask` feeds only the metrics and is on the inner backend)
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
        frontier_mask: Option<Tensor<3>>,
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
        config: &IoConfig,
    ) -> (regression::RegressionOutputIo, Vec<Mamba3Cache>) {
        let [b, sequence, _w] = io.dims();
        assert!(
            sequence > 1,
            "a teacher-forced window needs at least one input tick and one target tick"
        );
        let n = sequence - 1;
        let primed = self.primed_predictions(cursors);
        let inputs = io.clone().narrow(1, 0, n);
        // One target for each prediction: the `n` tick outputs, and the primed one when the
        // latents fire. Then the loss supervises the first tick of the window too.
        let targets = io.narrow(1, 1 - primed, n + primed);
        let clock = clock.map(|c| c.narrow(1, 1, n));
        for (name, side) in [
            ("valid_mask", &valid_mask),
            ("loss_weight", &loss_weight),
            ("collection", &collection),
            ("frontier_mask", &frontier_mask),
        ] {
            if let Some(side) = side {
                assert_eq!(
                    n + primed,
                    side.dims()[1],
                    "{name} has one entry for each TARGET tick, and the start latents add one \
                     (see IoAr::primed_predictions)"
                );
            }
        }

        let (logits, caches, chain, rim_gate_means) =
            self.forward_with_caches(inputs, clock, caches, cursors);
        assert_eq!(n + primed, logits.dims()[1]);
        // Finish the chained heads against the TARGET tick. This is exact for the two jobs. The
        // loss needs `P(octave | true pitch class)` by definition. For argmax correctness, the
        // target conditioning and the predicted conditioning are the same when the first
        // factor is correct. When it is wrong, the tick already counts as incorrect.
        let logits = self.condition_logits(logits, targets.clone(), &chain);
        let io_dim = self.io_dim();
        // The folded batch rows of the drum lane. `fold_lanes` puts the rows in the order
        // `batch · LANES + lane`, so it is each 16th row. It is a constant of the loss, built
        // plain on the inner device of the logits (the Code rules of CLAUDE.md). So it adds no
        // graph step to the tracked loss.
        let drum_mask = {
            let rows = b * LANES;
            let flags: Vec<f32> = (0..rows)
                .map(|r| f32::from(r % LANES == crate::song::instruments::DRUM_LANE))
                .collect();
            Tensor::<1>::from_data(
                burn::tensor::TensorData::new(flags, [rows]),
                &logits.device().inner(),
            )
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
            frontier_mask.map(|f| fold_lanes(f, 1)),
            Some(drum_mask),
            LANES,
            config,
        );
        output.rim_gate_means = rim_gate_means;
        (output, caches)
    }
}

#[cfg(test)]
mod tests;
