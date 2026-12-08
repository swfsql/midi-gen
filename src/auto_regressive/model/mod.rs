//! The **io autoregressor**: one Mamba-3 stack that reads a whole globally-aligned tick
//! (all 16 lanes' stacked io) and predicts the **next** tick's io logits.
//!
//! This is the whole model. The stacked event representation (see `song::note_sequence`)
//! *is* the command grammar: a musical step where `c` fingers change is serialized into `c`
//! ticks, one change each, so the per-tick prediction problem is small and the factored
//! output heads (per-finger note-gate×key, restrike, instrument, stack) can be sampled
//! independently without a joint chord distribution.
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
//! g_tmp, g_rim_copy = σ(rim_gate_proj(x))       # 2 × 16 × (fingers+2) column groups, init-open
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
//! **Two alphabets are shared, so nothing is learned 16× or 8× over.** `lane_in`/`lane_out`
//! speak a lane-invariant io language (lane identity carried by
//! `in_proj`/`early_out_proj`'s per-lane columns), and `finger_embed`/`finger_unembed` a
//! finger-invariant *coordinate* language — see [`IoArConfig::finger_factor_dim`] for why
//! the factored keys still need that: the split makes a pitch class 12 columns instead of
//! 128, but without the shared alphabet it is still **12 columns per finger**, and
//! `MovingHand`'s register bands starve most `(finger, octave)` cells by construction.
//!
//! **Either alphabet's two maps can also be TIED across the rims**
//! ([`IoArConfig::tie_finger_alphabet`], [`IoArConfig::tie_lane_alphabet`]), so a coordinate —
//! or an io feature — is one direction rather than two, trained by every occurrence of it as
//! an input *and* as a target. A tie shares weights only: the output map keeps its own bias and
//! one learnable output scale ([`TiedOut`]). The state rim can be tied the same way
//! ([`IoArConfig::tie_rims`]), and the rim gates can be lifted off the state onto each lane's
//! own query ([`IoArConfig::rim_gate_from_query`]) so 16 lanes stop learning 16 arbitration
//! policies. Under [`IoArConfig::lane_address_rank`] the per-lane rim blocks themselves
//! factor into a per-lane address into ONE shared `r`-dimensional bottleneck — the answer to
//! the 15 non-drum lanes being exchangeable under `LaneOrder::Random`.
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
//! group)`. Two *independent* softmaxes would be a rank-1 table: a model torn between C2 and
//! D4 puts equal mass on the phantoms C4 and D2. The chain rule is an identity, so the pair
//! represents exactly what one wide softmax does. Lane 9 is exempt from the key split — a GM
//! drum number names a sound, not a pitch — and keeps a flat softmax over
//! [`DRUM_KEYS`].
//!
//! **The sequence opens on the start latents, not on a null tick.** `k` learnable `d_model`
//! vectors ([`IoArConfig::start_latents`]) are spliced in below `in_proj`, and the **last** one's
//! output predicts grid tick 0 — so the song's opening is a supervised target like every other
//! tick, and generation bootstraps by emitting those same latents ([`IoAr::prime`]) instead of
//! being handed a synthetic input. The rim, being a function of *the previous tick*, reads the
//! pre-song io there (`IoAr::pre_song_io`).
//!
//! **The rim copy is load-bearing, not an optimization.** One `d_model` vector must serve
//! all 16 lanes; it can only do so because holds and freezes cost nothing. The io tick is a
//! hard 0/1 vector in exactly the logits' layout, so "the next tick repeats this one" is a
//! *fixed* affine map ([`logit_view`]) scaled by a learnable per-slot `β` — not something
//! the temporal path has to learn. From training step 0 the model holds correctly and the
//! temporal path owes only the changed ticks. Watch `joint/changed`, never the hold-inflated
//! all-tick rate (see `regression::JointMetrics`).
//!
//! **The layer stack** is burn-stack's `Layers<Mamba3>`, built through
//! `LayersBuilder::<Mamba3Config>`, with `RotationKind::Complex2D` at a rotation range of 2.0.
//! The model sets each `LayersBuilder` knob that it does not use to off, and it gives the
//! stack no padding mask. So no default of burn-stack decides the layer stack of a run.
//!
//! Two knobs of the layer stack are A/B knobs: a feed-forward part in each layer
//! ([`IoArConfig::mlp_dim`]) and Multi-Gate Residuals ([`IoArConfig::residuals`]). Both are point-wise in the sequence, so
//! they keep the parity below. Two tests hold it:
//! `the_mlp_knob_allocates_one_sub_block_per_layer_and_keeps_step_parity` and
//! `the_multi_gate_knob_replaces_the_additive_skip_and_keeps_every_path_in_parity`.
//!
//! **Three calls must agree tick for tick.** [`IoAr::forward_with_caches`] is the chunked
//! call of training, with the scan options of [`IoArConfig::scan_options`]. [`IoAr::step`] is the
//! recurrent decode of generation. [`IoAr::prime`] emits the start latents alone, with no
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

/// Init-open rim-gate bias: `sigmoid(4) ≈ 0.982`, so a freshly-initialized rim gate is ~open and
/// training learns to *close* it.
pub(crate) const RIM_GATE_OPEN_BIAS: f32 = 4.0;

/// Init bias of the **rectified veto** ([`IoArConfig::silence_veto`]), inside the softplus.
///
/// It is deliberately NOT far enough negative to make the term vanish. `softplus' = σ`, so in
/// the left tail the value and the gradient are the *same* number — buying "exact no-op at
/// init" costs exactly as many orders of magnitude of gradient as it buys in no-op-ness. What
/// actually has to be absent at init is **structure**, and the zero-init weight already
/// supplies that: at `b = −2` the term is a *constant* `softplus(−2) = 0.1269` on every slot,
/// lane and tick, which is a bias — and the output rim's own bias absorbs it in a training step
/// or two.
/// Meanwhile `∂v/∂W = σ(−2)·q = 0.119·q ≠ 0`, so the weight moves immediately. This is why
/// there is no learnable output scale here (the [`TiedOut`] / ReZero idiom): a scale init at 0
/// would zero the weight's gradient too, and would hand the term's SIGN to one global scalar
/// statistic in the first few training steps — see [`IoArConfig::silence_veto`] for why the
/// sign is the load-bearing part.
pub(crate) const VETO_INIT_BIAS: f32 = -2.0;

/// How many MIDI channels ("lanes") the model reads and writes per tick. Fixed by MIDI.
pub const LANES: usize = 16;

#[derive(Config, Debug)]
pub struct IoArConfig {
    /// Number of [`Mamba3`] layers.
    pub n_layer: usize,
    /// Configuration for each [`Mamba3`] block.
    pub mamba_block: Mamba3Config,
    /// The **scan options** of the chunked forward: burn-mamba's [`Mamba3ScanOptions`] — the
    /// SSD path, the chunk length of the scan, and the pathway. The training windows and the
    /// teacher-forced span (`generation::chunked_span`) run that forward. The recurrent
    /// `step` and `prime` do not chunk, so they never read this.
    ///
    /// A cost knob, not a model knob: the scan pads the sequence up to a multiple of the
    /// chunk length with positions that change nothing, and each set of scan options computes
    /// the same values and gradients up to float rounding. Only the shape of the work moves
    /// (speed, VRAM), and the param set does not change. It is still a config field, so a
    /// model config written before it existed does not load (the Code rules of `CLAUDE.md`).
    ///
    /// A chunk length of `None` hands the choice to burn-mamba's optimum (about
    /// `√(state_rank · per_head_dim) / mimo_rank`), which is a rule that can change upstream,
    /// so a production config sets a length. The tiny test configs set `Some(2)`, so the
    /// parity tests cross chunk boundaries and the scan's padding.
    #[config(default = "Mamba3ScanOptions::new(SsdPath::SerialRecalculated)")]
    pub scan_options: Mamba3ScanOptions,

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
    #[config(default = 1)]
    pub acting_bins: usize,
    #[config(default = 9)]
    pub change_bins: usize,

    /// Synthetic positional clock concatenated onto the per-tick input (adds
    /// [`ClockConfig::dim`] columns to `in_proj`). The clock advances once per musical
    /// step — a stack freezes it (see `song::clock::ClockCursor`).
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,

    /// How many learnable **start latents** ([`ClassLatent::Start`]) open every sequence —
    /// the seedless bootstrap. They are `d_model`-wide vectors spliced in *below* the first
    /// layer, so they bypass `in_proj` entirely: they are not io ticks and carry no io
    /// semantics at all, only state.
    ///
    /// **This is what makes the song's first tick a target.** Without them the grid's opening
    /// tick can only be an input (there is nothing before it to predict it from), so how a
    /// song opens is never supervised and a seedless free-run has to be handed a synthetic
    /// null tick training never showed. With them the recurrence is wound up by `k` learned
    /// vectors and the **last** one's output predicts grid tick 0 — one extra leading prediction
    /// per sequence, in training (`forward`) and at generation (`prime`) alike. The earlier
    /// `k − 1` latents are pure state-shaping: their outputs are never read.
    ///
    /// `0` disables the bootstrap and restores the un-supervised opening (the A/B control).
    /// Incompatible with [`Self::bypass`], which runs no temporal path to splice them into.
    #[config(default = 2)]
    pub start_latents: usize,

    /// Adopted from [`IoConfig::opening_lead_in`] (see [`Self::with_io_layout`]) — the only
    /// data-side fact the model needs, and only for the **pre-song io**: the stack bit
    /// the rim copy reads at the primed position, where there is no previous tick.
    /// With the lead-in on, grid tick 0 opens a `LANES`-wide musical step, so "more ticks
    /// follow" is `1`.
    #[config(default = true)]
    pub opening_lead_in: bool,

    /// **Shared finger alphabet** across fingers *and* lanes. With `Some(d_f)`, every
    /// finger's coordinate columns — pitch class, octave and drum key, i.e. its whole block
    /// past the note gate — are read through ONE bias-free `Linear(coords → d_f)` on the input
    /// rim and written back through ONE `Linear(d_f → coords)` (per-coordinate bias) on the
    /// output rim. The per-finger note-gate column and the restrike/instrument/stack tail stay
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
    /// Not an io-layout decision — the io is byte-identical at every setting, so this is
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

    /// **Tie the shared finger alphabet's two maps**: the output map becomes `E' = Eᵀ`, so a
    /// coordinate has ONE direction in the alphabet, trained by every strike of it as an
    /// input *and* as a target. The textbook tied embedding, one level down: the sharing
    /// argument [`Self::finger_factor_dim`] makes across fingers and lanes, extended across
    /// the two rims.
    ///
    /// Only the **weights** are shared. The output map keeps its own per-coordinate bias and a
    /// single learnable output scale ([`TiedOut`]) — the input side reads hard 0/1 io while
    /// the output side emits logits, and the tie pins the weight magnitude to the input
    /// side's. Requires [`Self::finger_factor_dim`]. NOT record-compatible across the switch.
    #[config(default = false)]
    pub tie_finger_alphabet: bool,

    /// **Tie the shared lane alphabet's two maps**: `lane_out = lane_inᵀ`. The same argument
    /// one level up — the lane-invariant io language gets one direction per io feature
    /// instead of two.
    ///
    /// Composes with [`Self::tie_finger_alphabet`]: with both on, the code a tick is embedded
    /// to and the query that re-emits it live in the same basis, so "the next tick repeats
    /// this one" is the identity direction there — the property the rim copy already
    /// exploits, now reachable by the temporal path.
    ///
    /// Requires `lane_factor_dim == lane_out_dim` (both `Some`), and **couples them
    /// permanently**: they can no longer be tuned apart while tied.
    #[config(default = false)]
    pub tie_lane_alphabet: bool,

    /// **Tie the state rim**: `early_out_proj` becomes `in_proj`'s lane rows, transposed —
    /// *the residual-stream direction a lane writes into is the direction it is read from*.
    /// The clock rows (input-only, so they have no output counterpart) and both biases stay
    /// untied, and the tied `early_out_proj` keeps its own scale.
    ///
    /// This is a **stronger claim** than the two alphabet ties above: those tie a vocabulary
    /// (the same io language at both ends), this ties the read/write subspace of the state
    /// across the whole Mamba stack. Worth its own A/B rather than a free ride.
    ///
    /// Requires [`Self::rim_in_width`] `==` [`Self::rim_out_width`], i.e. `lane_factor_dim ==
    /// lane_out_dim` when dense (automatic under [`Self::lane_address_rank`], where both are
    /// the address rank). Under the factorization it ties **both** levels: the shared write
    /// against the shared read, and each lane's address against its own read map.
    #[config(default = false)]
    pub tie_rims: bool,

    /// Read the rim gates off each lane's own **query** (`Linear(d_q → 2·rim_gate_slots)`,
    /// shared across the 16 lanes) instead of off the shared state (`Linear(d_model →
    /// 2·16·rim_gate_slots)`, per-lane columns).
    ///
    /// `rim_gate_proj` is otherwise the last rim component that spends per-lane columns of
    /// its own: 16 lanes each learn their own temporal-vs-rim-copy arbitration policy from
    /// scratch. Everything else on the rim already obeys the rule that makes lane sharing
    /// safe — *anything computed from a lane's own code or query can be shared across lanes,
    /// because lane identity was already injected by `in_proj` / `early_out_proj`* (the
    /// silence veto reads its lane's query; the rim gate does not). At `d_q = 256` that is ~5k
    /// parameters instead of ~123k, and the rim gate then rides the same `d_q` bottleneck its
    /// lane's content does. Incompatible with [`Self::bypass`], which computes no query.
    #[config(default = false)]
    pub rim_gate_from_query: bool,

    /// **Addressing × decoding** factorization of the per-lane state rim: instead of 16
    /// independent `d_l → d_model` writes and 16 independent `d_model → d_q` reads, every
    /// lane addresses a shared `r`-dimensional bottleneck.
    ///
    /// ```text
    /// in :  a_t = Σ_c N_c · u_t[c]              N_c : d_l → r     (per lane)
    ///       x   = in_proj([a_t | clock_t])      in_proj : r → d_model  (SHARED write)
    /// out:  c_t = early_out_proj(x)             early_out_proj : d_model → r (SHARED read)
    ///       q_t[c] = M_c · c_t                  M_c : r → d_q     (per lane)
    /// ```
    ///
    /// **Why**: under [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random) the 15
    /// non-drum lanes are drawn from a uniform permutation on every parse, so they are
    /// exchangeable by construction and their per-lane rim blocks are 15 copies learning the
    /// same statistics (~2.9M of the rim's 3.17M at the production config). Tying them
    /// outright would collapse the model — identical read columns ⇒ identical queries ⇒ all
    /// 15 lanes predict the same notes — so the sharing goes into the *decode* instead: all
    /// lanes write into and read out of ONE `r`-dimensional subspace of the state, and lane
    /// identity is only the address that picks a lane's part out of it.
    ///
    /// Note this is a **real bottleneck on both rims**: one tick's whole 16-lane input is
    /// summed into `r` numbers before it enters the state, and the output rim reads `r` of
    /// the `d_model` state dimensions. `r` must stay strictly below `d_model` — at `r =
    /// d_model` the shared write is invertible and the per-lane maps can undo it, so nothing
    /// is shared (the same argument as [`Self::finger_factor_dim`]).
    #[config(default = "None")]
    pub lane_address_rank: Option<usize>,

    /// **Rim copy** — "the next tick repeats this one", for free. The input io
    /// tick already lives in the logits' layout, so the rim copy is the fixed
    /// [`logit_view`] affine times a learnable per-slot `β` (per finger + instrument +
    /// stack), scaled by the rim gate `g_rim_copy`. Holds and freezes — the overwhelming
    /// majority of lane ticks — are then correct from training step 0 and the temporal path
    /// only owes the changed ticks. Turning this off makes the temporal path re-derive identity
    /// through state (the pre-rim behaviour). NOT record-compatible with `false`.
    #[config(default = true)]
    pub rim_copy: bool,

    /// Initial value of the rim copy's per-slot `β`. Sets how sharp the "same again"
    /// prediction starts: a sigmoid column reads `σ(±β)`, a key softmax puts `e^β/(e^β + 127)`
    /// on the held key (≈0.76 at 6.0). Trainable — this is only the starting point.
    #[config(default = 6.0)]
    pub rim_copy_scale_init: f32,

    /// Add a learnable **delta** on top of the rim copy: a zero-init
    /// `Linear(factored → factored)` (shared over lanes) whose output is expanded through
    /// the shared finger output map *without* its per-key bias (the temporal path adds `b_k`
    /// once). Starts as an exact no-op. Requires [`Self::rim_copy`].
    #[config(default = false)]
    pub rim_copy_combiner: bool,

    /// **Rectified veto**: a one-directional, additive correction that no rim gate scales,
    /// `−softplus(Linear(d_q → 2·fingers + stack))` read off each lane's own query, subtracted
    /// from every **sigmoid** logit of the lane tick — each finger's note gate, each finger's
    /// restrike bit, and the stack bit.
    ///
    /// **This replaces a multiplicative silence gate, which could not veto anything.** The old form
    /// scaled the *combined* rim output by `σ ∈ (0, 1)`, and scaling a logit only shrinks it
    /// toward **0** — where `σ(0) = 0.5`. So "fully closed" was maximum uncertainty, not
    /// silence: on a resting finger sitting at the rim copy's `ℓ ≈ −9` it *raised* the
    /// on-probability by ~4000×, and the best it could ever win on a false positive was a coin
    /// flip. Worse, on the softmax segments `×g` is a **temperature** (closing made the key more
    /// random), and it landed before [`IoAr::condition_logits`], so a closing silence gate
    /// flattened the octave/member *base* while leaving the zero-init chain correction at full
    /// size —
    /// desynchronising the two factors of a chained head. The optimizer pinned it open in every
    /// run, which was the correct response to the shape rather than a verdict on the idea.
    ///
    /// Three properties carry the replacement:
    ///
    /// - **Additive and rectified.** `softplus ≥ 0` subtracted, so the term is off most of the
    ///   time and unbounded when on — it can push a logit past the decision boundary, which is
    ///   what "veto" has to mean.
    /// - **Outside the rim gates.** No rim gate scales it. `g_rim_copy` runs wide open and the
    ///   rim copy insists on holding (a sounding finger keeps sounding, a restrike repeats); the
    ///   temporal path can only argue with it through `g_tmp`, which is attenuable on that very
    ///   slot. A downward term outside the rim gates is the one thing that can oppose a wide-open
    ///   rim copy unconditionally — and "release a note the rim copy insists on holding" is the
    ///   free run's most audible failure. Note the sign is what keeps this from degenerating: a
    ///   *bidirectional* term outside the rim gates, on the note-gate column, would simply take
    ///   that column out of the rim gates, and the rim copy's free holds
    ///   (the property the whole design leans on) would go with it.
    /// - **Read off `q`, not the input tick.** Cross-lane onset bleed is time-locked to
    ///   *another* lane onsetting this tick; a function of this lane's own previous io is
    ///   identical on both populations and cannot express it. That information is in the state
    ///   and nowhere else. Reading `q` is also strictly cheaper (`d_q < f_io`) and non-redundant
    ///   — "was this finger resting?" is already what `rim_copy_t` encodes structurally.
    ///
    /// **Every sigmoid slot gets one; the softmax segments get nothing, because there is nothing
    /// to give them.** A uniform additive shift on a softmax is the exact identity, so a per-slot
    /// veto on pitch class / octave / drum key / group / member would be a no-op with parameters
    /// — not expressive power withheld. The note-gate and restrike columns take **separate** slots
    /// rather than sharing one per finger: they encode different predicates (existence vs
    /// articulation-given-existence) over different populations — restrike's loss is masked to
    /// target-active fingers — and a shared scalar would let the abundant sustain-without-restrike
    /// population push the veto *up* on the note gate of a correctly sounding note.
    ///
    /// On the stack bit the veto's fixed sign points toward **settling sooner**, which is the
    /// direction [`crate::auto_regressive::generation`]'s runaway guard already defends; the risk
    /// it adds is truncated stacks, not unbounded ones.
    ///
    /// Inert under [`Self::bypass`] (there is no temporal query to read). `false` = the control.
    #[config(default = true)]
    pub silence_veto: bool,

    /// **The scheduler → content chain.** A zero-init `Linear(d_q → factored_io)` whose output,
    /// expanded through the shared finger alphabet, is added to the logits **of the one slot the
    /// scheduler named** — that lane's `acting` column times its `change` one-hot. Everything
    /// else in the lane tick is untouched.
    ///
    /// It closes the gap the serialized grammar opened. `acting` × `change` says which lane's
    /// which slot moves at this tick, and the content heads say what every slot's value will be —
    /// but the two were drawn off the logits of one lane tick with nothing tying them together,
    /// so the content head answered a MARGINAL ("will finger f sound next tick?", whose honest
    /// answer is "it holds", because 15 of 16 lanes really do) where generation reads a CONDITIONAL
    /// ("given finger f is the one changing, what does it change to?"). Measured on HAR-036, 88 of
    /// 248 teacher-forced change ticks decoded a named slot that moves nothing — 79 of them missed
    /// onsets, and on every one of those the pitch-class head had already named the right class
    /// while only the note gate refused, at a median logit of −1.22.
    ///
    /// This is the same construction as [`Self::octave_cond_rank`] / [`Self::member_cond_rank`],
    /// one level up: the base logits stay the marginal — which is what the rim copy is
    /// cheap at, what `joint/changed` scores, and what the other fifteen lanes need — and a
    /// **zero-init** correction, trained only on the ticks where the slot really is named, carries
    /// "and given you are the change, here is the difference". Training therefore starts at the
    /// plain independent product and pays weight decay for every departure from it.
    ///
    /// The selector is the target tick in training and the drawn `(acting, change)` at generation,
    /// exactly as the other two chains do it — and both are already columns of the io, so no
    /// new plumbing carries them. It is temporal CONTENT, so it rides `g_tmp` and vanishes
    /// wherever the rim defers to the rim copy; the rim copy still predicts each hold exactly.
    ///
    /// The decode-time legality projection
    /// ([`crate::sampling::fingers::collapse_named_finger_host`]) stays either way — removing an
    /// atom the grammar forbids is right whatever the model believes — but with the correction
    /// trained, that atom should carry little mass and the renormalization becomes a residual
    /// rather than the whole fix.
    ///
    /// Inert under [`Self::bypass`] (there is no temporal query to read). `false` = the control.
    #[config(default = true)]
    pub named_cond: bool,

    /// Always-on bias-free `Linear(factored_io → io)` skip from the input tick straight to
    /// the logits, added outside the rim gates. Overlaps the rim copy; default off.
    #[config(default = false)]
    pub prev_to_out: bool,

    /// Diagnostic: bypass the temporal stack entirely, predicting the next tick from the
    /// current one with the memoryless rim alone (rim copy + skip). The "can a stateless
    /// rim copy + delta model do it?" baseline. Requires [`Self::prev_to_out`].
    #[config(default = false)]
    pub bypass: bool,

    /// **Per-layer SwiGLU feed-forward sub-block** (burn-stack's
    /// [`GatedMlp`]): with `Some(d_ff)` every Mamba layer runs
    /// a second Pre-LN residual sub-block after its mixer,
    ///
    /// ```text
    /// h₁ = mixer(norm1(x))                 the SSM sub-block (always)
    /// h₂ = mlp(norm2(x + h₁))              [v | g] = fc1(·) ; mlp = fc2(v ⊙ silu(g))
    /// out = x + h₁ + h₂
    /// ```
    ///
    /// `None` (the default, and the A/B control) keeps the mixer-only layers this model has
    /// always had — the reference configs' `d_intermediate = 0`.
    ///
    /// **Why it might help here**: the SSM mixer is where *time* is handled, and this model
    /// asks a single `d_model` vector to serve all 16 lanes at once; the per-tick work that is
    /// *not* temporal — combining the 16 lanes' codes with the clock into "which lane changes
    /// what next" — currently has only the mixer's own point-wise projections to happen in.
    /// The MLP is exactly that capacity, point-wise in the sequence, so it costs no state and
    /// leaves every recurrence contract untouched (`forward` / `step` / `prime` parity holds
    /// by construction — the same map at different ranks).
    ///
    /// **Cost**: `3 · d_model · d_ff` parameters *per layer* (`fc1` is fused `d_model → 2·d_ff`,
    /// `fc2` is `d_ff → d_model`) plus the matching activations — at `n_layer = 12`,
    /// `d_model = 384` this is ~13M params for the conventional `d_ff = 2·d_model`, so watch
    /// the 4.6 GB VRAM ceiling. `d_intermediate` is passed **unrounded** (`multiple_of = 1`):
    /// midi-gen trains from scratch and matches no reference checkpoint's shape, so the width
    /// configured is the width allocated. Biases follow the block's
    /// [`Mamba3Config::has_proj_bias`].
    ///
    /// Has no effect under [`Self::bypass`], which runs no layers at all. Changes the param
    /// set ⇒ NOT record-compatible; needs a fresh `name--NNN` dir.
    #[config(default = "None")]
    pub mlp_dim: Option<usize>,

    /// How the **inter-layer residual** is threaded through the [`Layers`] stack.
    /// [`ResidualsConfig::Standard`] (the default, and the A/B control) is the plain additive
    /// Pre-LN skip every run so far has used; [`ResidualsConfig::MultiGate`] replaces it with
    /// burn-stack's Multi-Gate Residuals — `n_stream` parallel residual streams that grow by
    /// *accumulation* over the first `n_stream − 1` layers (stream 1 is the stack input,
    /// then each layer's output is appended as a new stream) and are thereafter each lerped
    /// towards the current layer output by their own sigmoid gate, before an attention pool
    /// over the streams produces the next layer's input.
    ///
    /// **Why it might help here**: one additive stream makes depth a single running sum, so a
    /// feature written by layer 2 and needed by layer 11 has to survive every intervening
    /// layer's contribution. MGR keeps several streams with *different* gate biases, i.e.
    /// several depth timescales at once — an early stream that barely updates carries the
    /// stack input (the lane codes and the clock) up unchanged while a fast one does the
    /// per-layer work. That is the same "inertia buys continuity" argument the rim copy makes
    /// along *time*, applied along *depth*.
    ///
    /// **Cost**: `2 · d_model + n_stream` parameters per layer — negligible — but the streams
    /// tensor is `[batch, sequence, n_stream, d_model]`, so activation memory over a window
    /// scales with `n_stream`. Watch the 4.6 GB ceiling before raising it.
    ///
    /// **Output scale**: every MGR update is a convex combination, so the stack's output stays
    /// `O(1)` where the additive skip grows it with depth. This model always runs `norm_f`
    /// (an [`RmsNorm`]) before the output rim, so the two are interchangeable there and no
    /// output head has to be re-tuned for the switch — the caveat burn-stack's module docs
    /// raise for an output map with no norm before it does not apply.
    ///
    /// Inert under [`Self::bypass`], which runs no layers to thread anything between. Changes
    /// the param set ⇒ NOT record-compatible; needs a fresh `name--NNN` dir. Prefer
    /// [`Self::with_multi_gate_streams`], which derives the carry bias from this config's own
    /// depth rather than leaving it to be re-computed against the wrong `n_layer`.
    #[config(default = "ResidualsConfig::Standard")]
    pub residuals: ResidualsConfig,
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
            .with_acting_bins(io.acting_width())
            .with_change_bins(io.change_bins())
            .with_opening_lead_in(io.opening_lead_in)
    }

    /// Thread the stack's residuals through **Multi-Gate Residuals** over `n_stream` streams
    /// (see [`Self::residuals`]), deriving both bias knobs from this config's own depth:
    ///
    /// - `init_bias` = burn-stack's [`MultiGateResidualConfig::depth_init_bias`] over the
    ///   layers that actually *mix* — `n_layer − (n_stream − 1)`, the stack minus the ones
    ///   spent accumulating the streams. That is the Highway-Networks carry bias, scaled so a
    ///   layer's increment stays `O(1)` at this depth; computing it against the wrong depth is
    ///   the whole reason this is a method and not a literal at the experiment site.
    /// - `init_bias_offset` spreads the streams over that bias down to `0`, so they start on
    ///   **different depth timescales** — a carry-biased stream that hands the stack input up
    ///   nearly untouched, an update-biased one that tracks the current layer. The paper's
    ///   uniform init (every stream equal) is the `init_bias_offset = 0` control, reachable by
    ///   setting [`Self::residuals`] directly.
    ///
    /// `per_virtual_layer` is set but moot: this model configures no virtual-layer schedule,
    /// so virtual and real depth are the same `n_layer` either way.
    ///
    /// Panics when the stack is too shallow to carry `n_stream` streams (burn-stack's own
    /// assert — pick fewer streams, or set [`Self::residuals`] with an explicit bias).
    pub fn with_multi_gate_streams(self, n_stream: usize) -> Self {
        assert!(
            n_stream >= 2,
            "multi-gate residuals need at least 2 streams (1 stream is the standard skip,              which is `ResidualsConfig::Standard`)"
        );
        assert!(
            self.n_layer > n_stream - 1,
            "a {n_stream}-stream MGR spends {} of the {} layers accumulating, leaving none to              mix",
            n_stream - 1,
            self.n_layer,
        );
        let init_bias =
            MultiGateResidualConfig::depth_init_bias(self.n_layer - (n_stream - 1), n_stream);
        self.with_residuals(ResidualsConfig::MultiGate {
            n_stream,
            init_bias,
            // stream `i` starts at `init_bias · (1 − i/(n−1))`: the first carry-biased, the
            // last at `σ(0) = 0.5`.
            init_bias_offset: -init_bias / (n_stream - 1) as f64,
            per_virtual_layer: true,
        })
    }

    /// One note-on finger's block: `[rest/note gate | pitch class | octave | drum key]`. Must
    /// equal [`IoConfig::note_on_finger_width`].
    pub const fn note_on_finger_width(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins + self.drum_key_bins
    }

    /// One finger's **coordinate** columns — its block minus the note gate, i.e. everything the
    /// shared finger alphabet compresses (see [`Self::finger_factor_dim`]).
    pub const fn finger_coord_dim(&self) -> usize {
        self.note_on_finger_width() - 1
    }

    /// One lane's io width: `[note_on (fingers·block) | restrike (fingers) |
    /// instrument group | instrument member | stack | acting | change]`. Must equal
    /// [`IoConfig::io_dim`].
    pub const fn io_dim(&self) -> usize {
        self.note_on_fingers * self.note_on_finger_width() + self.tail_dim()
    }

    /// The io after the note-on segment — `restrike | group | member | stack | acting |
    /// change` — which the finger alphabet passes through untouched.
    pub const fn tail_dim(&self) -> usize {
        self.note_on_fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
            + self.acting_bins
            + self.change_bins
    }

    /// One lane's width in the **factored** view: per finger `1 (note gate) + d_f` instead of the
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
    /// output heads read (see [`ChainCond`]).
    pub fn lane_query_dim(&self) -> usize {
        self.lane_out_dim.unwrap_or_else(|| self.factored_io_dim())
    }

    /// How many rim-gate slots one lane needs: one per finger (broadcast over its key block and
    /// its restrike bit) + one for the instrument (both axes together — they move as one
    /// event) + one for the stack bit + one for the `acting` column + one for the `change`
    /// one-hot.
    ///
    /// `acting` and `change` name one event too, but they get **separate** slots: `acting`
    /// is one column read jointly across the lanes and `change` is a per-lane softmax
    /// segment, so the two want different rim copy scales `β`. The rim copy is informative for a
    /// lane mid-run of its own changes and near-useless the tick its turn ends.
    pub const fn rim_gate_slots(&self) -> usize {
        self.note_on_fingers + 4
    }

    /// What `in_proj` reads for the lanes, **before** the clock columns: the 16 per-lane codes
    /// concatenated, or the single summed address under [`Self::lane_address_rank`].
    pub fn rim_in_width(&self) -> usize {
        self.lane_address_rank
            .unwrap_or_else(|| LANES * self.lane_in_dim())
    }

    /// What `early_out_proj` emits: the 16 per-lane queries concatenated, or the shared
    /// address read under [`Self::lane_address_rank`].
    pub fn rim_out_width(&self) -> usize {
        self.lane_address_rank
            .unwrap_or_else(|| LANES * self.lane_query_dim())
    }

    /// Every constraint the tie / factorization knobs put on the rest of the layout, checked
    /// once at init so a bad combination fails at launch rather than as a matmul dim mismatch
    /// deep inside a forward.
    fn assert_sharing(&self) {
        assert!(
            !self.tie_finger_alphabet || self.finger_factor_dim.is_some(),
            "tie_finger_alphabet ties the finger alphabet's output map to its embedding, so \
             there has to be one (finger_factor_dim)"
        );
        if self.tie_lane_alphabet {
            assert_eq!(
                self.lane_factor_dim, self.lane_out_dim,
                "tie_lane_alphabet makes lane_out the transpose of lane_in, so the two lane \
                 dims are one dim — set them equal (and both Some)"
            );
            assert!(
                self.lane_factor_dim.is_some(),
                "tie_lane_alphabet ties the lane alphabet's two maps, so there has to be one \
                 (lane_factor_dim / lane_out_dim)"
            );
        }
        assert!(
            !self.tie_rims || self.rim_in_width() == self.rim_out_width(),
            "tie_rims makes early_out_proj the transpose of in_proj's lane rows, so the two \
             widths are one width: got {} in vs {} out (set lane_factor_dim == lane_out_dim, \
             or use lane_address_rank, which makes both the rank)",
            self.rim_in_width(),
            self.rim_out_width(),
        );
        assert!(
            !self.rim_gate_from_query || !self.bypass,
            "rim_gate_from_query reads the rim gates off the temporal query, which bypass does \
             not compute"
        );
        if let Some(d_ff) = self.mlp_dim {
            assert!(
                d_ff >= 1,
                "mlp_dim is the feed-forward sub-block's inner width; None (not 0) turns it off"
            );
            assert!(
                !self.bypass,
                "bypass runs no layers, so a per-layer mlp would only add dead parameters"
            );
        }
        if let Some(r) = self.lane_address_rank {
            assert!(
                r >= 1 && r < self.mamba_block.d_model,
                "lane_address_rank must compress the state rim (1 ≤ r < d_model = {}); at \
                 r = d_model the shared write is invertible and each lane's address can undo \
                 it, so nothing is shared",
                self.mamba_block.d_model,
            );
        }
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
/// `r` caps how many independent correction patterns the chained head can keep. Full is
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
    /// leaves the chained head a static bias table.
    pub basis: Option<Param<Tensor<3>>>,
    /// Static correction `A [groups, members]`, zero-init.
    pub bias: Param<Tensor<2>>,
}

impl ChainCond {
    /// `rank`: `Some(0)` bias-only, `Some(r)` rank-`r`, `None` full (a direct `d_q`-wide
    /// basis, which is *cheaper* than the factored form once `r` passes
    /// `d_q · G · M / (d_q + G · M)` — about 87 for the octave head).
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

    /// The correction table `[lane_ticks, groups, members]` for every possible first-factor
    /// outcome. Materialized whole only at generation (one tick, ~17k floats); the training
    /// path gathers instead — see [`Self::gather`].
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

    /// The correction for the outcomes actually selected: `sel [lane_ticks, slots, groups]`
    /// one-hots (one "slot" per finger for octaves, a single slot for members) against the
    /// table, giving `[lane_ticks, slots, members]`.
    ///
    /// Gathers rather than materializing the table per slot, so a training window costs one
    /// `[lane_ticks, G, M]` intermediate instead of `lane_ticks · slots · G · M`.
    fn gather(&self, code: Option<Tensor<2>>, sel: Tensor<3>) -> Tensor<3> {
        let [lane_ticks, slots, groups] = sel.dims();
        let [_g, members] = self.bias.dims();
        // static part: `sel · A`, one shared table for every lane tick and slot.
        let mut out = sel
            .clone()
            .reshape([lane_ticks * slots, groups])
            .matmul(self.bias.val())
            .reshape([lane_ticks, slots, members]);
        // context part: `sel · (c · U)`, a per-LANE-TICK table batched over the slots.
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

/// What the chained heads need to finish the logits of a lane tick once their first factors
/// are known — produced by the forward, consumed by [`IoAr::condition_logits`] (training /
/// metrics) or [`IoAr::cond_tables`] (generation).
///
/// The first axis holds one entry per lane tick, `batch · sequence · lanes`, in the order of
/// the grid: the lanes of a tick are contiguous.
#[derive(Clone, Debug)]
pub struct ChainInputs {
    /// Context code for the octave head, `[lane_ticks, r]`. `None` for a bias-only chained
    /// head or under [`IoArConfig::bypass`].
    pub octave: Option<Tensor<2>>,
    /// Context code for the instrument member head, `[lane_ticks, r]`.
    pub member: Option<Tensor<2>>,
    /// The temporal path's per-slot rim gate `g_tmp`, `[lane_ticks, rim_gate_slots]`. A
    /// correction is temporal content, so it rides this rim gate and vanishes wherever the rim
    /// defers to the rim copy. `None` when the rim copy is off (the temporal path is then
    /// the whole output).
    pub temporal_rim_gate: Option<Tensor<2>>,
    /// The **named-slot** correction, `[lane_ticks, io_dim]`, already expanded to the io
    /// width and already scaled by the rim gate `g_tmp` (see [`IoArConfig::named_cond`]).
    /// Unlike the two `ChainCond` tables this is the output of one plain map, not a per-outcome
    /// table: the delta for slot `s` lives in slot `s`'s own columns, so ONE io-wide vector
    /// carries every outcome at once and the selector only has to mask it. `None` when the knob
    /// is off or under [`IoArConfig::bypass`].
    pub named: Option<Tensor<2>>,
}

/// The output side of a **tied pair**: `y = scale · (x · Wᵀ) + bias`, where `W` is the paired
/// *input* map's weight `[in, out]` and this output map runs `out → in`.
///
/// A tie shares **weights only**. Two things stay private to the output map:
/// - its **bias**, which has no counterpart on the input side at all (zero-init: a logit bias
///   of 0 is the neutral start, and every output head downstream is either a softmax or a
///   sigmoid);
/// - one learnable **scale**, init `1`. The input side sees hard 0/1 io while the output
///   side emits logits, and the tie pins the weight magnitude to whatever the input side
///   wants; a single scalar per tied output map buys the output magnitude back and removes the
///   failure mode outright.
///
/// The weight is never stored here — it is read from the owning map at use site
/// (`w.val().transpose()`), so exactly one [`Param`] exists per tied pair and the optimizer
/// sees exactly one entry for it.
#[derive(Module, Debug)]
pub struct TiedOut {
    /// Per-output bias `[out]`, zero-init. `None` for a bias-free output map.
    pub bias: Option<Param<Tensor<1>>>,
    /// The output map's own output scale `[1]`, init `1`.
    pub scale: Param<Tensor<1>>,
}

impl TiedOut {
    fn init(out: usize, bias: bool, device: &Device) -> Self {
        Self {
            bias: bias.then(|| Param::from_tensor(Tensor::<1>::zeros([out], device))),
            scale: Param::from_tensor(Tensor::<1>::ones([1], device)),
        }
    }

    /// `x [lane_ticks, out] · Wᵀ` for the paired weight `w [in, out]`, scaled and (optionally)
    /// biased — the transposed twin of `Linear::forward` on that same `w`.
    ///
    /// `bias = false` drops `b` for callers that add it themselves once (the rim copy combiner
    /// rides on top of a path that already carries it).
    fn forward(&self, x: Tensor<2>, w: Tensor<2>, bias: bool) -> Tensor<2> {
        let y = x.matmul(w.transpose()) * self.scale.val().unsqueeze_dim::<2>(0);
        match (bias, &self.bias) {
            (true, Some(b)) => y + b.val().unsqueeze_dim::<2>(0),
            _ => y,
        }
    }
}

#[derive(Module, Debug)]
pub struct IoAr {
    /// Shared finger embedding `E: Linear(coords → d_f)` (bias-free), applied to every
    /// finger of every lane. `None` under the dense layout. Under
    /// [`IoArConfig::tie_finger_alphabet`] this is also the **output map**, transposed.
    pub finger_embed: Option<Linear>,
    /// Shared finger output map `E': Linear(d_f → coords)` (per-coordinate bias). `None` when
    /// tied to [`Self::finger_embed`] (then [`Self::finger_unembed_tied`] carries the bias
    /// and the scale) or when there is no alphabet.
    pub finger_unembed: Option<Linear>,
    /// The finger output map's own bias + scale under [`IoArConfig::tie_finger_alphabet`].
    pub finger_unembed_tied: Option<TiedOut>,
    /// Chains the **octave** logits on the pitch class (see [`ChainCond`]).
    pub octave_cond: ChainCond,
    /// Chains the instrument **member** logits on the group.
    pub member_cond: ChainCond,
    /// Shared per-lane input embedding (see [`IoArConfig::lane_factor_dim`]). Under
    /// [`IoArConfig::tie_lane_alphabet`] this is also the per-lane **output** map, transposed.
    pub lane_in: Option<Linear>,
    /// Shared per-lane output map (see [`IoArConfig::lane_out_dim`]). `None` when tied to
    /// [`Self::lane_in`] or when there is no lane alphabet.
    pub lane_out: Option<Linear>,
    /// The lane output map's own bias + scale under [`IoArConfig::tie_lane_alphabet`].
    pub lane_out_tied: Option<TiedOut>,
    /// The state write: `[rim_in_width | clock] → d_model`. Under
    /// [`IoArConfig::tie_rims`] its lane rows are also the state **read**, transposed.
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub norm_f: RmsNorm,
    /// The state read: `d_model → rim_out_width`. `None` when tied to [`Self::in_proj`].
    pub early_out_proj: Option<Linear>,
    /// The state read's own bias + scale under [`IoArConfig::tie_rims`].
    pub early_out_tied: Option<TiedOut>,
    /// Per-lane **address** into the shared rim bottleneck, `[LANES, d_l, r]` (see
    /// [`IoArConfig::lane_address_rank`]). `None` under the dense rim.
    pub lane_addr_in: Option<Param<Tensor<3>>>,
    /// Per-lane **read** out of it, `[LANES, r, d_q]`. `None` under the dense rim, and also
    /// when tied — [`IoArConfig::tie_rims`] makes it [`Self::lane_addr_in`] transposed.
    pub lane_addr_out: Option<Param<Tensor<3>>>,
    /// The rim gates, init-open: the first half scales the temporal content, the second half
    /// the rim copy. `d_model → 2·16·rim_gate_slots` (per-lane columns) or, under
    /// [`IoArConfig::rim_gate_from_query`], `d_q → 2·rim_gate_slots` shared across the lanes.
    /// Either way the *decision* comes from state and the rim copy's *content* is memoryless.
    pub rim_gate_proj: Option<Linear>,
    /// The rim copy's per-slot scale `β` `[rim_gate_slots]` (see [`IoArConfig::rim_copy`]).
    pub rim_copy_scale: Option<Param<Tensor<1>>>,
    /// Optional zero-init learned delta on the rim copy (see
    /// [`IoArConfig::rim_copy_combiner`]).
    pub combiner: Option<Linear>,
    /// Optional **named-slot** correction map, `d_q → factored_io`, zero-init weight and
    /// bias (see [`IoArConfig::named_cond`]). Its output is expanded through the shared finger
    /// alphabet and masked to the slot the scheduler named.
    pub named_out: Option<Linear>,
    /// Optional rectified veto map, `d_q → 2·fingers + stack` (see
    /// [`IoArConfig::silence_veto`]). Zero-init weight, bias `VETO_INIT_BIAS`.
    pub veto_proj: Option<Linear>,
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
    pub acting_bins: usize,
    pub change_bins: usize,
    /// Per-lane query width `d_q` — also the context width the chained heads and (under
    /// [`IoArConfig::rim_gate_from_query`]) the rim gates read.
    pub lane_query_dim: usize,
    /// What `in_proj` reads for the lanes, before its clock columns — the rows
    /// [`IoArConfig::tie_rims`] hands to the state read (see [`IoArConfig::rim_in_width`]).
    pub rim_in_width: usize,
    /// See [`IoArConfig::rim_gate_from_query`].
    pub rim_gate_from_query: bool,
    pub bypass: bool,
    /// Whether the data carries the opening lead-in — read only by `IoAr::pre_song_io`.
    pub opening_lead_in: bool,
    /// See [`IoArConfig::scan_options`]. A config, not a record: no param, nothing to save.
    #[module(skip)]
    pub scan_options: Mamba3ScanOptions,
}

impl IoArConfig {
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
        // fan-in of ONE lane's map, matching what `Linear` would have given the per-lane
        // column block these replace.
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

        // The rim gates of both rim paths read the LAST Mamba layer's output; init-open, so from
        // training step 0 the rim copy already contributes (holds are right immediately) and
        // training learns to CLOSE a path where it should not contribute.
        let (rim_gate_proj, rim_copy_scale) = if self.rim_copy {
            // From the shared state (per-lane columns) or from each lane's own query (one
            // projection, shared across the 16 lanes) — see `rim_gate_from_query`.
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
        // The scheduler → content chain: a zero-init delta for whichever slot the `acting` ×
        // `change` draw names. Zero at init, so the model starts at the plain marginal and pays
        // weight decay for every departure from it (see `IoArConfig::named_cond`).
        let named_out = self.named_cond.then(|| {
            LinearConfig::new(d_q, f_io)
                .with_initializer(Initializer::Zeros)
                .init(device)
        });
        // The rectified veto: one slot per SIGMOID logit of a lane tick — each finger's
        // note gate, each finger's restrike bit, the stack bit. Zero weight so it carries no
        // structure at init, and a bias that keeps `softplus`'s derivative alive so the weight
        // moves on training step 1 anyway (see `VETO_INIT_BIAS`).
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
            "bypass runs no temporal path, so there is nothing to splice start latents into"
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
                // The bootstrap: `k` learnable `d_model` vectors opening the sequence, below
                // `in_proj` (see [`IoArConfig::start_latents`]). burn-stack's layer stack owns
                // their embedding param and their placement; midi-gen only carries the cursor.
                .with_class_latents(vec![ClassLatent::Start; self.start_latents])
                // Optional per-layer SwiGLU sub-block (see [`IoArConfig::mlp_dim`]).
                // Unrounded: nothing here has to match a reference checkpoint's shape.
                .with_mlp(self.mlp_dim.map(|d_ff| {
                    GatedMlpConfig::new(d_model, d_ff)
                        .with_multiple_of(1)
                        .with_has_proj_bias(self.mamba_block.has_proj_bias)
                }))
                // Plain additive skip, or Multi-Gate Residuals (see [`IoArConfig::residuals`]).
                .with_residuals(self.residuals.clone())
                // The knobs midi-gen does not use, off: each of the `n_layer` layers owns its
                // own weights and runs once, each keeps its residual, every layer
                // back-propagates, and no layer parameter is held once per application.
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
/// Every output-head loss and metric in [`regression`] (and in `crate::loss`) is written
/// against `[batch, sequence, *]` and is per-(batch, tick), so folding lanes into the batch is
/// exactly "score all 16 lanes with the same output heads" — no per-lane loop, and no output
/// head needs a change.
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

/// Flatten `[b, seq, lanes·width]` into one entry per lane tick (batch, tick, lane):
/// `[b·seq·lanes, width]`. Row-major, so lanes stay contiguous within a tick — the same
/// order the aligned grid is written in (`[t][ch][io]`), which is what makes
/// [`unflatten_lane_ticks`] the exact inverse.
fn flatten_lane_ticks(x: Tensor<3>, width: usize) -> Tensor<2> {
    let [b, seq, total] = x.dims();
    assert_eq!(0, total % width);
    x.reshape([b * seq * (total / width), width])
}

/// Inverse of [`flatten_lane_ticks`].
fn unflatten_lane_ticks(x: Tensor<2>, b: usize, seq: usize, lanes: usize) -> Tensor<3> {
    let [_lane_ticks, width] = x.dims();
    x.reshape([b, seq, lanes * width])
}

/// Compress each finger's **coordinate** columns through the shared alphabet `E` (identity
/// when `embed` is `None`): `[lane_ticks, fingers·width | tail] →
/// [lane_ticks, fingers·(1+d_f) | tail]`.
/// The per-finger note-gate column and the restrike/instrument/stack tail pass through
/// untouched.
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
    // shared alphabet: the same E embeds every finger of every lane — a melodic pitch
    // class + octave pair, a drum vocabulary slot, a Phase-B held key, or all-zeros before
    // the finger's first strike.
    let emb = embed.forward(finger_blocks.narrow(1, 1, coords));
    let finger_blocks =
        Tensor::cat(vec![rest_sentinel, emb], 1).reshape([lane_ticks, fingers * (1 + d_f)]);
    Tensor::cat(vec![finger_blocks, tail], 1)
}

/// Expand the factored per-lane output back to full io logits through the shared finger
/// output map (identity when `d_f` is `None`): per finger `[note gate | query(d_f)] →
/// [note gate | coords]` with `logits[f, c] = q_f · E'_c (+ b_c)`.
///
/// `output_map` is the shared map itself — its own `Linear`, or the transposed embedding under
/// [`IoArConfig::tie_finger_alphabet`] — applied to every finger of every lane at once.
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
    /// The shared finger alphabet's width, `None` under the dense layout.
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

    /// The shared finger output map applied to `[lane_ticks·fingers, d_f]` queries: its own
    /// weights, or `E`'s transposed under [`IoArConfig::tie_finger_alphabet`]. `bias = false`
    /// drops the per-coordinate bias — the temporal path adds it once and the rim copy's delta
    /// is additive on top.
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

    /// The shared lane output map applied to `[lane_ticks, d_q]` queries: its own weights, or
    /// `lane_in`'s transposed under [`IoArConfig::tie_lane_alphabet`]. Identity under the
    /// dense layout.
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
    /// [`IoArConfig::lane_address_rank`]: their own, or each lane's address transposed under
    /// [`IoArConfig::tie_rims`]. `None` under the dense rim.
    fn lane_read_maps(&self) -> Option<Tensor<3>> {
        match (&self.lane_addr_out, &self.lane_addr_in) {
            (Some(m), _) => Some(m.val()),
            (None, Some(n)) => Some(n.val().swap_dims(1, 2)),
            (None, None) => None,
        }
    }

    /// The state **read** for one flattened `[b·seq, d_model]` batch, returning one query
    /// per lane tick (batch, tick, lane): `[b·seq·LANES, d_q]`.
    ///
    /// Dense: `early_out_proj` emits all 16 queries at once (its per-lane columns ARE lane
    /// identity). Factored: it emits the shared `r`-wide read and each lane's own map picks
    /// its part out of it (see [`IoArConfig::lane_address_rank`]).
    fn state_queries(&self, x: Tensor<3>) -> Tensor<2> {
        let [b, seq, d_model] = x.dims();
        let x2 = x.reshape([b * seq, d_model]);
        let read = match (&self.early_out_proj, &self.early_out_tied) {
            (Some(lin), _) => lin.forward(x2),
            (None, Some(tied)) => {
                // the tie's owner is `in_proj`; its clock rows are input-only, so only the
                // lane rows have an output counterpart.
                let w = self.in_proj.weight.val().narrow(0, 0, self.rim_in_width);
                tied.forward(x2, w, true)
            }
            (None, None) => unreachable!("the state read is either its own map or tied"),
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

    /// One lane's io width.
    fn io_dim(&self) -> usize {
        self.fingers * self.finger_width
            + self.fingers
            + self.instrument_group_bins
            + self.instrument_member_bins
            + self.stack_bins
            + self.acting_bins
            + self.change_bins
    }

    /// Broadcast a per-slot vector `[lane_ticks, rim_gate_slots]` (a rim gate, or the rim copy
    /// scale `β`) to the full io width: each
    /// finger's scalar over its key block **and** its restrike bit, then one scalar over
    /// **both** instrument axes (group and member name one event, so they share a rim gate), one
    /// over the stack bit, one over the `acting` column and one over the `change` one-hot —
    /// the io layout order.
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

    /// The io-column mask of the slot the scheduler **named**, read straight off a raw io:
    /// that lane's `acting` column times its `change` one-hot, scattered to the columns the
    /// named slot owns. `[lane_ticks, io] → [lane_ticks, io]`, all zeros on every lane that
    /// is not acting.
    ///
    /// Slot `Instrument` owns the group **and** member segments (they name one event); slot
    /// `Finger(f)` owns finger `f`'s key block **and** its restrike bit. The scheduler tail
    /// itself — stack, `acting`, `change` — owns nothing: conditioning the scheduler on its own
    /// draw is circular, and the stack bit is a property of the global tick rather than of the
    /// slot.
    fn named_mask(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let [lane_ticks, _] = io_flat.dims();
        let f = self.fingers;
        let (groups, members) = (self.instrument_group_bins, self.instrument_member_bins);
        let change_at = self.io_dim() - self.change_bins;
        let acting_at = change_at - self.acting_bins;
        // `acting` is one column; `change` is `[instrument | finger 0 .. finger F-1]`.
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

    /// The **rectified veto** scattered to full io width (see [`IoArConfig::silence_veto`]),
    /// ready to be SUBTRACTED from the logits: `softplus(veto_proj(q))`'s `2·fingers + stack`
    /// slots land on each finger's note-gate column, each finger's restrike bit and the stack
    /// bit; **every other column is exactly zero** — the softmax segments (pitch class, octave,
    /// drum key, group, member) are shift-invariant, so a slot there would be a no-op carrying
    /// parameters.
    ///
    /// `None` when the veto is disabled. `q` is `[lane_ticks, d_q]`, the same per-lane query the
    /// chained heads condition on.
    fn veto(&self, q: &Tensor<2>) -> Option<Tensor<2>> {
        let proj = self.veto_proj.as_ref()?;
        let [lane_ticks, _] = q.dims();
        let (f, device) = (self.fingers, q.device());
        // `beta = 1` — the plain softplus, whose derivative is `sigmoid`.
        let v = burn::tensor::activation::softplus(proj.forward(q.clone()), 1.0);
        assert_eq!([lane_ticks, 2 * f + self.stack_bins], v.dims());
        let zeros = |w: usize| Tensor::<2>::zeros([lane_ticks, w], &device).cast(v.dtype());
        // each finger's block is `[note gate | pitch class | octave | drum key]`: the veto takes
        // column 0 and nothing else.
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
        // `acting` and `change` are the scheduler, not a silence decision: `acting` is one
        // column of a categorical read ACROSS the lanes (a per-lane push-down is a genuine
        // re-weighting there, not a veto), and `change` is a shift-invariant softmax. Both
        // stay exactly zero, like the other softmax segments.
        let tail = zeros(self.acting_bins + self.change_bins);
        Some(Tensor::cat(
            vec![note_on, restrike, instr, stack, tail],
            1,
        ))
    }

    /// The **rim copy** logits: the input io tick reinterpreted as "predict this
    /// same tick again", scaled by the learnable per-slot `β`. See [`logit_view`].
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

    /// Slice the **pitch-class** one-hots out of the note-on segment of a raw io:
    /// `[lane_ticks, io] → [lane_ticks, fingers, pc]`. The first factor of the chained key
    /// head, and what [`ChainCond::gather`] selects the octave correction with.
    fn pc_selector(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let [lane_ticks, _] = io_flat.dims();
        io_flat
            .narrow(1, 0, self.fingers * self.finger_width)
            .reshape([lane_ticks * self.fingers, self.finger_width])
            .narrow(1, 1, self.key_pc_bins)
            .reshape([lane_ticks, self.fingers * self.key_pc_bins])
    }

    /// Slice the instrument **group** one-hot out of a raw io: `[lane_ticks, io] →
    /// [lane_ticks, groups]`. The first factor of the chained instrument head.
    fn group_selector(&self, io_flat: Tensor<2>) -> Tensor<2> {
        let off = self.fingers * self.finger_width + self.fingers;
        io_flat.narrow(1, off, self.instrument_group_bins)
    }

    /// Add the chained corrections to the logits of each lane tick, selecting each second
    /// factor's correction with the **given** first-factor one-hots.
    ///
    /// Callers supply the selection from whichever side they have: the loss and every
    /// metric pass the **target** tick, generation passes what it just **sampled**. For
    /// joint correctness the two agree exactly — when the first factor's argmax is right
    /// both conditionings are the same table row, and when it is wrong the tick is already
    /// scored incorrect — so the training path never needs a second pass.
    ///
    /// `sel_io` is a raw 0/1 io (`[lane_ticks, io]`); `code` the conditioning basis from
    /// [`Self::cond_code`]. Lane ticks whose selector is all-zero (a resting finger, or the
    /// no-instrument group's absent member) get a zero correction, which is exactly right:
    /// there is nothing to condition on and their loss is masked anyway.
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
            // The correction is temporal CONTENT, so it rides `g_tmp`: where the rim hands
            // the tick to the rim copy the correction switches off with it, and the rim
            // copy still predicts each hold exactly, whatever the interaction learns.
            d_oct = d_oct * g.clone().narrow(1, 0, f).reshape([lane_ticks, f, 1]);
        }
        let d_oct = d_oct.reshape([lane_ticks * f, oct]);
        // scatter back into each finger's octave sub-segment, leaving note gate / pitch class /
        // drum key untouched.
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
        // everything after the member segment: stack | acting | change. Sized from what is
        // LEFT rather than named, so a new tail segment cannot be silently dropped here.
        let post = tail.narrow(1, f + groups + members, tail_len - f - groups - members);
        let y = Tensor::cat(vec![note_on, pre, member, post], 1);

        // ---- the named slot | (acting, change) ----
        // One io-wide delta masked to the slot the scheduler named. The rim gate has already
        // been applied to it (see `ChainInputs::named`), so this is a pure add.
        match &chain.named {
            Some(d) => y + d.clone() * self.named_mask(sel_io_named),
            None => y,
        }
    }

    /// Finish the logits: add the octave and member corrections chosen by `selector_io`'s
    /// first factors. See `Self::apply_chain_cond` for why passing the **target** tick here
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
            flatten_lane_ticks(logits, io_dim),
            flatten_lane_ticks(selector_io, io_dim),
            chain,
        );
        unflatten_lane_ticks(y, b, seq, LANES)
    }

    /// The chained corrections for **every** possible first-factor outcome, for a single
    /// tick — what the host-side sampler reads after drawing a pitch class / group.
    ///
    /// `lane_ticks` is `batch · lanes` for the tick being decoded. Returns
    /// `(octave [lane_ticks, fingers, pc, octave], member [lane_ticks, groups, members])`, both
    /// already scaled by the temporal rim gate. Materializing the whole table is what keeps
    /// generation at ONE device sync per tick: at 16 lanes that is ~17k + 2.3k floats, so the
    /// two-stage draw costs a slice lookup rather than a second forward.
    ///
    /// Every [`ChainInputs`] field can legitimately be `None` — a bias-only chained head under
    /// `Some(0)`, with the rim copy off — which is why the lane-tick count is passed in rather
    /// than recovered from whichever tensor happens to be present.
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
        // The named-slot delta needs no table: the correction for slot `s` lives in slot `s`'s
        // own columns, so this one io-wide vector already carries every outcome and the host reads
        // the columns of whichever slot it drew. The rim gate already scaled it (see
        // `ChainInputs::named`).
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

    /// The full output rim for one flattened batch of lane-ticks.
    ///
    /// `x` is the last Mamba layer's (normed) output `[b, seq, d_model]`; `io_flat` the RAW
    /// input io `[b·seq·lanes, io]`. Returns the io logits `[b, seq, lanes·io]`, the
    /// [`ChainInputs`] the chained heads need once their first factors are known, and the
    /// diagnostic `[2]` rim-gate means (`[mean g_tmp, mean g_rim_copy]`, inner backend, over the
    /// pre-broadcast slot scalars) when the rim is on.
    ///
    /// The logits are **unconditioned**: the octave and member segments still need
    /// [`Self::condition_logits`], because their correction depends on an outcome this
    /// forward does not have (the target during training, a draw during generation).
    ///
    /// **That correction is not a small one, and the returned segments are not a usable
    /// prediction on their own.** It is tempting to read them as "the answer, plus a tweak" —
    /// they are the chain's FIRST factor, and the second factor is *entirely* in the
    /// correction. The register decision in particular lives there: measured on HAR-034, an
    /// octave argmax taken off this raw segment scores **53%** where the conditioned decode
    /// scores **100%**, because the raw segment carries only the octave *marginal* and the
    /// true octave sits a median **13.8 logits** behind the max until the correction lands.
    /// The static tables (`octave_cond.bias`, ~0.13) look negligible next to that, but the
    /// dynamic term is `code(q) · U` and scales with `‖q‖` — do not size it from the
    /// parameters alone. Any consumer that decodes, scores, or dumps these logits must apply
    /// [`Self::condition_logits`] (or ship [`Self::cond_tables`] alongside them, as
    /// `--lane-diag` does) or it is measuring a marginal, silently and plausibly.
    ///
    /// The same holds one level up for the scheduler → content chain
    /// ([`IoArConfig::named_cond`]): these segments answer "what will this slot's value be",
    /// marginalized over which slot the scheduler picks, and the correction that answers "given
    /// this slot is the one that changes" is a separate [`ChainInputs`] term.
    fn output_logits(
        &self,
        x: Tensor<3>,
        p_flat: Tensor<2>,
        io_flat: Tensor<2>,
    ) -> (Tensor<3>, ChainInputs, Option<Tensor<1>>) {
        let [b, seq, _d_model] = x.dims();
        let io_dim = self.io_dim();
        let slots = self.fingers + 4;

        // temporal content: per-lane query → shared lane map → shared finger expansion. The
        // pre-`lane_out` query is also the context the chained heads condition on, and (under
        // `rim_gate_from_query`) what the rim gates read.
        let (mut y, chain_code, q_lane) = if self.bypass {
            // Diagnostic: no temporal content at all, the memoryless rim is the model.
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
                // One projection shared across the 16 lanes, read off each lane's own query:
                // `[lane_ticks, 2·slots]`, first half temporal, second the rim copy.
                let q = q_lane
                    .clone()
                    .expect("rim_gate_from_query reads the rim gates off the temporal query");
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
                // Per-lane columns off the shared state; halves: `[b, seq, 2, lanes, slots]`.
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

        // The named-slot correction (see `IoArConfig::named_cond`), scaled by the rim gate
        // `g_tmp` with the rest of the temporal content so the rim copy still predicts each
        // hold exactly. It is NOT added here: the selector that picks its slot is an outcome this
        // forward does not have, so it rides
        // `ChainInputs` to `condition_logits` / `cond_tables` exactly as the other two chains do.
        // The bias is dropped in the expansion — the base logits already carry it once, and this
        // is a delta on top.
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
        // The rectified veto, OUTSIDE both rim gates: this is the only term that can oppose a
        // wide-open `g_rim_copy`. It touches sigmoid columns only, and `condition_logits` touches
        // the octave and member segments only, so the two are disjoint and their order is
        // immaterial. Inert under `bypass`, which runs no temporal query at all.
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

    /// The **pre-song io**, `[batch, ticks, LANES · io_dim]`: the canonical empty tick —
    /// every finger resting, the no-instrument group, no restrike — with the stack bit set
    /// iff the data carries the opening lead-in (grid tick 0 then opens a `LANES`-wide musical
    /// step, so "more ticks follow" is `1`).
    ///
    /// The rim is a function of *the previous tick*, and at a primed position there is no
    /// previous tick — so it reads this. It is a constant, never a grid tick and never a
    /// target: it costs no tick, is never scored, and only tells the rim copy "hold
    /// the silence", which is right for every lane the opening has not reached yet.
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
        // `none` = instrument group 0 with an all-zero member segment, as the io writer
        // spells it (there is no member to name).
        lane_io[self.fingers * self.finger_width + self.fingers] = 1.0;
        // The pre-song io acts on no lane and names no change, so `acting` stays 0 and the
        // `change` segment all-zero — exactly what the io writer emits for a lane that is
        // not the one moving.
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

    /// The rim's lane ticks, one per (batch, tick, lane): `p_flat` the factored embedding (what the
    /// memoryless rim paths read) and `io_flat` the RAW io (what the rim copy and the
    /// chain's selectors read).
    fn rim_lane_ticks(&self, io: Tensor<3>) -> (Tensor<2>, Tensor<2>) {
        let [_b, _seq, width] = io.dims();
        let io_dim = self.io_dim();
        assert_eq!(LANES * io_dim, width, "the AR reads all 16 lanes per tick");
        san(&io);
        let io_flat = flatten_lane_ticks(io, io_dim);
        let p_flat = self.embed_fingers(io_flat.clone());
        (p_flat, io_flat)
    }

    /// Shared input rim: raw io → the shared finger alphabet → the shared per-lane embedding
    /// → the model width. Returns `(in_proj input [b, seq, d_model], p_flat, io_flat)`.
    ///
    /// `io` is the rim's sequence, whose leading `primed` ticks are the pre-song io
    /// ([`Self::pre_song_io`]) that belongs to the class latents. Those latents enter the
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
        let (p_flat, io_flat) = self.rim_lane_ticks(io);
        let u = match &self.lane_in {
            Some(lin) => lin.forward(p_flat.clone()),
            None => p_flat.clone(),
        };
        // Dense: the 16 lane codes side by side, `in_proj`'s per-lane columns doing the
        // addressing. Factored: each lane addresses the shared bottleneck and the addresses
        // sum, `in_proj` writing that one vector into the state.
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
        (self.in_proj.forward(x), p_flat, io_flat)
    }
}

/// Reinterpret a hard 0/1 io tick as the logits that would **re-emit it**.
///
/// The io and the logits of a lane tick have the same layout, but two segments read inverted:
/// - per finger, column 0 is the **rest sentinel** in io (`1` = resting) and the **note gate**
///   in the logits, so it maps `x ↦ 1 − 2x` (rest → −1, active → +1);
/// - every categorical segment — the finger's pitch class, octave and drum key, the
///   instrument's group and member, and the `change` one-hot — feeds a *softmax*, which is
///   shift-invariant, so a one-hot passes through unchanged (`x ↦ x`);
/// - stack and `acting` are single centered columns, so they map `x ↦ 2x − 1`. The
///   `acting` columns of the 16 lanes are one categorical, not 16 softmaxes. So a shift of
///   one lane changes the distribution;
/// - **restrike is conditional**: the bits are per-musical-step, cleared whenever a new
///   musical step opens. So the rim copy predicts them only while the musical step
///   continues — `x ↦ 2·stack·x − 1`. The factor is the lane tick's own stack bit, which
///   says exactly whether the tick being predicted still belongs to this musical step, so
///   the map stays a fixed, parameter-free function of the input io.
///
/// Three places write a restrike bit, and they must agree on its life: this map, the grid
/// ([`LaneTickOverlay::waiting`](crate::song::note_sequence::LaneTickOverlay::waiting)) and
/// generation (`pin_schedule_columns`). Each one ends the pulse exactly at the boundary of the
/// musical step. A round-trip test holds this:
/// `the_rollout_feedback_reproduces_the_aligned_grid_tick_for_tick` (`integration`). It
/// feeds the real grid through the cleaner, the freeze and the overlay. Then it compares the
/// result with the grid, lane tick by lane tick.
///
/// Scaled by `β` this is the rim copy, which predicts each hold exactly, so the temporal path
/// never has to learn identity. Pure elementwise arithmetic on the input — no parameters.
///
/// The chained corrections never touch it: they are temporal content that the rim gate `g_tmp`
/// scales (see
/// `IoAr::apply_chain_cond`), so no interaction the octave or member head learns can
/// erode the rim copy.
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
    // group and member are adjacent softmax segments and both pass through, so the two are
    // handled as one slice.
    let instrument = parts.pop().unwrap();
    // Restrike bits accumulate across a musical step and reset when the next one opens, so
    // "repeat this lane tick" means repeating them only while `stack` says the musical step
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
    // rest sentinel → note-gate logit sign; the key coordinates pass through (each is a
    // softmax, which is shift-invariant).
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
    /// How many **start latents** open the sequence (see [`IoArConfig::start_latents`]).
    pub fn start_latents(&self) -> usize {
        self.layers.class_latents.len()
    }

    /// How many extra **leading** predictions the next call on `cursors` yields from the
    /// start latents: `1` while the cursor still sits at the sequence start (they have not
    /// been emitted yet), `0` for every later call.
    ///
    /// The single source of truth for the offset the whole pipeline shifts by: `forward`
    /// pairs that prediction with the pre-song io, the trainer slices one more target
    /// tick for it, and generation reads it out of [`Self::prime`] instead.
    pub fn primed_predictions(&self, cursors: &ClassCursors) -> usize {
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
    /// [`Self::primed_predictions`], which is also how many extra leading predictions come back.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` — the input ticks
    ///   - clock `[batch_size, sequence, 2K]` (optional) — one per input tick
    ///   - Output.0 logits `[batch_size, sequence + primed, 16 · io_dim]` — the NEXT tick per
    ///     position, the leading `primed` of them predicting the FIRST input tick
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
        // The rim runs one tick ahead of the temporal path when the start latents fire: its
        // extra leading tick is the pre-song io the primed prediction is arbitrated against.
        let io = if primed > 0 {
            let pre_song = self.pre_song_io(b, primed, &io.device(), io.dtype());
            Tensor::cat(vec![pre_song, io], 1)
        } else {
            io
        };
        let (x, p_flat, io_flat) = self.input_rim(io, &clock, primed);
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
                self.scan_options.clone(),
                Some(cursors),
                // No padding mask: the tail fill of a window already has zero weight in the
                // loss, and nothing reads the state after a song's last tick.
                None,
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
            // and chunked paths predict tick 0 from the same output — and every tick's own.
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

    /// **Emit the start latents alone** — no io tick at all — and read the logits they
    /// predict: the seedless bootstrap, and the recurrent twin of the leading prediction
    /// [`Self::forward_with_caches`] returns.
    ///
    /// `prime` then `step` runs exactly the sequence a bare `step` would (burn-stack's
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
        caches: Vec<Mamba3Cache>,
        cursors: &mut ClassCursors,
    ) -> (Option<(Tensor<2>, ChainInputs)>, Vec<Mamba3Cache>) {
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
        // No previous tick exists yet, so the rim reads the pre-song io.
        let pre_song = self.pre_song_io(batch, 1, &x.device(), x.dtype());
        let (p_flat, io_flat) = self.rim_lane_ticks(pre_song);
        let (y, chain, _rim_gate_means) = self.output_logits(x, p_flat, io_flat);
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

    /// **Teacher-forced next-tick prediction** over one window, with all the output heads.
    ///
    /// The window is both the input and the target: input ticks `0..T-1` predict target
    /// ticks `1..T`. The clock is **output-aligned** — input tick `i` is paired with
    /// `clock[i+1]`, the position of the tick being *predicted* — so the model is told where
    /// its answer sits instead of having to re-derive it by accumulation (generation feeds
    /// the same alignment).
    ///
    /// **The start latents add one target at the front.** On the call that splices them
    /// ([`Self::primed_predictions`] — a song's first window) tick `0` is a target too, predicted
    /// from the latents rather than from a tick, so the target range opens at `0` instead of
    /// `1`. The primed prediction rides no clock: the start latents enter below `in_proj`, and
    /// its position is `0` by construction.
    ///
    /// The 16 lanes are scored by folding the lane axis into the batch axis
    /// ([`fold_lanes`]), so every output head sees a plain `[batch, sequence, io_dim]` stream.
    ///
    /// # Shapes
    ///   - io `[batch_size, sequence, 16 · io_dim]` (`sequence > 1`)
    ///   - clock `[batch_size, sequence, 2K]` (optional)
    ///   - valid_mask / loss_weight / frontier_mask `[batch_size, sequence - 1 + primed, 16]`
    ///     (optional; `frontier_mask` is metric-only and rides the inner backend)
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
        // one target per prediction: the `n` tick outputs, plus the primed one when the
        // latents fire — then the window's opening tick is supervised too.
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
                    "{name} carries one entry per TARGET tick, and the start latents add one \
                     (see IoAr::primed_predictions)"
                );
            }
        }

        let (logits, caches, chain, rim_gate_means) =
            self.forward_with_caches(inputs, clock, caches, cursors);
        assert_eq!(n + primed, logits.dims()[1]);
        // Finish the chained heads against the TARGET tick. Exact for both jobs: the loss
        // wants `P(octave | true pitch class)` by definition, and for argmax correctness the
        // target and predicted conditionings coincide whenever the first factor is right —
        // and when it is wrong the tick is already counted incorrect.
        let logits = self.condition_logits(logits, targets.clone(), &chain);
        let io_dim = self.io_dim();
        // Which folded batch rows are the drum lane. `fold_lanes` lays rows out as
        // `batch · LANES + lane`, so it is every 16th row. A loss-side constant, built plain
        // on the device under the logits' (the Code rules of CLAUDE.md), so it
        // costs the tracked loss no graph step.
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
