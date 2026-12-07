use super::*;

/// A toy io layout: 2 fingers, each `[note gate | 3 pitch classes | 2 octaves | 2 drum keys]`
/// ⇒ a block of 8 and a 6-key melodic space; 3 instrument groups × 2 members; 1 stack bit
/// ⇒ `io_dim = 2·8 + 2 + 3 + 2 + 1 = 24`. Small enough to hand-derive every expected value.
fn tiny_io() -> IoConfig {
    IoConfig::new()
        .with_note_on_bins(7) // rest + the 6 keys the pc × octave grid addresses
        .with_note_on_fingers(2)
        .with_key_pc_bins(3)
        .with_key_octave_bins(2)
        .with_drum_key_bins(2)
        .with_instrument_group_bins(3)
        .with_instrument_member_bins(2)
}

/// The smallest valid Mamba-3 block (Complex2D, one head of width 1).
fn tiny_mamba3(d_model: usize) -> Mamba3Config {
    Mamba3Config::new(d_model)
        .with_state_rank(2)
        .with_expand(1)
        .with_per_head_dim(1)
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rotation_fraction(1.0)
        .with_rotation(RotationKind::Complex2D)
}

/// The toy model. **No start latents** by default: they add one leading prediction (see
/// [`IoAr::primed_predictions`]) which would shift every hand-derived count below; the tests
/// that are about the bootstrap opt back in with `with_start_latents`.
///
/// A chunk length of 2, so a few ticks already cross chunk boundaries and the scan's padding:
/// 3 ticks are 2 chunks (one padded position), 3 start latents and 3 ticks are 3 chunks.
fn tiny_config(io: &IoConfig) -> IoArConfig {
    IoArConfig::new(1, tiny_mamba3(2))
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(2)),
        )
        .with_io_layout(io)
        .with_start_latents(0)
}

/// The sharing knobs, off and **fully on**, over one base config: both alphabets tied, the
/// state rim tied, the rim gates read off each lane's query, and the per-lane rim blocks factored
/// through a shared address bottleneck. Every path (`forward` / `step` / `prime`) must agree
/// under both, so the parity contracts are checked against each.
///
/// The base config must carry a finger alphabet and equal lane dims — the ties are on those.
/// `lane_address_rank` is `1` because the toy `d_model` is `2` and the rank must compress it.
fn sharing_variants(cfg: IoArConfig) -> Vec<(&'static str, IoArConfig)> {
    vec![
        ("untied", cfg.clone()),
        (
            "fully tied",
            cfg.with_tie_finger_alphabet(true)
                .with_tie_lane_alphabet(true)
                .with_tie_rims(true)
                .with_rim_gate_from_query(true)
                .with_lane_address_rank(Some(1)),
        ),
    ]
}

/// Cursors at the start of a `ticks`-long sequence — where the start latents are still due.
fn cursors_at_start(ticks: usize) -> ClassCursors {
    ClassCursors::new(ticks)
}

/// Fresh caches from the model's layer stack (one zero cache per layer).
fn caches(model: &IoAr, batch: usize, device: &Device) -> Vec<Mamba3Cache> {
    model.layers.zero_caches(batch, device)
}

/// The VALID io of one lane tick: per finger a class in `0..note_on_bins` (`0` = the rest
/// sentinel, else key `class − 1`), the per-finger restrike bits, the instrument group/member
/// one-hots and the stack bit — the exact layout `SingleTickNotes::write_io` produces.
///
/// `drum_lane` picks the key encoding, exactly as the io writer does: a melodic lane names
/// a pitch class + octave, the drum lane one flat vocabulary slot (wrapped into the toy
/// vocabulary's width). Feeding a melodic io to lane 9 would be an io state the writer
/// cannot produce — a sounding finger naming no drum slot — and the drum-key output head would
/// then be
/// scored against an all-zero target.
fn lane_tick_io(
    io: &IoConfig,
    drum_lane: bool,
    fingers: &[usize],
    restrike: &[f32],
    group: usize,
    member: Option<usize>,
    stack: f32,
) -> Vec<f32> {
    let width = io.note_on_finger_width();
    let mut lane_io = vec![0.0; io.io_dim()];
    for (f, &class) in fingers.iter().enumerate() {
        let block = f * width;
        match (class, drum_lane) {
            (0, _) => lane_io[block] = 1.0, // rest sentinel
            (class, true) => {
                lane_io[block + io.drum_key_offset() + (class - 1) % io.drum_key_bins] = 1.0;
            }
            (class, false) => {
                let key = class - 1;
                lane_io[block + io.key_pc_offset() + key % io.key_pc_bins] = 1.0;
                lane_io[block + io.key_octave_offset() + key / io.key_pc_bins] = 1.0;
            }
        }
    }
    let mut at = io.note_on_width();
    lane_io[at..at + io.note_on_fingers].copy_from_slice(restrike);
    at += io.note_on_fingers;
    lane_io[at + group] = 1.0;
    at += io.instrument_group_bins;
    // no-instrument leaves the member segment all-zero, as the io writer does.
    if let Some(member) = member {
        lane_io[at + member] = 1.0;
    }
    at += io.instrument_member_bins;
    lane_io[at] = stack;
    lane_io
}

/// Stack equal-width vectors (the io of lane ticks, or queries) into one `[n, width]` tensor.
fn stack_2d(vectors: Vec<Vec<f32>>, width: usize, device: &Device) -> Tensor<2> {
    let n = vectors.len();
    let flat: Vec<f32> = vectors.into_iter().flatten().collect();
    Tensor::<2>::from_data(burn::tensor::TensorData::new(flat, [n, width]), device)
}

fn all_finite(t: &Tensor<3>) -> bool {
    t.clone().into_data().iter::<f32>().all(|v| v.is_finite())
}

#[test]
fn logit_view_flips_the_rest_sentinel_and_centers_the_sigmoid_bits() {
    let device = Device::default();
    let io = tiny_io();
    // finger 0 rests, finger 1 holds key class 2 (= key 1 ⇒ pitch class 1, octave 0);
    // restrike [0, 1]; instrument group 1 member 0; stack 1.
    let lane_io = lane_tick_io(&io, false, &[0, 2], &[0.0, 1.0], 1, Some(0), 1.0);
    let view = logit_view(
        stack_2d(vec![lane_io], io.io_dim(), &device),
        io.note_on_fingers,
        io.note_on_finger_width(),
        io.stack_width(),
        io.acting_width(),
        io.change_bins(),
    );
    let v: Vec<f32> = view.into_data().iter::<f32>().collect();
    // finger 0: rest sentinel 1 → note gate −1; its coordinate columns stay 0.
    assert_eq!(-1.0, v[0]);
    assert_eq!(&[0.0; 7], &v[1..8]);
    // finger 1: not resting → note gate +1. Pitch class and octave feed softmaxes, so their
    // one-hots pass through unchanged. The unused drum columns stay 0.
    assert_eq!(1.0, v[8]);
    assert_eq!(&[0.0, 1.0, 0.0], &v[9..12], "pitch class 1");
    assert_eq!(&[1.0, 0.0], &v[12..14], "octave 0");
    assert_eq!(
        &[0.0, 0.0],
        &v[14..16],
        "drum segment unused on a melodic lane"
    );
    // restrike bits are sigmoid logits: 0 → −1, 1 → +1.
    assert_eq!(&[-1.0, 1.0], &v[16..18]);
    // both instrument axes feed softmaxes, so their one-hots pass through unchanged.
    assert_eq!(&[0.0, 1.0, 0.0], &v[18..21], "group");
    assert_eq!(&[1.0, 0.0], &v[21..23], "member");
    // stack bit 1 → +1.
    assert_eq!(1.0, v[23]);
}

#[test]
fn the_rim_copy_decodes_back_to_its_own_input_tick() {
    // The whole point of the rim copy: scaled by β, the input tick's logit view decodes
    // (note-gate σ-threshold + key argmax + instrument argmax) to exactly that tick again — so a
    // hold is right with no temporal contribution at all.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_rim_copy(true);
    let model = cfg.init(&device);

    let lane_ticks = vec![
        lane_tick_io(&io, false, &[0, 0], &[0.0, 0.0], 0, None, 0.0), // fully silent
        lane_tick_io(&io, false, &[3, 1], &[1.0, 0.0], 2, Some(1), 1.0), // both sounding
        lane_tick_io(&io, false, &[0, 4], &[0.0, 1.0], 1, Some(0), 0.0), // one finger resting
    ];
    let x = stack_2d(lane_ticks, io.io_dim(), &device);
    let rim_copy = model.rim_copy(x.clone());

    let logits = rim_copy.clone().unsqueeze_dim::<3>(0);
    let targets = x.unsqueeze_dim::<3>(0);
    let [on_l, _re_l, g_l, m_l, _st_l, _ac_l, _ch_l] = io.split(logits);
    let [on_t, _re_t, g_t, m_t, _st_t, _ac_t, _ch_t] = io.split(targets);
    let layout = crate::loss::note_gate_key::KeyLayout {
        fingers: io.note_on_fingers,
        pc_bins: io.key_pc_bins,
        octave_bins: io.key_octave_bins,
        drum_bins: io.drum_key_bins,
    };
    let fingers_ok = crate::loss::note_gate_key::all_correct_per_tick(on_l, on_t, layout, None);
    let group_ok = crate::loss::categorical::correct_per_tick(g_l, g_t.clone());
    let member_ok = crate::loss::categorical::correct_per_tick(m_l, m_t);
    // a `none` group names no member, so it is correct on the group alone.
    let has_member = (g_t.narrow(2, 0, 1).neg() + 1.).reshape([1, 3]);
    let instr_ok = group_ok * (member_ok * has_member.clone() + (has_member.neg() + 1.));
    let ok: Vec<f32> = (fingers_ok * instr_ok).into_data().iter::<f32>().collect();
    assert_eq!(
        vec![1.0, 1.0, 1.0],
        ok,
        "the rim copy must re-emit its input tick"
    );
}

#[test]
fn fold_lanes_keeps_each_lane_contiguous() {
    let device = Device::default();
    // [1, 2 ticks, 3 lanes · 2 wide]; lane-major within a tick (the aligned-grid order).
    let x = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(
            vec![
                10., 11., 20., 21., 30., 31., // tick 0: lanes 1,2,3
                12., 13., 22., 23., 32., 33., // tick 1
            ],
            [1, 2, 6],
        ),
        &device,
    );
    let folded = fold_lanes(x, 2);
    assert_eq!([3, 2, 2], folded.dims());
    let v: Vec<f32> = folded.into_data().iter::<f32>().collect();
    // batch row `l` must hold lane `l`'s two ticks, in order.
    assert_eq!(
        vec![10., 11., 12., 13., 20., 21., 22., 23., 30., 31., 32., 33.],
        v
    );
}

#[test]
fn forward_emits_one_next_tick_per_input_tick_for_all_sixteen_lanes() {
    let device = Device::default();
    let io = tiny_io();
    // the conditioning rank and the finger alphabet are pure model knobs — every setting
    // must produce the same shapes, since the io is byte-identical across them.
    for (cond_rank, finger_factor) in [(Some(0), None), (Some(2), Some(4)), (None, Some(2))] {
        let cfg = tiny_config(&io)
            .with_octave_cond_rank(cond_rank)
            .with_member_cond_rank(cond_rank)
            .with_finger_factor_dim(finger_factor)
            .with_lane_factor_dim(Some(3))
            .with_lane_out_dim(Some(3));
        let model = cfg.init(&device);
        let seq = 4;
        let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
            .map(|i| {
                lane_tick_io(
                    &io,
                    i % LANES == crate::song::instruments::DRUM_LANE,
                    &[i % 7, (i + 2) % 7],
                    &[0.0, 1.0],
                    i % 3,
                    Some(i % 2),
                    (i % 2) as f32,
                )
            })
            .collect();
        let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);
        let (y, _caches, _chain, rim_gate_means) = model.forward_with_caches(
            x,
            None,
            caches(&model, 1, &device),
            &mut cursors_at_start(seq),
        );
        assert_eq!([1, seq, LANES * io.io_dim()], y.dims());
        assert!(all_finite(&y));
        // the rim gates are on by default, so the diagnostic means come back in [0, 1].
        let g: Vec<f32> = rim_gate_means.unwrap().into_data().iter::<f32>().collect();
        assert_eq!(2, g.len());
        assert!(g.iter().all(|v| (0.0..=1.0).contains(v)), "{g:?}");
    }
}

#[test]
fn step_matches_the_chunked_forward_tick_by_tick() {
    // The recurrent path (generation) and the chunked path (training) must be the same
    // function — a wiring regression in either shows up as a mismatch here. Checked with the
    // sharing knobs off AND fully on: a tie or the address factorization that resolved
    // differently between the two paths would surface right here.
    let device = Device::default();
    let io = tiny_io();
    let base = tiny_config(&io)
        .with_octave_cond_rank(Some(2))
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));
    for (name, cfg) in sharing_variants(base) {
        let model = cfg.init(&device);
        let seq = 3;
        let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
            .map(|i| {
                lane_tick_io(
                    &io,
                    i % LANES == crate::song::instruments::DRUM_LANE,
                    &[i % 7, (i + 1) % 7],
                    &[1.0, 0.0],
                    i % 3,
                    Some(i % 2),
                    0.0,
                )
            })
            .collect();
        let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

        let (chunked, _c, _chain, _g) = model.forward_with_caches(
            x.clone(),
            None,
            caches(&model, 1, &device),
            &mut cursors_at_start(seq),
        );

        let mut cache = caches(&model, 1, &device);
        let mut cursors = cursors_at_start(seq);
        for t in 0..seq {
            let tick = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let (y, c, _chain) = model.step(tick, None, cache, &mut cursors);
            cache = c;
            let want = chunked.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let diff = (y - want).abs().max().into_scalar::<f32>();
            assert!(
                diff < 1e-4,
                "{name}, tick {t}: step and forward disagree by {diff}"
            );
        }
    }
}

#[test]
fn the_mlp_knob_allocates_one_sub_block_per_layer_and_keeps_step_parity() {
    // `mlp_dim` adds burn-stack's SwiGLU sub-block to every layer. It is point-wise in the
    // sequence, so it cannot change what the chunked and recurrent paths compute relative to
    // each other — this pins both halves of that claim: the params really are allocated (at
    // the width configured, unrounded), and `step` still tracks `forward` with them in.
    let device = Device::default();
    let io = tiny_io();
    let d_ff = 3;
    let base = tiny_config(&io)
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));

    // the control: no knob, no sub-block.
    let plain = base.clone().init(&device);
    assert!(
        plain
            .layers
            .real_layers
            .iter()
            .all(|l| l.mlp.is_none() && l.norm2.is_none())
    );

    let cfg = base.with_mlp_dim(Some(d_ff));
    let model = cfg.init(&device);
    for layer in &model.layers.real_layers {
        let mlp = layer.mlp.as_ref().expect("mlp_dim was set");
        // `norm2` is the sub-block's pre-norm; burn-stack allocates it alongside the mlp.
        assert!(layer.norm2.is_some());
        assert_eq!(
            d_ff,
            mlp.hidden(),
            "multiple_of = 1 ⇒ the width configured is allocated"
        );
        let d_model = cfg.mamba_block.d_model;
        assert_eq!(
            [d_model, 2 * d_ff],
            mlp.fc1.weight.dims(),
            "fused value+gate up-projection"
        );
        assert_eq!([d_ff, d_model], mlp.fc2.weight.dims());
    }

    let seq = 3;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 7, (i + 1) % 7],
                &[1.0, 0.0],
                i % 3,
                Some(i % 2),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);
    let (chunked, _c, _chain, _g) = model.forward_with_caches(
        x.clone(),
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(seq),
    );
    let mut cache = caches(&model, 1, &device);
    let mut cursors = cursors_at_start(seq);
    for t in 0..seq {
        let tick = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let (y, c, _chain) = model.step(tick, None, cache, &mut cursors);
        cache = c;
        let want = chunked.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let diff = (y - want).abs().max().into_scalar::<f32>();
        assert!(diff < 1e-4, "tick {t}: step and forward disagree by {diff}");
    }
}

#[test]
fn prime_then_step_matches_the_chunked_forward_under_start_latents() {
    // The bootstrap's parity contract. `forward` splices the start latents into the chunk and
    // emits ONE extra leading prediction (the first tick's); the rollout gets that same
    // prediction out of `prime` and then steps. The two must agree tick for tick, or a sample
    // would open on a distribution training never scored.
    let device = Device::default();
    let io = tiny_io();
    let base = tiny_config(&io)
        .with_start_latents(3)
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));
    for (name, cfg) in sharing_variants(base) {
        let model = cfg.init(&device);
        let seq = 3;
        let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
            .map(|i| {
                lane_tick_io(
                    &io,
                    i % LANES == crate::song::instruments::DRUM_LANE,
                    &[i % 7, (i + 1) % 7],
                    &[1.0, 0.0],
                    i % 3,
                    Some(i % 2),
                    0.0,
                )
            })
            .collect();
        let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

        let mut chunk_cursors = cursors_at_start(seq);
        assert_eq!(1, model.primed_predictions(&chunk_cursors));
        let (chunked, _c, _chain, _g) = model.forward_with_caches(
            x.clone(),
            None,
            caches(&model, 1, &device),
            &mut chunk_cursors,
        );
        // one output per tick, plus the primed one; all the start latents are behind the
        // cursor now.
        assert_eq!([1, seq + 1, LANES * io.io_dim()], chunked.dims());
        assert_eq!(3 + seq, chunk_cursors.stack);
        assert_eq!(0, model.primed_predictions(&chunk_cursors));

        let mut cursors = cursors_at_start(seq);
        let (primed, mut cache) = model.prime(1, caches(&model, 1, &device), &mut cursors);
        let (primed, _chain) = primed.expect("start latents were still due");
        // `prime` consumed the latents and no user token, so the steps below resume in lockstep.
        assert_eq!(3, cursors.stack);
        let out_at = |t: usize| chunked.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let diff = (primed - out_at(0)).abs().max().into_scalar::<f32>();
        assert!(diff < 1e-4, "{name}: prime and forward disagree by {diff}");
        for t in 0..seq {
            let tick = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let (y, c, _chain) = model.step(tick, None, cache, &mut cursors);
            cache = c;
            let diff = (y - out_at(t + 1)).abs().max().into_scalar::<f32>();
            assert!(
                diff < 1e-4,
                "{name}, tick {t}: step and forward disagree by {diff}"
            );
        }
    }
}

#[test]
fn the_multi_gate_knob_replaces_the_additive_skip_and_keeps_every_path_in_parity() {
    // `residuals` swaps the stack's plain additive skip for burn-stack's Multi-Gate
    // Residuals. Two claims are pinned here. First, the modules really are allocated — one
    // per layer, `d_model`-wide queries, and the per-stream gate-bias RAMP, which is what
    // gives the streams their different depth timescales. Second — and the load-bearing half
    // — MGR is point-wise over `(batch, sequence)`: the streams evolve along *depth* only, so
    // it cannot change what the chunked and recurrent paths compute relative to each other,
    // start latents included. Those latents are spliced BETWEEN the levels MGR carries state
    // across, so this is exactly where a residual scheme could desynchronise the bootstrap.
    let device = Device::default();
    let io = tiny_io();
    let (n_layer, n_stream, latents) = (3, 3, 2);
    let (init_bias, init_bias_offset) = (-1.5, 0.75);
    let base = IoArConfig::new(n_layer, tiny_mamba3(2))
        .with_io_layout(&io)
        .with_start_latents(latents)
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));

    // the control: the default knob threads the additive skip and allocates nothing.
    assert!(matches!(
        base.clone().init(&device).layers.residuals,
        Residuals::Standard(_)
    ));

    // The bias is set directly rather than through `with_multi_gate_streams`: at 3 layers the
    // paper's depth formula has no carry budget to distribute and asserts (see the sibling
    // test, which checks the formula at a realistic depth).
    let cfg = base.with_residuals(ResidualsConfig::MultiGate {
        n_stream,
        init_bias,
        init_bias_offset,
        per_virtual_layer: true,
    });
    let model = cfg.clone().init(&device);
    let Residuals::MultiGate(mg) = &model.layers.residuals else {
        panic!("the knob asked for multi-gate residuals")
    };
    assert_eq!(n_stream, mg.n_stream);
    assert_eq!(
        n_layer,
        mg.layers.len(),
        "one MGR per layer (no virtual schedule ⇒ virtual depth = real depth)"
    );
    for r in &mg.layers {
        assert_eq!([cfg.mamba_block.d_model], r.w_beta.dims());
        assert_eq!([cfg.mamba_block.d_model], r.w_alpha.dims());
        let biases: Vec<f32> = r.b_beta.val().into_data().iter::<f32>().collect();
        assert_eq!(n_stream, biases.len());
        for (i, b) in biases.iter().enumerate() {
            let want = init_bias + i as f64 * init_bias_offset;
            assert!(
                (*b as f64 - want).abs() < 1e-5,
                "stream {i}: gate bias {b} is off the ramp's {want}"
            );
        }
    }

    // ---- forward / prime / step parity, tick for tick ----
    let seq = 3;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 7, (i + 1) % 7],
                &[1.0, 0.0],
                i % 3,
                Some(i % 2),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let mut chunk_cursors = cursors_at_start(seq);
    let (chunked, _c, _chain, _g) = model.forward_with_caches(
        x.clone(),
        None,
        caches(&model, 1, &device),
        &mut chunk_cursors,
    );
    assert_eq!([1, seq + 1, LANES * io.io_dim()], chunked.dims());
    assert_eq!(latents + seq, chunk_cursors.stack);

    let mut cursors = cursors_at_start(seq);
    let (primed, mut cache) = model.prime(1, caches(&model, 1, &device), &mut cursors);
    let (primed, _chain) = primed.expect("start latents were still due");
    assert_eq!(latents, cursors.stack);
    let out_at = |t: usize| chunked.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
    let diff = (primed - out_at(0)).abs().max().into_scalar::<f32>();
    assert!(diff < 1e-4, "prime and forward disagree by {diff}");
    for t in 0..seq {
        let tick = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let (y, c, _chain) = model.step(tick, None, cache, &mut cursors);
        cache = c;
        let diff = (y - out_at(t + 1)).abs().max().into_scalar::<f32>();
        assert!(diff < 1e-4, "tick {t}: step and forward disagree by {diff}");
    }
}

#[test]
fn with_multi_gate_streams_derives_the_carry_bias_from_the_stack_depth() {
    // The whole point of the helper: the paper's bias scales with the number of layers that
    // actually MIX, which is the stack minus the `n − 1` spent accumulating the streams —
    // computing it against `n_layer` itself would under-bias the gates. Hand-derived from
    // `−ln( √(L/21)·(e³+1) − n )`, at the production depth.
    let (n_layer, n_stream) = (12, 4);
    let cfg = IoArConfig::new(n_layer, tiny_mamba3(2)).with_multi_gate_streams(n_stream);
    let ResidualsConfig::MultiGate {
        n_stream: n,
        init_bias,
        init_bias_offset,
        per_virtual_layer,
    } = cfg.residuals
    else {
        panic!("the helper asks for multi-gate residuals")
    };
    assert_eq!(n_stream, n);
    assert!(per_virtual_layer);
    let mixing = (n_layer - (n_stream - 1)) as f64; // 9
    let want = -((mixing / 21.0).sqrt() * (3f64.exp() + 1.0) - n_stream as f64).ln();
    assert!(
        (init_bias - want).abs() < 1e-12,
        "{init_bias} is not the depth-adaptive carry bias {want}"
    );
    // The ramp spends the whole bias across the streams: the last one opens at `σ(0) = 0.5`.
    assert!((init_bias + (n_stream - 1) as f64 * init_bias_offset).abs() < 1e-12);
}

#[test]
fn priming_a_model_without_start_latents_yields_nothing() {
    // `start_latents = 0` is the pre-bootstrap control: there is nothing to emit, so a rollout
    // must fall back to being handed an opening tick, and `forward` predicts one target fewer.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io);
    let model = cfg.init(&device);
    let mut cursors = cursors_at_start(4);
    assert_eq!(0, model.primed_predictions(&cursors));
    let (primed, _caches) = model.prime(1, caches(&model, 1, &device), &mut cursors);
    assert!(primed.is_none());
    assert_eq!(0, cursors.stack, "nothing was emitted, so nothing advanced");
}

#[test]
fn forward_regression_scores_every_lane_and_backpropagates() {
    let device = Device::default().autodiff();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_octave_cond_rank(Some(2));
    let model = cfg.init(&device);
    let seq = 4;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 7, (i + 3) % 7],
                &[0.0, 0.0],
                i % 3,
                Some(i % 2),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let (out, _caches) = model.forward_regression(
        x,
        None,
        1.0,
        None,
        None,
        None,
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(seq),
        &io,
    );
    let loss = out.loss.clone().into_scalar::<f32>();
    assert!(loss.is_finite() && loss > 0.0, "loss {loss}");
    // every population is counted over `16 lanes × (seq - 1) target ticks`.
    let count = |t: Tensor<1>| t.into_scalar::<f32>();
    let active = count(out.joint.active_count);
    let silent = count(out.joint.silent_count);
    assert_eq!((LANES * (seq - 1)) as f32, active + silent);
    // the metrics must be plain (gradient-free work registers no graph step).
    assert!(
        !out.joint.active_acc.is_autodiff(),
        "a metric of an autodiff forward must be a plain copy"
    );

    let grads = out.loss.backward();
    let params = burn::optim::GradientsParams::from_grads(grads, &model);
    assert!(!params.is_empty(), "no parameter received a gradient");
}

#[test]
fn a_hold_only_window_is_already_correct_under_the_rim_copy() {
    // With `rim_copy` and the rim gates init-open, repeating one tick forever is predicted
    // correctly from training step 0 — the property the whole design leans on. The `changed`
    // population is empty except for window tick 0, so it reads vacuously.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_rim_copy(true)
        // The veto stays ON: at init it is a flat `softplus(-2) = 0.127` against a rim copy that
        // holds at `β = 12`, so it cannot flip a hold. The multiplicative silence gate it
        // replaced had to be switched off here — it scaled the rim copy itself.
        .with_silence_veto(true)
        .with_rim_copy_scale_init(12.0);
    let model = cfg.init(&device);
    let seq = 5;
    // one io per lane KIND: the drum lane names a vocabulary slot, the rest a pitch class
    // and octave. Every tick then repeats its lane's io, which is the pure hold.
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[0, 3],
                &[0.0, 0.0],
                2,
                Some(1),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let (out, _caches) = model.forward_regression(
        x,
        None,
        1.0,
        None,
        None,
        None,
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(seq),
        &io,
    );
    let acc = out.joint.active_acc.into_scalar::<f32>();
    assert!(acc > 0.99, "a pure hold should decode exactly; got {acc}");
}

/// The rectified veto lands on the **sigmoid** columns and nowhere else, points DOWN, and at
/// init is the flat `softplus(VETO_INIT_BIAS)` — no structure, just a bias the output rim absorbs.
///
/// Differencing the same model against itself with `veto_proj` removed isolates the term
/// exactly (every other weight is shared), so this pins the scatter layout, the sign and the
/// init magnitude in one shot. A slot on a softmax segment would be invisible to the loss but
/// very visible here, which is the point: the zeros are as load-bearing as the values.
#[test]
fn the_veto_subtracts_a_flat_softplus_from_the_sigmoid_columns_and_nothing_else() {
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_silence_veto(true);
    let model = cfg.init(&device);
    let mut without = model.clone();
    without.veto_proj = None;

    let seq = 3;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 3, 1],
                &[0.0, 0.0],
                1,
                Some(0),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);
    let run = |m: &IoAr| {
        m.forward_with_caches(
            x.clone(),
            None,
            caches(&model, 1, &device),
            &mut cursors_at_start(seq),
        )
        .0
    };
    // `without − with` is the veto itself, one entry per (tick, lane, io column).
    let delta = (run(&without) - run(&model))
        .into_data()
        .iter::<f32>()
        .collect::<Vec<_>>();

    // softplus(−2) = ln(1 + e⁻²).
    let expected = (1.0 + (VETO_INIT_BIAS as f64).exp()).ln() as f32;
    assert!((expected - 0.126_928).abs() < 1e-5, "{expected}");

    let io_dim = io.io_dim();
    let (f, fw) = (io.note_on_fingers, io.note_on_finger_width());
    let restrike_at = io.note_on_width();
    // the tail of the io is `[… | stack | acting | change]`; only the stack bit takes a veto
    // slot — `acting` is one column of a categorical read ACROSS the lanes and `change` is a
    // shift-invariant softmax, so both stay exactly zero like the other softmax segments.
    let stack_at = io_dim - io.change_bins() - io.acting_width() - io.stack_width();
    assert!(!delta.is_empty());
    for (i, &d) in delta.iter().enumerate() {
        let col = i % io_dim;
        let is_note_gate = col < restrike_at && col.is_multiple_of(fw);
        let is_restrike = (restrike_at..restrike_at + f).contains(&col);
        let is_stack = (stack_at..stack_at + io.stack_width()).contains(&col);
        let want = if is_note_gate || is_restrike || is_stack {
            expected
        } else {
            0.0
        };
        assert!(
            (d - want).abs() < 1e-5,
            "io column {col}: expected a veto of {want}, got {d}"
        );
    }
}

/// A clock-enabled model widens `in_proj` by the clock columns at init, so every call site
/// must pass one. Forgetting used to surface as an opaque matmul dim mismatch deep inside
/// burn.
#[test]
fn a_clock_enabled_model_consumes_its_clock() {
    let device = Device::default();
    let io = tiny_io();
    let clock_cfg = crate::song::clock::ClockConfig::new().with_enabled(true);
    let cfg = tiny_config(&io).with_clock(clock_cfg.clone());
    let model = cfg.init(&device);
    let seq = 3;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 7, 0],
                &[0.0, 0.0],
                i % 3,
                Some(i % 2),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let positions: Vec<usize> = (0..seq).collect();
    let clock = crate::song::clock::clock_signals(&clock_cfg.periods, &positions, &device);
    let (y, _c, _chain, _g) = model.forward_with_caches(
        x,
        Some(clock),
        caches(&model, 1, &device),
        &mut cursors_at_start(seq),
    );
    assert_eq!([1, seq, LANES * io.io_dim()], y.dims());
    assert!(all_finite(&y));
}

#[test]
#[should_panic(expected = "clock-enabled model needs its clock")]
fn a_clock_enabled_model_rejects_a_missing_clock() {
    let device = Device::default();
    let io = tiny_io();
    let cfg =
        tiny_config(&io).with_clock(crate::song::clock::ClockConfig::new().with_enabled(true));
    let model = cfg.init(&device);
    let lane_ticks: Vec<Vec<f32>> = (0..LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[0, 0],
                &[0.0, 0.0],
                0,
                None,
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let _ = model.forward_with_caches(x, None, caches(&model, 1, &device), &mut cursors_at_start(1));
}

#[test]
fn the_chained_octave_correction_is_a_no_op_at_init() {
    // Zero-init is the whole "independent unless the data earns otherwise" story: a fresh
    // model must be EXACTLY the plain product of the two softmaxes, so the interaction can
    // only ever move it off that by a gradient.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io);
    let model = cfg.init(&device);
    let lane_ticks: Vec<Vec<f32>> = (0..LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[1, 3],
                &[0.0, 0.0],
                1,
                Some(0),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let (y, _c, chain, _g) = model.forward_with_caches(
        x.clone(),
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(1),
    );
    let conditioned = model.condition_logits(y.clone(), x, &chain);
    let diff = (conditioned - y).abs().max().into_scalar::<f32>();
    assert_eq!(0.0, diff, "a zero-init interaction must be an exact no-op");
}

#[test]
fn the_chained_correction_is_selected_by_the_first_factors_outcome() {
    // The mechanism, pinned exactly: a learned `[pitch class, octave]` table must reach the
    // octave sub-segment of the finger that named that pitch class — and nothing else. With
    // the rim copy off there is no `g_tmp` scaling, so the numbers are the table's own.
    let device = Device::default();
    let io = tiny_io();
    let model = tiny_config(&io).with_rim_copy(false).init(&device);
    let (pc_bins, oct_bins) = (io.key_pc_bins, io.key_octave_bins);
    let width = io.note_on_finger_width();

    // pitch class 0 prefers octave 1 by +7; pitch class 2 prefers octave 0 by −3.
    let mut table = vec![0.0f32; pc_bins * oct_bins];
    table[1] = 7.0; // [pc 0, octave 1]
    table[2 * oct_bins] = -3.0; // [pc 2, octave 0]
    let mut model = model;
    model.octave_cond.bias = Param::from_tensor(
        Tensor::<1>::from_floats(table.as_slice(), &device).reshape([pc_bins, oct_bins]),
    );
    // bias-only: no context code, and no rim gate to scale the result.
    let chain = ChainInputs {
        octave: None,
        member: None,
        temporal_rim_gate: None,
        named: None,
    };

    // finger0 names pitch class 0 (key class 1), finger1 pitch class 2 (key class 3);
    // lane 9 is a drum lane tick, which names no pitch class at all.
    let lane_ticks: Vec<Vec<f32>> = (0..LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[1, 3],
                &[0.0, 0.0],
                1,
                Some(0),
                0.0,
            )
        })
        .collect();
    let sel = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let zeros = Tensor::<3>::zeros([1, 1, LANES * io.io_dim()], &device);
    let out: Vec<f32> = model
        .condition_logits(zeros, sel, &chain)
        .into_data()
        .iter::<f32>()
        .collect();

    let octaves = |lane: usize, finger: usize| -> Vec<f32> {
        let at = lane * io.io_dim() + finger * width + io.key_octave_offset();
        out[at..at + oct_bins].to_vec()
    };
    // a melodic lane: each finger gets its OWN pitch class's row of the table.
    assert_eq!(vec![0.0, 7.0], octaves(0, 0), "finger naming pitch class 0");
    assert_eq!(
        vec![-3.0, 0.0],
        octaves(0, 1),
        "finger naming pitch class 2"
    );
    // the drum lane names no pitch class, so its selector is all-zero ⇒ no correction.
    assert_eq!(
        vec![0.0; oct_bins],
        octaves(crate::song::instruments::DRUM_LANE, 0)
    );
    // and nothing outside the octave sub-segments moved.
    let note_gate_and_pc = &out[0..1 + pc_bins];
    assert_eq!(vec![0.0; 1 + pc_bins], note_gate_and_pc.to_vec());
    let stack_at = io.io_dim() - io.change_bins() - io.acting_width() - io.stack_width();
    assert_eq!(0.0, out[stack_at], "the stack bit is untouched");
    assert_eq!(0.0, out[stack_at + 1], "the acting column is untouched");
}

#[test]
fn the_generation_tables_are_total_even_for_a_bias_only_chained_head() {
    // `Some(0)` is a legitimate setting — a static correction table, no context code — and
    // with the rim copy off there is no temporal rim gate either, so EVERY `ChainInputs` field
    // is `None`. The generation path must still get its tables.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_octave_cond_rank(Some(0))
        .with_member_cond_rank(Some(0))
        .with_rim_copy(false);
    let model = cfg.init(&device);
    let chain = ChainInputs {
        octave: None,
        member: None,
        temporal_rim_gate: None,
        named: None,
    };
    let (octave, member, _named) = model.cond_tables(&chain, LANES);
    assert_eq!(
        [
            LANES,
            io.note_on_fingers,
            io.key_pc_bins,
            io.key_octave_bins
        ],
        octave.dims()
    );
    assert_eq!(
        [LANES, io.instrument_group_bins, io.instrument_member_bins],
        member.dims()
    );
    // zero-init ⇒ the tables are all-zero, i.e. the plain independent product.
    assert_eq!(0.0, octave.abs().max().into_scalar::<f32>());
    assert_eq!(0.0, member.abs().max().into_scalar::<f32>());
}

#[test]
fn the_shared_finger_alphabet_treats_every_finger_the_same() {
    // The sharing property, stated directly: a coordinate is ONE direction in and ONE
    // direction out, whatever finger carries it. Without this the split still leaves 12
    // pitch-class columns *per finger*, and MovingHand's register bands starve most
    // (finger, octave) cells — the exact problem `key_factor_dim` used to solve for keys.
    let device = Device::default();
    let io = tiny_io();
    let d_f = 4;
    let cfg = tiny_config(&io).with_finger_factor_dim(Some(d_f));
    let model = cfg.init(&device);
    let (fingers, width) = (io.note_on_fingers, io.note_on_finger_width());
    let coords = width - 1;
    assert_eq!(2, fingers);

    // ---- input rim: the same coordinates on different fingers embed identically ----
    // finger0 rests and holds key class 3, and finger1 sounds key class 3. The note gates
    // differ. The coordinates are the same.
    let mut raw = vec![0.0f32; io.io_dim()];
    raw[0] = 1.0; // finger0 note gate (rest sentinel)
    for f in 0..fingers {
        let block = f * width;
        raw[block + io.key_pc_offset() + 2 % io.key_pc_bins] = 1.0;
        raw[block + io.key_octave_offset() + 2 / io.key_pc_bins] = 1.0;
    }
    let p: Vec<f32> = model
        .embed_fingers(stack_2d(vec![raw], io.io_dim(), &device))
        .into_data()
        .iter::<f32>()
        .collect();
    // factored block is [note gate | d_f]; the note-gate column differs, the embedding must not.
    assert_ne!(p[0], p[1 + d_f], "the note-gate column stays dense");
    assert_eq!(
        p[1..1 + d_f].to_vec(),
        p[2 + d_f..2 + 2 * d_f].to_vec(),
        "the same coordinates must embed to the same point on any finger"
    );

    // ---- output rim: the same query on different fingers reads out identically ----
    let f_io = cfg.factored_io_dim();
    let mut q = vec![0.0f32; f_io];
    for f in 0..fingers {
        let block = f * (1 + d_f);
        q[block] = f as f32; // distinct note-gate logits, so the fingers are not trivially equal
        for i in 0..d_f {
            q[block + 1 + i] = 0.25 * (i as f32 + 1.0);
        }
    }
    let y: Vec<f32> = model
        .expand_fingers(stack_2d(vec![q], f_io, &device), true)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(0.0, y[0]);
    assert_eq!(
        1.0, y[width],
        "the note-gate logit passes through per finger"
    );
    assert_eq!(
        y[1..1 + coords].to_vec(),
        y[width + 1..width + 1 + coords].to_vec(),
        "the same query must produce the same coordinate logits on any finger"
    );

    // ---- and the shared maps are ONE matrix each, not one per finger ----
    assert_eq!([coords, d_f], model.finger_embed.unwrap().weight.dims());
    assert_eq!([d_f, coords], model.finger_unembed.unwrap().weight.dims());
}

#[test]
fn the_tied_finger_output_map_is_exactly_the_embedding_transposed() {
    // The tie's arithmetic, pinned: `logits[f, c] = q_f · E_c`, the SAME direction the input
    // rim embeds coordinate `c` along. A transpose applied on the wrong side would still
    // typecheck (the map is square in shape terms) and would silently train a second,
    // unrelated alphabet — this is what catches that.
    let device = Device::default();
    let io = tiny_io();
    let d_f = 4;
    let cfg = tiny_config(&io)
        .with_finger_factor_dim(Some(d_f))
        .with_tie_finger_alphabet(true);
    let mut model = cfg.init(&device);
    assert!(
        model.finger_unembed.is_none(),
        "a tied pair owns exactly ONE weight — the optimizer must see one entry, not two"
    );
    let e = model.finger_embed.as_ref().unwrap().weight.val(); // [coords, d_f]
    let (fingers, width) = (io.note_on_fingers, io.note_on_finger_width());
    let coords = width - 1;

    // one factored lane tick: distinct note-gate logits and a distinct query per finger.
    let f_io = cfg.factored_io_dim();
    let mut factored = vec![0.0f32; f_io];
    for f in 0..fingers {
        let block = f * (1 + d_f);
        factored[block] = f as f32;
        for i in 0..d_f {
            factored[block + 1 + i] = 0.5 * (i as f32) - (f as f32);
        }
    }
    let expand = |model: &IoAr| -> Vec<f32> {
        model
            .expand_fingers(stack_2d(vec![factored.clone()], f_io, &device), true)
            .into_data()
            .iter::<f32>()
            .collect()
    };
    let y = expand(&model);

    // at init the output map's scale is 1 and its bias 0, so it is EXACTLY `q · Eᵀ`.
    for f in 0..fingers {
        let block = f * (1 + d_f);
        let q = stack_2d(
            vec![factored[block + 1..block + 1 + d_f].to_vec()],
            d_f,
            &device,
        );
        let want: Vec<f32> = q
            .matmul(e.clone().transpose())
            .into_data()
            .iter::<f32>()
            .collect();
        let got = &y[f * width + 1..f * width + 1 + coords];
        for (c, (want, got)) in want.iter().zip(got).enumerate() {
            assert!(
                (want - got).abs() < 1e-6,
                "finger {f}, coordinate {c}: want {want}, got {got}"
            );
        }
    }
    // the note-gate column is not part of the alphabet, so it still passes straight through.
    assert_eq!(0.0, y[0]);
    assert_eq!(1.0, y[width]);

    // ---- the insurance scalar: one param that rescales the whole tied output map ----
    // The input side reads hard 0/1 io and the output side emits logits; the tie pins the
    // weight magnitude to the input side's, so the output map owns a scale to buy it back.
    let tied = model.finger_unembed_tied.as_mut().unwrap();
    tied.scale = Param::from_tensor(Tensor::<1>::ones([1], &device).mul_scalar(2.0));
    let doubled = expand(&model);
    for f in 0..fingers {
        for c in 0..coords {
            let at = f * width + 1 + c;
            assert!((2.0 * y[at] - doubled[at]).abs() < 1e-6, "coordinate {c}");
        }
        assert_eq!(
            y[f * width],
            doubled[f * width],
            "the note gate is not scaled"
        );
    }
}

#[test]
fn the_tied_output_map_trains_the_embedding_it_reuses() {
    // The point of the tie, and the thing a "share the weights" refactor can silently lose:
    // gradient arriving at the OUTPUT rim must land on the input rim's weight. Here the input
    // rim is not exercised at all — the queries are a constant — so every bit of this
    // gradient came through the output map.
    let device = Device::default().autodiff();
    let io = tiny_io();
    let d_f = 4;
    let model = tiny_config(&io)
        .with_finger_factor_dim(Some(d_f))
        .with_tie_finger_alphabet(true)
        .init(&device);
    let f_io = model.fingers * (1 + d_f) + io.io_dim() - io.note_on_width();

    let q = Tensor::<2>::ones([1, f_io], &device);
    let loss = model.expand_fingers(q, true).sum();
    let grads = loss.backward();
    let e = model.finger_embed.as_ref().unwrap().weight.val();
    let g = e
        .grad(&grads)
        .expect("the tied output map must train the embedding it reuses");
    assert!(g.abs().max().into_scalar::<f32>() > 0.0);
}

#[test]
fn the_tied_lane_alphabet_and_state_rim_own_exactly_one_weight_each() {
    // Every tie is weights-only: the mirrored side keeps its own bias and scale, and the
    // owner's weight is the single Param the optimizer (and the record) sees.
    let device = Device::default();
    let io = tiny_io();
    let (d_l, d_f) = (3, 4);
    let cfg = tiny_config(&io)
        .with_finger_factor_dim(Some(d_f))
        .with_lane_factor_dim(Some(d_l))
        .with_lane_out_dim(Some(d_l))
        .with_tie_lane_alphabet(true)
        .with_tie_rims(true);
    let model = cfg.init(&device);
    let f_io = cfg.factored_io_dim();

    assert!(model.lane_out.is_none());
    assert!(model.early_out_proj.is_none());
    assert_eq!([f_io, d_l], model.lane_in.as_ref().unwrap().weight.dims());
    // the lane output map's own bias is the full factored io width …
    assert_eq!(
        [f_io],
        model
            .lane_out_tied
            .as_ref()
            .unwrap()
            .bias
            .as_ref()
            .unwrap()
            .dims()
    );
    // … and the state read's is the 16 per-lane queries, which is exactly what `in_proj`
    // reads for the lanes (its clock rows are input-only and stay untied).
    assert_eq!(
        [LANES * d_l],
        model
            .early_out_tied
            .as_ref()
            .unwrap()
            .bias
            .as_ref()
            .unwrap()
            .dims()
    );
    assert_eq!(LANES * d_l, model.rim_in_width);
    assert_eq!(
        [LANES * d_l, cfg.mamba_block.d_model],
        model.in_proj.weight.dims()
    );
}

#[test]
fn the_rim_gate_from_query_is_one_projection_shared_across_the_lanes() {
    // `rim_gate_from_query` moves the arbitration off the shared state (16 per-lane column
    // blocks) onto each lane's own query (one projection for all 16). Lane identity still
    // reaches it — through the query `early_out_proj` already made lane-specific.
    let device = Device::default();
    let io = tiny_io();
    let d_q = 3;
    let slots = io.note_on_fingers + 4;
    let cfg = tiny_config(&io)
        .with_lane_factor_dim(Some(d_q))
        .with_lane_out_dim(Some(d_q))
        .with_rim_gate_from_query(true);
    let model = cfg.init(&device);
    assert_eq!(
        [d_q, 2 * slots],
        model.rim_gate_proj.as_ref().unwrap().weight.dims(),
        "one rim-gate projection, not one per lane"
    );

    // the dense control still spends a column block per lane.
    let dense = tiny_config(&io)
        .with_lane_factor_dim(Some(d_q))
        .with_lane_out_dim(Some(d_q))
        .init(&device);
    assert_eq!(
        [cfg.mamba_block.d_model, 2 * LANES * slots],
        dense.rim_gate_proj.as_ref().unwrap().weight.dims()
    );

    // and the diagnostic means still come back as `[mean g_tmp, mean g_rim_copy]` in [0, 1].
    let lane_ticks: Vec<Vec<f32>> = (0..LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[1, 3],
                &[0.0, 0.0],
                1,
                Some(0),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let (y, _c, _chain, means) =
        model.forward_with_caches(x, None, caches(&model, 1, &device), &mut cursors_at_start(1));
    assert!(all_finite(&y));
    let g: Vec<f32> = means.unwrap().into_data().iter::<f32>().collect();
    assert_eq!(2, g.len());
    assert!(g.iter().all(|v| (0.0..=1.0).contains(v)), "{g:?}");
    // init-open: both paths start ~fully on (σ(4) ≈ 0.982), as in the dense variant.
    assert!(g.iter().all(|v| *v > 0.9), "{g:?}");
}

#[test]
fn the_lane_address_factorization_bottlenecks_both_rims() {
    // Addressing × decoding: 16 per-lane addresses into ONE shared `r`-wide bottleneck,
    // instead of 16 independent `d_l → d_model` writes and `d_model → d_q` reads.
    let device = Device::default();
    let io = tiny_io();
    let (d_l, r) = (3, 1);
    let d_model = 2;
    let cfg = tiny_config(&io)
        .with_lane_factor_dim(Some(d_l))
        .with_lane_out_dim(Some(d_l))
        .with_lane_address_rank(Some(r));
    let model = cfg.init(&device);
    // the state rim now speaks `r`, not `LANES · d_l` …
    assert_eq!([r, d_model], model.in_proj.weight.dims());
    assert_eq!(
        [d_model, r],
        model.early_out_proj.as_ref().unwrap().weight.dims()
    );
    // … and the per-lane maps are what carry lane identity.
    assert_eq!([LANES, d_l, r], model.lane_addr_in.as_ref().unwrap().dims());
    assert_eq!(
        [LANES, r, d_l],
        model.lane_addr_out.as_ref().unwrap().dims()
    );

    // tied, the read maps ARE the addresses transposed — one Param per lane, not two.
    let tied = cfg.clone().with_tie_rims(true).init(&device);
    assert!(tied.lane_addr_out.is_none());
    assert_eq!([LANES, r, d_l], tied.lane_read_maps().unwrap().dims());

    let seq = 3;
    let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| {
            lane_tick_io(
                &io,
                i % LANES == crate::song::instruments::DRUM_LANE,
                &[i % 7, 0],
                &[0.0, 0.0],
                i % 3,
                Some(i % 2),
                0.0,
            )
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);
    for model in [&model, &tied] {
        let (y, _c, _chain, _g) = model.forward_with_caches(
            x.clone(),
            None,
            caches(&model, 1, &device),
            &mut cursors_at_start(seq),
        );
        assert_eq!([1, seq, LANES * io.io_dim()], y.dims());
        assert!(all_finite(&y));
    }
}

#[test]
#[should_panic(expected = "the two lane dims are one dim")]
fn tying_the_lane_alphabet_needs_its_two_dims_equal() {
    let io = tiny_io();
    let _ = tiny_config(&io)
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(4))
        .with_tie_lane_alphabet(true)
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "the two widths are one width")]
fn tying_the_state_rim_needs_its_two_widths_equal() {
    let io = tiny_io();
    let _ = tiny_config(&io)
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(4))
        .with_tie_rims(true)
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "must compress the state rim")]
fn the_lane_address_rank_must_compress_the_state_rim() {
    let io = tiny_io();
    // d_model is 2 in the toy block, so rank 2 is the invertible case that shares nothing.
    let _ = tiny_config(&io)
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3))
        .with_lane_address_rank(Some(2))
        .init(&Device::default());
}

#[test]
fn a_batched_step_keeps_its_rows_independent() {
    // The generation rollout puts its parallel decodes on the MODEL BATCH — one batched
    // `step` per tick instead of one rollout per decode — so two rows of a batch must not
    // see each other through the carried SSM state. Nothing exercised batch > 1 before, so
    // this is the invariant the whole optimization rests on.
    //
    // Run the SAME sequence at batch 1 and as row 0 of a batch of 2 whose row 1 carries a
    // DIFFERENT sequence. Row 0 must match the batch-1 run tick for tick.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_octave_cond_rank(Some(2))
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));
    let model = cfg.init(&device);
    let seq = 3;

    // two distinct sequences, `[1, seq, LANES · io]` each.
    let make = |salt: usize| {
        let lane_ticks: Vec<Vec<f32>> = (0..seq * LANES)
            .map(|i| {
                lane_tick_io(
                    &io,
                    i % LANES == crate::song::instruments::DRUM_LANE,
                    &[(i + salt) % 7, (i + salt + 1) % 7],
                    &[1.0, 0.0],
                    (i + salt) % 3,
                    Some((i + salt) % 2),
                    0.0,
                )
            })
            .collect();
        stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()])
    };
    let a = make(0);
    let b = make(3);

    let mut alone = caches(&model, 1, &device);
    let mut alone_cursors = cursors_at_start(seq);
    let mut together = caches(&model, 2, &device);
    let mut together_cursors = cursors_at_start(seq);
    for t in 0..seq {
        let ta = a.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let tb = b.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let (y_alone, c, _chain) = model.step(ta.clone(), None, alone, &mut alone_cursors);
        alone = c;
        // rows are TILED (row 0 = sequence a, row 1 = sequence b), the layout the rollout
        // builds with `cat` and indexes as `decode * LANES + lane`.
        let pair = Tensor::cat(vec![ta, tb], 0);
        let (y_pair, c, _chain) = model.step(pair, None, together, &mut together_cursors);
        together = c;

        let want = y_alone;
        let got = y_pair.narrow(0, 0, 1);
        let diff = (got - want).abs().max().into_scalar::<f32>();
        assert!(
            diff < 1e-5,
            "tick {t}: a batched row drifted from the same sequence run alone by {diff}"
        );
    }
}

// --------------------------------------------------------------------------------------
// the scheduler → content chain (`IoArConfig::named_cond`)
// --------------------------------------------------------------------------------------

/// Mark the io of a lane tick as the acting lane, changing slot `slot` (`0` = instrument,
/// `1 + f` = finger `f`).
fn name_slot(lane_io: &mut [f32], io: &IoConfig, slot: usize) {
    let change_at = io.io_dim() - io.change_bins();
    lane_io[change_at - io.acting_width()] = 1.0;
    lane_io[change_at + slot] = 1.0;
}

#[test]
fn the_named_slot_correction_is_a_no_op_at_init() {
    // Zero-init, so the model opens at the plain marginal and pays weight decay for every
    // departure from it. The existing zero-init check never named a slot, so the mask alone
    // would have hidden a nonzero correction; here lane 3 really is the actor.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io);
    let model = cfg.init(&device);
    let lane_ticks: Vec<Vec<f32>> = (0..LANES)
        .map(|lane| {
            let mut lane_io = lane_tick_io(
                &io,
                lane == crate::song::instruments::DRUM_LANE,
                &[1, 3],
                &[0.0, 0.0],
                1,
                Some(0),
                0.0,
            );
            if lane == 3 {
                name_slot(&mut lane_io, &io, 2); // finger 1
            }
            lane_io
        })
        .collect();
    let x = stack_2d(lane_ticks, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let (y, _c, chain, _g) = model.forward_with_caches(
        x.clone(),
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(1),
    );
    assert!(
        chain.named.is_some(),
        "the knob is on by default, so the forward must produce the correction"
    );
    let diff = (model.condition_logits(y.clone(), x, &chain) - y)
        .abs()
        .max()
        .into_scalar::<f32>();
    assert_eq!(0.0, diff, "a zero-init named correction must be an exact no-op");
}

#[test]
fn the_named_slot_correction_is_absent_when_the_knob_is_off() {
    // The A/B control: no correction at all, and the decode-time legality projection then
    // carries the conditional on its own.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_named_cond(false);
    let model = cfg.init(&device);
    let x = Tensor::<3>::zeros([1, 1, LANES * io.io_dim()], &device);
    let (_y, _c, chain, _g) = model.forward_with_caches(
        x,
        None,
        caches(&model, 1, &device),
        &mut cursors_at_start(1),
    );
    assert!(chain.named.is_none());
}

#[test]
fn the_named_slot_correction_reaches_only_the_slot_the_scheduler_named() {
    // The mechanism, pinned exactly. `acting` × `change` picks ONE slot's columns out of an
    // io-wide delta: the named finger's whole key block plus its restrike bit, or both
    // instrument axes — and nothing else, on no other lane. Getting this wrong would leak a
    // conditional correction into the marginal every other lane is read as.
    let device = Device::default();
    let io = tiny_io();
    let model = tiny_config(&io).with_rim_copy(false).init(&device); // no rim gate to scale it
    let io_dim = io.io_dim();
    let width = io.note_on_finger_width();
    let restrike_at = io.note_on_width();
    let group_at = restrike_at + io.note_on_fingers;
    let instr_w = io.instrument_group_bins + io.instrument_member_bins;

    // a distinct nonzero value in every column of every lane, so a leak cannot cancel out.
    let delta: Vec<f32> = (0..LANES * io_dim).map(|i| 1.0 + i as f32).collect();
    let chain = ChainInputs {
        octave: None,
        member: None,
        temporal_rim_gate: None,
        named: Some(
            Tensor::<1>::from_floats(delta.as_slice(), &device).reshape([LANES, io_dim]),
        ),
    };

    // `slot` names lane 3's change; every other lane is idle.
    let run = |slot: usize| -> Vec<f32> {
        let lane_ticks: Vec<Vec<f32>> = (0..LANES)
            .map(|lane| {
                let mut lane_io = lane_tick_io(
                    &io,
                    lane == crate::song::instruments::DRUM_LANE,
                    &[1, 3],
                    &[0.0, 0.0],
                    1,
                    Some(0),
                    0.0,
                );
                if lane == 3 {
                    name_slot(&mut lane_io, &io, slot);
                }
                if lane == 7 {
                    // a STALE change one-hot with no `acting`: the shape a frozen lane would
                    // carry if the scheduler overlay ever stopped clearing it. The `acting`
                    // factor is what must reject it.
                    lane_io[io_dim - io.change_bins() + slot] = 1.0;
                }
                lane_io
            })
            .collect();
        let sel = stack_2d(lane_ticks, io_dim, &device).reshape([1, 1, LANES * io_dim]);
        let zeros = Tensor::<3>::zeros([1, 1, LANES * io_dim], &device);
        model
            .condition_logits(zeros, sel, &chain)
            .into_data()
            .iter::<f32>()
            .collect()
    };
    let at = |lane: usize, col: usize| lane * io_dim + col;

    // ---- finger 1 named ----
    let out = run(2);
    for c in 0..width {
        assert_eq!(
            delta[at(3, width + c)],
            out[at(3, width + c)],
            "the named finger's whole key block takes the correction (column {c})"
        );
    }
    assert_eq!(
        delta[at(3, restrike_at + 1)],
        out[at(3, restrike_at + 1)],
        "…and its restrike bit with it — one articulation, one slot"
    );
    for c in 0..width {
        assert_eq!(0.0, out[at(3, c)], "the OTHER finger is untouched");
    }
    assert_eq!(0.0, out[at(3, restrike_at)]);
    for c in 0..instr_w {
        assert_eq!(0.0, out[at(3, group_at + c)], "the instrument is untouched");
    }
    // stack | acting | change: the scheduler is never conditioned on its own draw.
    for c in group_at + instr_w..io_dim {
        assert_eq!(0.0, out[at(3, c)], "the scheduler tail is untouched (column {c})");
    }
    for lane in (0..LANES).filter(|&l| l != 3) {
        let leaked = (0..io_dim).filter(|&c| out[at(lane, c)] != 0.0).count();
        assert_eq!(0, leaked, "lane {lane} is not acting and must take nothing");
    }

    // ---- the instrument named ----
    let out = run(0);
    for c in 0..instr_w {
        assert_eq!(
            delta[at(3, group_at + c)],
            out[at(3, group_at + c)],
            "group and member move as ONE event, so the slot owns both (column {c})"
        );
    }
    for c in 0..restrike_at + io.note_on_fingers {
        assert_eq!(0.0, out[at(3, c)], "no finger is named here (column {c})");
    }
}
