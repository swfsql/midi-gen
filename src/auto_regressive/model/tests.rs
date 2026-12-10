use super::*;

/// A toy io layout. It has 2 fingers, each `[note gate | 3 pitch classes | 2 octaves | 2 drum
/// keys]`, thus a block of 8 and a melodic range of 6 keys. It has 3 instrument groups × 2
/// members, 1 stack bit, 1 acting column and 3 change bins (instrument, finger 0, finger 1).
/// Thus `io_dim = 2·8 + 2 + 3 + 2 + 1 + 1 + 3 = 28`. It is small enough to compute each
/// expected value by hand.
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

/// The toy model. By default it has **no start latents**. They add one prediction at the
/// start (see [`IoAr::primed_predictions`]), and that moves each count below that the tests
/// compute by hand. The tests of the start latents set them with `with_start_latents`.
///
/// The chunk length is 2. Thus a few ticks already cross the chunk boundaries and the
/// padding of the scan. 3 ticks are 2 chunks (one padded position). 3 start latents and 3
/// ticks are 3 chunks.
fn tiny_config(io: &IoConfig) -> IoArConfig {
    IoArConfig::new(1, tiny_mamba3(2))
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(2)),
        )
        .with_io_layout(io)
        .with_start_latents(0)
}

/// The sharing knobs over one base config, off and **fully on**. Fully on means:
///
/// - both alphabets are tied,
/// - the state rim is tied,
/// - the rim gates read the query of each lane,
/// - a shared address bottleneck factors the rim blocks of the lanes.
///
/// Each path (`forward` / `step` / `prime`) must agree under both settings, so the parity
/// tests check each setting.
///
/// The base config must have a finger alphabet and equal lane dims, because the ties apply
/// to them. `lane_address_rank` is `1`, because the toy `d_model` is `2` and the rank must
/// compress it.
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

/// The cursors at the start of a sequence of `ticks` ticks, where the start latents are still
/// due.
fn cursors_at_start(ticks: usize) -> ClassCursors {
    ClassCursors::new(ticks)
}

/// New caches from the layer stack of the model (one zero cache for each layer).
fn caches(model: &IoAr, batch: usize, device: &Device) -> Vec<Mamba3Cache> {
    model.layers.zero_caches(batch, device)
}

/// The VALID io of one lane tick, in the layout of `SingleTickNotes::write_io`:
///
/// - a class in `0..note_on_bins` for each finger (`0` = the rest sentinel, else key
///   `class − 1`),
/// - the restrike bit of each finger,
/// - the one-hots of the instrument group and member,
/// - the stack bit.
///
/// The acting column and the change bins stay 0.
///
/// `drum_lane` selects the key encoding, as the io writer does. A melodic lane names a pitch
/// class and an octave. The drum lane names one flat drum key (wrapped into the width of the
/// toy drum segment). A melodic io on lane 9 is an io that the writer cannot make: a sounding
/// finger with no drum key. The drum-key output head then scores against an all-zero target.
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
    // "No instrument" leaves the member segment all-zero, as the io writer does.
    if let Some(member) = member {
        lane_io[at + member] = 1.0;
    }
    at += io.instrument_member_bins;
    lane_io[at] = stack;
    lane_io
}

/// Puts vectors of equal width (the io of lane ticks, or queries) into one `[n, width]`
/// tensor.
fn stack_2d(vectors: Vec<Vec<f32>>, width: usize, device: &Device) -> Tensor<2> {
    let n = vectors.len();
    let flat: Vec<f32> = vectors.into_iter().flatten().collect();
    Tensor::<2>::from_data(burn::tensor::TensorData::new(flat, [n, width]), device)
}

/// Tells whether each value of `t` is finite.
fn all_finite(t: &Tensor<3>) -> bool {
    t.clone().into_data().iter::<f32>().all(|v| v.is_finite())
}

#[test]
fn logit_view_flips_the_rest_sentinel_and_centers_the_sigmoid_bits() {
    let device = Device::default();
    let io = tiny_io();
    // Finger 0 rests. Finger 1 holds key class 2 (= key 1 ⇒ pitch class 1, octave 0).
    // Restrike [0, 1]. Instrument group 1, member 0. Stack 1.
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
    // Finger 0: rest sentinel 1 → note gate −1. Its coordinate columns stay 0.
    assert_eq!(-1.0, v[0]);
    assert_eq!(&[0.0; 7], &v[1..8]);
    // Finger 1: it does not rest → note gate +1. The pitch class and the octave feed
    // softmaxes, so their one-hots pass through with no change. The unused drum columns stay 0.
    assert_eq!(1.0, v[8]);
    assert_eq!(&[0.0, 1.0, 0.0], &v[9..12], "pitch class 1");
    assert_eq!(&[1.0, 0.0], &v[12..14], "octave 0");
    assert_eq!(
        &[0.0, 0.0],
        &v[14..16],
        "drum segment unused on a melodic lane"
    );
    // The restrike bits are sigmoid logits: 0 → −1, 1 → +1.
    assert_eq!(&[-1.0, 1.0], &v[16..18]);
    // Both instrument axes feed softmaxes, so their one-hots pass through with no change.
    assert_eq!(&[0.0, 1.0, 0.0], &v[18..21], "group");
    assert_eq!(&[1.0, 0.0], &v[21..23], "member");
    // Stack bit 1 → +1.
    assert_eq!(1.0, v[23]);
}

#[test]
fn the_rim_copy_decodes_back_to_its_own_input_tick() {
    // This is the purpose of the rim copy. The logit view of the input tick, scaled by β,
    // decodes (note-gate σ threshold, key argmax, instrument argmax) to exactly that tick
    // again. Thus a hold is correct with no help from the temporal path.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_rim_copy(true);
    let model = cfg.init(&device);

    let lane_ticks = vec![
        lane_tick_io(&io, false, &[0, 0], &[0.0, 0.0], 0, None, 0.0), // all fingers rest
        lane_tick_io(&io, false, &[3, 1], &[1.0, 0.0], 2, Some(1), 1.0), // both fingers sound
        lane_tick_io(&io, false, &[0, 4], &[0.0, 1.0], 1, Some(0), 0.0), // one finger rests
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
    // A `none` group names no member, so it is correct on the group alone.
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
    // [1, 2 ticks, 3 lanes · 2 wide]. In a tick, the lanes come in order (the grid order).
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
    // Batch row `l` must hold the two ticks of lane `l`, in order.
    assert_eq!(
        vec![10., 11., 12., 13., 20., 21., 22., 23., 30., 31., 32., 33.],
        v
    );
}

#[test]
fn forward_emits_one_next_tick_per_input_tick_for_all_sixteen_lanes() {
    let device = Device::default();
    let io = tiny_io();
    // The conditioning rank and the finger alphabet are model knobs only. Each setting must
    // give the same shapes, because the io is the same for all of them.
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
        // The rim gates are on by default, so the diagnostic means are in [0, 1].
        let g: Vec<f32> = rim_gate_means.unwrap().into_data().iter::<f32>().collect();
        assert_eq!(2, g.len());
        assert!(g.iter().all(|v| (0.0..=1.0).contains(v)), "{g:?}");
    }
}

#[test]
fn step_matches_the_chunked_forward_tick_by_tick() {
    // The recurrent path (generation) and the chunked path (training) must be the same
    // function. A wiring error in either path shows here as a mismatch. The test runs with
    // the sharing knobs off AND fully on. A tie or an address factorization that differs
    // between the two paths then shows here too.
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
    // `mlp_dim` adds the SwiGLU sub-block of burn-stack to each layer. It works on each
    // position of the sequence alone. Thus it cannot change how the chunked and recurrent
    // paths compare. This test checks both parts of that claim:
    // - the params exist (at the configured width, with no rounding),
    // - `step` still matches `forward` with them.
    let device = Device::default();
    let io = tiny_io();
    let d_ff = 3;
    let base = tiny_config(&io)
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));

    // The control: no knob, no sub-block.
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
        // `norm2` is the pre-norm of the sub-block. burn-stack makes it with the mlp.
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
    // The parity test of the start latents. `forward` puts the start latents into the chunk.
    // It gives ONE extra prediction at the start (the prediction of the first tick). The
    // rollout gets that same prediction from `prime`, and then steps. The two must agree at
    // each tick. If not, a sample starts from a distribution that training never scored.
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
        // One output for each tick, plus the primed one. All the start latents are behind the
        // cursor.
        assert_eq!([1, seq + 1, LANES * io.io_dim()], chunked.dims());
        assert_eq!(3 + seq, chunk_cursors.stack);
        assert_eq!(0, model.primed_predictions(&chunk_cursors));

        let mut cursors = cursors_at_start(seq);
        let (primed, mut cache) = model.prime(1, caches(&model, 1, &device), &mut cursors);
        let (primed, _chain) = primed.expect("start latents were still due");
        // `prime` used the latents and no user token, so the steps below stay in lockstep.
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
    // `residuals` replaces the plain additive skip of the stack with the Multi-Gate
    // Residuals of burn-stack. This test checks two claims.
    // 1. The modules exist: one for each layer, with `d_model`-wide queries and the RAMP of
    //    the gate bias over the streams. The ramp gives each stream a different depth
    //    timescale.
    // 2. The important claim: MGR works on each `(batch, sequence)` position alone. The
    //    streams change along *depth* only. Thus MGR cannot change how the chunked and
    //    recurrent paths compare, with the start latents too. The start latents go BETWEEN
    //    the levels that MGR carries its state across. Thus a residual scheme can break the
    //    sync of the start latents exactly there.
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

    // The control: the default knob uses the additive skip and makes no module.
    assert!(matches!(
        base.clone().init(&device).layers.residuals,
        Residuals::Standard(_)
    ));

    // The test sets the bias directly, not through `with_multi_gate_streams`. At 3 layers,
    // the depth formula of the paper has no carry budget to give, and it asserts. The next
    // test checks the formula at a realistic depth.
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
    // This is the purpose of the helper. The bias of the paper scales with the number of
    // layers that MIX. That is the stack minus the `n − 1` layers that fill the streams. A
    // bias from `n_layer` itself gives the gates too small a bias. The expected value comes
    // by hand from `−ln( √(L/21)·(e³+1) − n )`, at the production depth.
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
    // The ramp uses the whole bias over the streams. The last stream opens at `σ(0) = 0.5`.
    assert!((init_bias + (n_stream - 1) as f64 * init_bias_offset).abs() < 1e-12);
}

#[test]
fn priming_a_model_without_start_latents_yields_nothing() {
    // `start_latents = 0` is the control with no start latents. There is nothing to emit.
    // Thus a rollout must get its first tick from the caller, and `forward` predicts one
    // target fewer.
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
    // Each population counts over `16 lanes × (seq - 1) target ticks`.
    let count = |t: Tensor<1>| t.into_scalar::<f32>();
    let active = count(out.joint.active_count);
    let silent = count(out.joint.silent_count);
    assert_eq!((LANES * (seq - 1)) as f32, active + silent);
    // The metrics must be plain (gradient-free work records no graph step).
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
    // With `rim_copy`, and the rim gates open at init, the model predicts a repeated tick
    // correctly from training step 0. The design depends on this property. The `changed`
    // population is empty except for tick 0 of the window, so it has no meaning here.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_rim_copy(true)
        // The rectified veto stays ON. At init it is a flat `softplus(-2) = 0.127`, against a
        // rim copy that holds at `β = 12`. Thus it cannot change a hold.
        .with_silence_veto(true)
        .with_rim_copy_scale_init(12.0);
    let model = cfg.init(&device);
    let seq = 5;
    // One io for each lane KIND: the drum lane names a drum key, the other lanes a pitch
    // class and an octave. Each tick then repeats the io of its lane, which is a pure hold.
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
    assert!(acc > 0.99, "a pure hold must decode exactly, got {acc}");
}

/// The rectified veto applies to the **sigmoid** columns and to no other column. It points
/// DOWN. At init it is the flat `softplus(VETO_INIT_BIAS)`: it has no structure, only a bias
/// that the output rim absorbs.
///
/// The test subtracts the output of the model from the output of the same model with no
/// `veto_proj`. All other weights are shared, so the difference is exactly the veto. Thus one
/// test checks the scatter layout, the sign and the init magnitude. A veto column on a
/// softmax segment has no effect on the loss, but this test shows it. The zeros are as
/// important as the values.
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
    // `without − with` is the veto, one entry for each (tick, lane, io column).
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
    // The end of the io is `[… | stack | acting | change]`. Only the stack bit takes a veto.
    // `acting` is one column of a categorical that the loss reads ACROSS the lanes. `change`
    // is a softmax, which a shift does not change. Thus both stay exactly zero, as the other
    // softmax segments do.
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

/// A model with the clock on adds the clock columns to `in_proj` at init, so each call site
/// must give a clock.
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
    // The zero init makes the two factors independent until the data shows otherwise. A new
    // model must be EXACTLY the plain product of the two softmaxes. Thus only a gradient can
    // move the interaction away from it.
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
    // The exact mechanism. A learned `[pitch class, octave]` table must reach the octave
    // sub-segment of the finger that names that pitch class, and nothing else. With the rim
    // copy off, no `g_tmp` scales it, so the numbers are those of the table.
    let device = Device::default();
    let io = tiny_io();
    let model = tiny_config(&io).with_rim_copy(false).init(&device);
    let (pc_bins, oct_bins) = (io.key_pc_bins, io.key_octave_bins);
    let width = io.note_on_finger_width();

    // Pitch class 0 adds +7 to octave 1. Pitch class 2 adds −3 to octave 0.
    let mut table = vec![0.0f32; pc_bins * oct_bins];
    table[1] = 7.0; // [pc 0, octave 1]
    table[2 * oct_bins] = -3.0; // [pc 2, octave 0]
    let mut model = model;
    model.octave_cond.bias = Param::from_tensor(
        Tensor::<1>::from_floats(table.as_slice(), &device).reshape([pc_bins, oct_bins]),
    );
    // Bias only: no context code, and no rim gate to scale the result.
    let chain = ChainInputs {
        octave: None,
        member: None,
        temporal_rim_gate: None,
        named: None,
    };

    // Finger 0 names pitch class 0 (key class 1). Finger 1 names pitch class 2 (key class 3).
    // Lane 9 is the drum lane, which names no pitch class.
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
    // A melodic lane: each finger gets the table row of its OWN pitch class.
    assert_eq!(vec![0.0, 7.0], octaves(0, 0), "finger naming pitch class 0");
    assert_eq!(
        vec![-3.0, 0.0],
        octaves(0, 1),
        "finger naming pitch class 2"
    );
    // The drum lane names no pitch class, so its selector is all-zero ⇒ no correction.
    assert_eq!(
        vec![0.0; oct_bins],
        octaves(crate::song::instruments::DRUM_LANE, 0)
    );
    // No value outside the octave sub-segments changes.
    let note_gate_and_pc = &out[0..1 + pc_bins];
    assert_eq!(vec![0.0; 1 + pc_bins], note_gate_and_pc.to_vec());
    let stack_at = io.io_dim() - io.change_bins() - io.acting_width() - io.stack_width();
    assert_eq!(0.0, out[stack_at], "the stack bit is untouched");
    assert_eq!(0.0, out[stack_at + 1], "the acting column is untouched");
}

#[test]
fn the_generation_tables_are_total_even_for_a_bias_only_chained_head() {
    // `Some(0)` is a valid setting: a static correction table with no context code. With the
    // rim copy off, there is also no temporal rim gate. Thus EACH `ChainInputs` field is
    // `None`. The generation path must still get its tables.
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
    // Zero init ⇒ the tables are all-zero, thus the plain independent product.
    assert_eq!(0.0, octave.abs().max().into_scalar::<f32>());
    assert_eq!(0.0, member.abs().max().into_scalar::<f32>());
}

#[test]
fn the_shared_finger_alphabet_treats_every_finger_the_same() {
    // The sharing property. A coordinate is ONE direction in and ONE direction out, on any
    // finger. With no sharing, the split still has 12 pitch-class columns *for each finger*.
    // The register bands of the MovingHand layout then give too little data to most
    // (finger, octave) pairs.
    let device = Device::default();
    let io = tiny_io();
    let d_f = 4;
    let cfg = tiny_config(&io).with_finger_factor_dim(Some(d_f));
    let model = cfg.init(&device);
    let (fingers, width) = (io.note_on_fingers, io.note_on_finger_width());
    let coords = width - 1;
    assert_eq!(2, fingers);

    // ---- input rim: equal coordinates on two fingers give equal embeddings ----
    //
    // Finger 0 rests and holds key class 3, and finger 1 sounds key class 3. The note gates
    // differ. The coordinates are the same.
    let mut raw = vec![0.0f32; io.io_dim()];
    raw[0] = 1.0; // the note gate of finger 0 (rest sentinel)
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
    // The factored block is [note gate | d_f]. The note-gate column differs. The embedding
    // must not differ.
    assert_ne!(p[0], p[1 + d_f], "the note-gate column stays dense");
    assert_eq!(
        p[1..1 + d_f].to_vec(),
        p[2 + d_f..2 + 2 * d_f].to_vec(),
        "the same coordinates must embed to the same point on any finger"
    );

    // ---- output rim: the same query on different fingers gives the same logits ----
    let f_io = cfg.factored_io_dim();
    let mut q = vec![0.0f32; f_io];
    for f in 0..fingers {
        let block = f * (1 + d_f);
        q[block] = f as f32; // different note-gate logits, so the fingers are not equal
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

    // ---- each shared map is ONE matrix, not one for each finger ----
    assert_eq!([coords, d_f], model.finger_embed.unwrap().weight.dims());
    assert_eq!([d_f, coords], model.finger_unembed.unwrap().weight.dims());
}

#[test]
fn the_tied_finger_output_map_is_exactly_the_embedding_transposed() {
    // The arithmetic of the tie: `logits[f, c] = q_f · E_c`, along the SAME direction that
    // the input rim uses to embed coordinate `c`. A transpose on the wrong side still passes
    // the type check (the shapes of the map match). It then trains a second, unrelated
    // alphabet with no error. This test finds that.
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

    // One factored lane tick: a different note-gate logit and query for each finger.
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

    // At init the scale of the output map is 1 and its bias is 0, so it is EXACTLY `q · Eᵀ`.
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
    // The note-gate column is not part of the alphabet, so it still passes through.
    assert_eq!(0.0, y[0]);
    assert_eq!(1.0, y[width]);

    // ---- the scale: one param that scales the whole tied output map ----
    // The input side reads hard 0/1 io, and the output side gives logits. The tie sets the
    // weight magnitude to that of the input side. Thus the output map has its own scale to
    // change it.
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
    // The purpose of the tie, which a refactor of the shared weights can lose with no error.
    // A gradient at the OUTPUT rim must reach the weight of the input rim. Here the test does
    // not use the input rim (the queries are a constant). Thus all of this gradient comes
    // through the output map.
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
    // Each tie shares only the weights. The mirrored side keeps its own bias and scale. The
    // weight of the owner is the one Param that the optimizer (and the record) sees.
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
    // The own bias of the lane output map has the full factored io width …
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
    // … and the bias of the state read has the width of the 16 lane queries. That is exactly
    // what `in_proj` reads for the lanes (its clock rows are input only and stay untied).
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
    // `rim_gate_from_query` moves the input of the rim gates. Without it, they read the shared
    // state (16 column blocks, one for each lane). With it, they read the own query of each
    // lane (one projection for all 16). The rim
    // gates still know the lane, through the query that `early_out_proj` makes for each lane.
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

    // The dense control still uses one column block for each lane.
    let dense = tiny_config(&io)
        .with_lane_factor_dim(Some(d_q))
        .with_lane_out_dim(Some(d_q))
        .init(&device);
    assert_eq!(
        [cfg.mamba_block.d_model, 2 * LANES * slots],
        dense.rim_gate_proj.as_ref().unwrap().weight.dims()
    );

    // The diagnostic means are still `[mean g_tmp, mean g_rim_copy]`, in [0, 1].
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
    // Open at init: both paths start almost fully on (σ(4) ≈ 0.982), as in the dense variant.
    assert!(g.iter().all(|v| *v > 0.9), "{g:?}");
}

#[test]
fn the_lane_address_factorization_bottlenecks_both_rims() {
    // Address × decode: 16 lane addresses into ONE shared bottleneck of width `r`, in place
    // of 16 independent `d_l → d_model` writes and `d_model → d_q` reads.
    let device = Device::default();
    let io = tiny_io();
    let (d_l, r) = (3, 1);
    let d_model = 2;
    let cfg = tiny_config(&io)
        .with_lane_factor_dim(Some(d_l))
        .with_lane_out_dim(Some(d_l))
        .with_lane_address_rank(Some(r));
    let model = cfg.init(&device);
    // The state rim has the width `r`, not `LANES · d_l` …
    assert_eq!([r, d_model], model.in_proj.weight.dims());
    assert_eq!(
        [d_model, r],
        model.early_out_proj.as_ref().unwrap().weight.dims()
    );
    // … and the maps of each lane carry the identity of the lane.
    assert_eq!([LANES, d_l, r], model.lane_addr_in.as_ref().unwrap().dims());
    assert_eq!(
        [LANES, r, d_l],
        model.lane_addr_out.as_ref().unwrap().dims()
    );

    // When tied, the read maps ARE the transposed addresses: one Param for each lane, not two.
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
    // `d_model` is 2 in the toy block, so rank 2 is the invertible case that shares nothing.
    let _ = tiny_config(&io)
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3))
        .with_lane_address_rank(Some(2))
        .init(&Device::default());
}

#[test]
fn a_batched_step_keeps_its_rows_independent() {
    // The generation rollout puts its parallel decodes on the MODEL BATCH: one batched
    // `step` for each tick, not one rollout for each decode. Thus two rows of a batch must
    // not see each other through the carried SSM state. The rollout depends on this
    // invariant.
    //
    // Run the SAME sequence at batch 1, and as row 0 of a batch of 2 whose row 1 has a
    // DIFFERENT sequence. Row 0 must match the batch-1 run at each tick.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_octave_cond_rank(Some(2))
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3));
    let model = cfg.init(&device);
    let seq = 3;

    // Two different sequences, each `[1, seq, LANES · io]`.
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
        // The rows are TILED (row 0 = sequence a, row 1 = sequence b). The rollout makes this
        // layout with `cat` and indexes it as `decode * LANES + lane`.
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

/// Marks the io of a lane tick as the acting lane, with the named slot `slot` (`0` =
/// instrument, `1 + f` = finger `f`).
fn name_slot(lane_io: &mut [f32], io: &IoConfig, slot: usize) {
    let change_at = io.io_dim() - io.change_bins();
    lane_io[change_at - io.acting_width()] = 1.0;
    lane_io[change_at + slot] = 1.0;
}

#[test]
fn the_named_slot_correction_is_a_no_op_at_init() {
    // Zero init: the model starts at the plain marginal, and weight decay acts against each
    // move away from it. Here lane 3 is the acting lane. With no acting lane, the mask alone
    // hides a nonzero correction.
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
    // The A/B control: no correction. The legality projection of the decode then applies the
    // conditional by itself.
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
    // The exact mechanism. `acting` × `change` selects the columns of ONE change slot from a
    // delta of io width. These are the whole key block and the restrike bit of the named
    // finger, or both instrument axes. No other column changes, and no other lane changes.
    // An error here puts a conditional correction into the marginal of each other lane.
    let device = Device::default();
    let io = tiny_io();
    let model = tiny_config(&io).with_rim_copy(false).init(&device); // no rim gate scales it
    let io_dim = io.io_dim();
    let width = io.note_on_finger_width();
    let restrike_at = io.note_on_width();
    let group_at = restrike_at + io.note_on_fingers;
    let instr_w = io.instrument_group_bins + io.instrument_member_bins;

    // A different nonzero value in each column of each lane, so a leak cannot cancel out.
    let delta: Vec<f32> = (0..LANES * io_dim).map(|i| 1.0 + i as f32).collect();
    let chain = ChainInputs {
        octave: None,
        member: None,
        temporal_rim_gate: None,
        named: Some(
            Tensor::<1>::from_floats(delta.as_slice(), &device).reshape([LANES, io_dim]),
        ),
    };

    // `slot` is the named slot of lane 3. No other lane moves.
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
                    // An OLD change one-hot with no `acting`: the io of a frozen lane if the
                    // scheduler overlay does not clear it. The `acting` factor must reject it.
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
        "the restrike bit of the named finger also takes the correction"
    );
    for c in 0..width {
        assert_eq!(0.0, out[at(3, c)], "the OTHER finger is untouched");
    }
    assert_eq!(0.0, out[at(3, restrike_at)]);
    for c in 0..instr_w {
        assert_eq!(0.0, out[at(3, group_at + c)], "the instrument is untouched");
    }
    // stack | acting | change: the scheduler never takes a condition from its own draw.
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
            "group and member change as ONE event, so the change slot has both (column {c})"
        );
    }
    for c in 0..restrike_at + io.note_on_fingers {
        assert_eq!(0.0, out[at(3, c)], "no finger is named here (column {c})");
    }
}
