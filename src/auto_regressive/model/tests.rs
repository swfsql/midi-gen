use super::*;
use burn_mamba::mamba3::single_ssd::cache::Mamba3SingleSsdCachesConfig;

/// A toy io layout: 2 fingers × 5 classes (rest + 4 keys), 3 instruments, 1 stack bit
/// ⇒ `io_dim = 16`. Small enough to hand-derive every expected value.
fn tiny_io() -> IoConfig {
    IoConfig::new()
        .with_note_on_bins(5)
        .with_note_on_fingers(2)
        .with_instrument_bins(3)
}

/// The smallest valid Mamba-3 block (Complex2D, one head of width 1).
fn tiny_mamba3(d_model: usize) -> Mamba3Config {
    Mamba3Config::new(d_model)
        .with_state_rank(2)
        .with_expand(1)
        .with_per_head_dim(1)
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rope_fraction(1.0)
        .with_rotation(RotationKind::Complex2D)
}

fn tiny_config(io: &IoConfig) -> IoArConfig {
    IoArConfig::new(1, tiny_mamba3(2)).with_io_layout(io)
}

fn caches(cfg: &IoArConfig, batch: usize, device: &Device) -> Mamba3Caches {
    Mamba3SingleSsdCachesConfig::new_from_block_config(cfg.n_layer, batch, cfg.mamba_block.clone())
        .init(device)
        .into()
}

/// One VALID io row: per finger a class in `0..bins` (`0` = the rest sentinel, else a key),
/// the per-finger restrike bits, an instrument one-hot and the stack bit — the exact layout
/// `SingleTickNotes::to_tensor` writes.
fn io_row(
    io: &IoConfig,
    fingers: &[usize],
    restrike: &[f32],
    instrument: usize,
    stack: f32,
) -> Vec<f32> {
    let mut row = vec![0.0; io.io_dim()];
    for (f, &class) in fingers.iter().enumerate() {
        row[f * io.note_on_bins + class] = 1.0;
    }
    let mut at = io.note_on_width();
    row[at..at + io.note_on_fingers].copy_from_slice(restrike);
    at += io.note_on_fingers;
    row[at + instrument] = 1.0;
    at += io.instrument_bins;
    row[at] = stack;
    row
}

fn rows_tensor(rows: Vec<Vec<f32>>, width: usize, device: &Device) -> Tensor<2> {
    let n = rows.len();
    let flat: Vec<f32> = rows.into_iter().flatten().collect();
    Tensor::<2>::from_data(burn::tensor::TensorData::new(flat, [n, width]), device)
}

fn all_finite(t: &Tensor<3>) -> bool {
    t.clone().into_data().iter::<f32>().all(|v| v.is_finite())
}

#[test]
fn logit_view_flips_the_rest_sentinel_and_centers_the_sigmoid_bits() {
    let device = Device::default();
    let io = tiny_io();
    // finger 0 rests, finger 1 holds key class 2; restrike [0, 1]; instrument 1; stack 1.
    let row = io_row(&io, &[0, 2], &[0.0, 1.0], 1, 1.0);
    let view = logit_view(
        rows_tensor(vec![row], io.io_dim(), &device),
        io.note_on_fingers,
        io.note_on_bins,
        io.instrument_bins,
        io.stack_width(),
    );
    let v: Vec<f32> = view.into_data().iter::<f32>().collect();
    // finger 0: rest sentinel 1 → gate −1; its key columns stay 0.
    assert_eq!(-1.0, v[0]);
    assert_eq!(&[0.0, 0.0, 0.0, 0.0], &v[1..5]);
    // finger 1: not resting → gate +1; the held key column passes through as 1.
    assert_eq!(1.0, v[5]);
    assert_eq!(&[0.0, 1.0, 0.0, 0.0], &v[6..10]);
    // restrike bits are sigmoid logits: 0 → −1, 1 → +1.
    assert_eq!(&[-1.0, 1.0], &v[10..12]);
    // the instrument one-hot feeds a softmax, so it passes through unchanged.
    assert_eq!(&[0.0, 1.0, 0.0], &v[12..15]);
    // stack bit 1 → +1.
    assert_eq!(1.0, v[15]);
}

#[test]
fn structural_copy_decodes_back_to_its_own_input_tick() {
    // The whole point of the copy path: scaled by β, the input tick's logit view decodes
    // (gate σ-threshold + key argmax + instrument argmax) to exactly that tick again — so a
    // hold is right with no temporal contribution at all.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_prev_copy(true);
    let model = cfg.init(&device);

    let rows = vec![
        io_row(&io, &[0, 0], &[0.0, 0.0], 0, 0.0), // fully silent
        io_row(&io, &[3, 1], &[1.0, 0.0], 2, 1.0), // both fingers sounding
        io_row(&io, &[0, 4], &[0.0, 1.0], 1, 0.0), // one finger resting
    ];
    let x = rows_tensor(rows, io.io_dim(), &device);
    let copy = model.copy_rows(x.clone());

    let logits = copy.clone().unsqueeze_dim::<3>(0);
    let targets = x.unsqueeze_dim::<3>(0);
    let [on_l, _re_l, in_l, _st_l] = io.split(logits);
    let [on_t, _re_t, in_t, _st_t] = io.split(targets);
    let fingers_ok = crate::loss::gate_key::all_correct_per_tick(on_l, on_t, io.note_on_fingers);
    let instr_ok = crate::loss::categorical::correct_per_tick(in_l, in_t);
    let ok: Vec<f32> = (fingers_ok * instr_ok).into_data().iter::<f32>().collect();
    assert_eq!(
        vec![1.0, 1.0, 1.0],
        ok,
        "the copy path must re-emit its input tick"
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
    for key_factor in [None, Some(2)] {
        let cfg = tiny_config(&io)
            .with_key_factor_dim(key_factor)
            .with_lane_factor_dim(Some(3))
            .with_lane_out_dim(Some(3));
        let model = cfg.init(&device);
        let seq = 4;
        let rows: Vec<Vec<f32>> = (0..seq * LANES)
            .map(|i| {
                io_row(
                    &io,
                    &[i % 5, (i + 2) % 5],
                    &[0.0, 1.0],
                    i % 3,
                    (i % 2) as f32,
                )
            })
            .collect();
        let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);
        let (y, _caches, gate_means) = model.forward_with_caches(x, None, caches(&cfg, 1, &device));
        assert_eq!([1, seq, LANES * io.io_dim()], y.dims());
        assert!(all_finite(&y));
        // the rim gates are on by default, so the diagnostic means come back in [0, 1].
        let g: Vec<f32> = gate_means.unwrap().into_data().iter::<f32>().collect();
        assert_eq!(2, g.len());
        assert!(g.iter().all(|v| (0.0..=1.0).contains(v)), "{g:?}");
    }
}

#[test]
fn step_matches_the_chunked_forward_tick_by_tick() {
    // The recurrent path (generation) and the chunked path (training) must be the same
    // function — a wiring regression in either shows up as a mismatch here.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_key_factor_dim(Some(2));
    let model = cfg.init(&device);
    let seq = 3;
    let rows: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| io_row(&io, &[i % 5, (i + 1) % 5], &[1.0, 0.0], i % 3, 0.0))
        .collect();
    let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let (chunked, _c, _g) = model.forward_with_caches(x.clone(), None, caches(&cfg, 1, &device));

    let mut cache = caches(&cfg, 1, &device);
    let mut index = 0usize;
    let mut indexes = vec![0usize; cfg.n_layer];
    for t in 0..seq {
        let tick = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let (y, c) = model.step(tick, None, cache, &mut index, &mut indexes);
        cache = c;
        let want = chunked.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
        let diff = (y - want).abs().max().into_scalar::<f32>();
        assert!(diff < 1e-4, "tick {t}: step and forward disagree by {diff}");
    }
}

#[test]
fn forward_regression_scores_every_lane_and_backpropagates() {
    let device = Device::default().autodiff();
    let io = tiny_io();
    let cfg = tiny_config(&io).with_key_factor_dim(Some(2));
    let model = cfg.init(&device);
    let seq = 4;
    let rows: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| io_row(&io, &[i % 5, (i + 3) % 5], &[0.0, 0.0], i % 3, 0.0))
        .collect();
    let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let (out, _caches) = model.forward_regression(
        x,
        None,
        1.0,
        None,
        None,
        None,
        caches(&cfg, 1, &device),
        &io,
    );
    let loss = out.loss.clone().into_scalar::<f32>();
    assert!(loss.is_finite() && loss > 0.0, "loss {loss}");
    // every population is counted over `16 lanes × (seq - 1) target ticks`.
    let count = |t: Tensor<1>| t.into_scalar::<f32>();
    let active = count(out.joint.active_count);
    let silent = count(out.joint.silent_count);
    assert_eq!((LANES * (seq - 1)) as f32, active + silent);
    // the metrics must be off the autodiff device (they build no autograd graph).
    crate::utils::debug_assert_inner(&out.joint.active_acc);

    let grads = out.loss.backward();
    let params = burn::optim::GradientsParams::from_grads(grads, &model);
    assert!(!params.is_empty(), "no parameter received a gradient");
}

#[test]
fn a_hold_only_window_is_already_correct_under_the_copy_path() {
    // With `prev_copy` and the gates init-open, repeating one tick forever is predicted
    // correctly from step 0 — the property the whole design leans on. The `changed`
    // population is empty except for window tick 0, so it reads vacuously.
    let device = Device::default();
    let io = tiny_io();
    let cfg = tiny_config(&io)
        .with_prev_copy(true)
        .with_silence_gate(false) // an untrained veto would fight the copy
        .with_copy_scale_init(12.0);
    let model = cfg.init(&device);
    let seq = 5;
    let row = io_row(&io, &[0, 3], &[0.0, 0.0], 2, 0.0);
    let rows: Vec<Vec<f32>> = (0..seq * LANES).map(|_| row.clone()).collect();
    let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let (out, _caches) = model.forward_regression(
        x,
        None,
        1.0,
        None,
        None,
        None,
        caches(&cfg, 1, &device),
        &io,
    );
    let acc = out.joint.active_acc.into_scalar::<f32>();
    assert!(acc > 0.99, "a pure hold should decode exactly; got {acc}");
}

/// A clock-enabled model widens `in_proj` by the clock columns at init, so every call site
/// must pass one. Forgetting used to surface as an opaque matmul dim mismatch deep inside
/// burn — the synthetic set-phase shipped with exactly that bug.
#[test]
fn a_clock_enabled_model_consumes_its_clock() {
    let device = Device::default();
    let io = tiny_io();
    let clock_cfg = crate::song::clock::ClockConfig::new().with_enabled(true);
    let cfg = tiny_config(&io).with_clock(clock_cfg.clone());
    let model = cfg.init(&device);
    let seq = 3;
    let rows: Vec<Vec<f32>> = (0..seq * LANES)
        .map(|i| io_row(&io, &[i % 5, 0], &[0.0, 0.0], i % 3, 0.0))
        .collect();
    let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, seq, LANES * io.io_dim()]);

    let positions: Vec<usize> = (0..seq).collect();
    let clock = crate::song::clock::clock_signals(&clock_cfg.periods, &positions, &device);
    let (y, _c, _g) = model.forward_with_caches(x, Some(clock), caches(&cfg, 1, &device));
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
    let rows: Vec<Vec<f32>> = (0..LANES)
        .map(|_| io_row(&io, &[0, 0], &[0.0, 0.0], 0, 0.0))
        .collect();
    let x = rows_tensor(rows, io.io_dim(), &device).reshape([1, 1, LANES * io.io_dim()]);
    let _ = model.forward_with_caches(x, None, caches(&cfg, 1, &device));
}
