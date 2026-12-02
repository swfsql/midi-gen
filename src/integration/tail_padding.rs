//! **Song-tail padding**: the last window of a song is almost never a whole `window_ticks`,
//! and dropping it would throw away every song's ENDING (its final cadence and note-offs) on
//! every visit. Instead the window is hold-padded to the exact shape — repeating its last real
//! tick, the same freeze the aligned grid uses — so the JIT sees one window shape, and the
//! padded target ticks are zero-weighted out of the loss.
//!
//! The contract under test: **padding changes the shape and nothing else.** A hold-padded
//! window with its padding masked must produce exactly the loss of the unpadded prefix, or the
//! tail ticks would be silently diluted by phantom targets.

use super::*;
use crate::auto_regressive::model::LANES;

/// `[1, targets, 16]` validity: `1.0` on the leading `real` target ticks, `0.0` on padding.
fn valid_mask(targets: usize, real: usize, device: &Device) -> Tensor<3> {
    let data: Vec<f32> = (0..targets)
        .flat_map(|j| std::iter::repeat_n(if j < real { 1.0 } else { 0.0 }, LANES))
        .collect();
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data, [1, targets, LANES]),
        device,
    )
}

#[test]
fn hold_padding_repeats_the_last_real_tick() {
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let real = a.t_global().min(3);
    let padded_len = real + 2;
    let host = a.window_io_padded(0, real, padded_len, &io);
    assert_eq!(padded_len * LANES * io.io_dim(), host.len());

    let row = LANES * io.io_dim();
    let last = &host[(real - 1) * row..real * row];
    for t in real..padded_len {
        assert_eq!(last, &host[t * row..(t + 1) * row], "padding tick {t}");
    }
    // and the real prefix is untouched by the padding.
    assert_eq!(a.window_io(0, real, &io), host[..real * row]);
}

#[test]
fn the_sidecars_pad_as_absent_not_as_repeats() {
    // `active` and the collection masks pad with ZEROS: a padded tick is neither note-bearing
    // nor a mask reference, so every masked metric excludes it without further help.
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let real = a.t_global().min(3);
    let padded_len = real + 2;

    let active = a.window_active_padded(0, real, padded_len);
    assert_eq!(padded_len * LANES, active.len());
    assert!(active[real * LANES..].iter().all(|v| *v == 0.0));

    let collection = a.window_collection_padded(0, real, padded_len);
    assert_eq!(padded_len * LANES * 12, collection.len());
    assert!(collection[real * LANES * 12..].iter().all(|v| *v == 0.0));

    // the clock instead REPEATS its last position: padding is a hold, and a hold does not
    // advance the musical step.
    let clock = a.window_clock_padded(0, real, padded_len);
    assert_eq!(padded_len, clock.len());
    assert!(clock[real - 1..].iter().all(|p| *p == clock[real - 1]));
}

#[test]
fn a_masked_padded_window_scores_exactly_like_its_unpadded_prefix() {
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let real = a.t_global().min(4);
    assert!(real >= 2, "need at least one teacher-forced pair");
    let padded_len = real + 3;

    let window = |host: Vec<f32>, len: usize| {
        Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [1, len, LANES * io.io_dim()]),
            &device,
        )
    };
    let run = |x: Tensor<3>, mask: Option<Tensor<3>>| {
        let len = x.dims()[1];
        let (out, _c) = model.forward_regression(
            x,
            None,
            1.0,
            mask,
            None,
            None,
            None,
            ar_caches(&model, 1, &device),
            &mut ar_cursors(len),
            &io,
        );
        let n = |t: Tensor<1>| t.into_scalar::<f32>();
        (
            out.loss.into_scalar::<f32>(),
            n(out.joint.active_count) + n(out.joint.silent_count),
        )
    };

    // both runs start at the sequence start, so both carry the primed target the start
    // latents add — the shift is the same on either side of the comparison.
    let primed = model.primed_rows(&ar_cursors(real));
    let (loss_prefix, count_prefix) = run(window(a.window_io(0, real, &io), real), None);
    let (loss_padded, count_padded) = run(
        window(a.window_io_padded(0, real, padded_len, &io), padded_len),
        Some(valid_mask(
            padded_len - 1 + primed,
            real - 1 + primed,
            &device,
        )),
    );

    assert!(
        (loss_prefix - loss_padded).abs() < 1e-5,
        "padding must not move the loss: {loss_prefix} vs {loss_padded}"
    );
    assert_eq!(
        count_prefix, count_padded,
        "padding must not add metric population"
    );
}

#[test]
fn an_unmasked_padded_window_does_move_the_loss() {
    // The negative control for the test above: without the validity mask the phantom targets
    // DO enter the weighted means, which is exactly what the mask exists to prevent.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let real = a.t_global().min(4);
    let padded_len = real + 3;
    let run = |host: Vec<f32>, len: usize| {
        let x = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [1, len, LANES * io.io_dim()]),
            &device,
        );
        let (out, _c) = model.forward_regression(
            x,
            None,
            1.0,
            None,
            None,
            None,
            None,
            ar_caches(&model, 1, &device),
            &mut ar_cursors(len),
            &io,
        );
        out.joint.active_count.into_scalar::<f32>() + out.joint.silent_count.into_scalar::<f32>()
    };
    let count_prefix = run(a.window_io(0, real, &io), real);
    let count_padded = run(a.window_io_padded(0, real, padded_len, &io), padded_len);
    assert!(
        count_padded > count_prefix,
        "unmasked padding must be counted (it is what the mask removes)"
    );
}
