//! Tests for [`OuterConfig`]'s io layout.
//!
//! The io vector is a fixed concatenation `[note_on | restrike | instrument | stack]`;
//! every head (and `to_tensor` / `split`) indexes into it by these widths, so a wrong
//! width or ordering silently corrupts every tick. These pin the widths against the
//! default config and check that `split` cuts the tensor at exactly those boundaries.

use super::*;

#[test]
fn default_widths_and_io_dim_are_consistent() {
    let c = OuterConfig::new();
    // 8 fingers × 129 key-classes.
    assert_eq!(8 * 129, c.note_on_width());
    // one sigmoid bit per finger.
    assert_eq!(8, c.restrike_width());
    // 1 no-instrument + 114 non-drum + 7 drum.
    assert_eq!(1 + 114 + 7, c.instrument_bins);
    assert_eq!(c.instrument_bins, c.bins_dim());
    // single look-ahead stack bit.
    assert_eq!(1, c.stack_width());

    // io_lengths is the ordered segmentation; io_dim is its sum.
    assert_eq!(
        vec![
            c.note_on_width(),
            c.restrike_width(),
            c.instrument_bins,
            c.stack_width()
        ],
        c.io_lengths()
    );
    assert_eq!(c.io_lengths().iter().sum::<usize>(), c.io_dim());
    assert_eq!(8 * 129 + 8 + 122 + 1, c.io_dim());
}

#[test]
fn split_cuts_at_the_io_lengths_boundaries() {
    let c = OuterConfig::new();
    let io = c.io_dim();
    let (b, s) = (2usize, 3usize);

    // Feature f (0..io) carries the constant value f, tiled over batch & sequence, so
    // after the split each segment's values reveal exactly which feature range it spans.
    let device = Device::default();
    let mut data = Vec::with_capacity(b * s * io);
    for _ in 0..(b * s) {
        for f in 0..io {
            data.push(f as f32);
        }
    }
    let input = Tensor::<1>::from_floats(data.as_slice(), &device).reshape([b, s, io]);

    let [notes_on, restrike, instruments, stack] = c.split(input);
    assert_eq!([b, s, c.note_on_width()], notes_on.dims());
    assert_eq!([b, s, c.restrike_width()], restrike.dims());
    assert_eq!([b, s, c.instrument_bins], instruments.dims());
    assert_eq!([b, s, c.stack_width()], stack.dims());

    // The first feature of each segment equals the running offset (contiguous, in order).
    let first = |t: Tensor<3>| -> f32 {
        t.slice([0..1, 0..1, 0..1])
            .into_data()
            .iter::<f32>()
            .next()
            .unwrap()
    };
    let mut off = 0usize;
    assert_eq!(off as f32, first(notes_on));
    off += c.note_on_width();
    assert_eq!(off as f32, first(restrike));
    off += c.restrike_width();
    assert_eq!(off as f32, first(instruments));
    off += c.instrument_bins;
    assert_eq!(off as f32, first(stack));
}
