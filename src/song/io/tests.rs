//! The tests of the io layout of [`IoConfig`].
//!
//! The io vector is a fixed concatenation
//! `[note_on | restrike | instrument_group | instrument_member | stack | acting | change]`.
//! Each output head, `to_tensor` and `split` index into it by these widths. Thus a wrong
//! width or order corrupts each tick, with no error. These tests pin the widths against the
//! default config. They also check that `split` cuts the tensor at exactly those boundaries.
//!
//! The block of each finger has its own layout `[rest/note gate | pitch class | octave | drum
//! key]`. `write_io` and each note output head slice by its offsets, so the tests pin them
//! too.

use super::*;

#[test]
fn default_widths_and_io_dim_are_consistent() {
    let c = IoConfig::new();
    // The block of one finger: note gate + 12 pitch classes + 11 octaves + the 65-key drum
    // vocabulary. Melodic lanes leave the drum sub-segment zero, and lane 9 the other two.
    assert_eq!(1 + 12 + 11 + 65, c.note_on_finger_width());
    assert_eq!(89, c.note_on_finger_width());
    assert_eq!(8 * 89, c.note_on_width());
    // One sigmoid bit for each finger.
    assert_eq!(8, c.restrike_width());
    // The io instrument axes: 18 groups (none + 16 GM families + drums) × 8 members.
    assert_eq!(18, c.instrument_group_bins);
    assert_eq!(8, c.instrument_member_bins);
    // These are NOT the class space that the rest of the codebase uses.
    assert_eq!(1 + 114 + 7, c.instrument_bins);
    assert_eq!(c.instrument_bins, c.bins_dim());
    assert_eq!(129, c.note_on_bins);
    // One stack bit, and the scheduler pair beside it: one `acting` column for each lane (a
    // one-hot ACROSS the 16) and the named slot.
    assert_eq!(1, c.stack_width());
    assert_eq!(1, c.acting_width());
    assert_eq!(1 + c.note_on_fingers, c.change_bins());

    // io_lengths gives the segments in order. io_dim is their sum.
    assert_eq!(
        vec![
            c.note_on_width(),
            c.restrike_width(),
            c.instrument_group_bins,
            c.instrument_member_bins,
            c.stack_width(),
            c.acting_width(),
            c.change_bins(),
        ],
        c.io_lengths()
    );
    assert_eq!(c.io_lengths().iter().sum::<usize>(), c.io_dim());
    assert_eq!(8 * 89 + 8 + 18 + 8 + 1 + 1 + 9, c.io_dim());
    assert_eq!(757, c.io_dim());
}

#[test]
fn finger_block_offsets_tile_the_block_in_order() {
    let c = IoConfig::new();
    // The note gate is at 0. The three key sub-segments follow, and they fill the block.
    assert_eq!(1, c.key_pc_offset());
    assert_eq!(c.key_pc_offset() + c.key_pc_bins, c.key_octave_offset());
    assert_eq!(
        c.key_octave_offset() + c.key_octave_bins,
        c.drum_key_offset()
    );
    assert_eq!(
        c.drum_key_offset() + c.drum_key_bins,
        c.note_on_finger_width()
    );
    // The drum vocabulary is the one from the instrument tables, not a loose number.
    assert_eq!(crate::song::instruments::DRUM_KEYS.len(), c.drum_key_bins);
    // A melodic key needs both coordinates to address all 128 keys.
    assert!(c.key_pc_bins * c.key_octave_bins >= c.note_on_bins - 1);
}

#[test]
fn split_cuts_at_the_io_lengths_boundaries() {
    let c = IoConfig::new();
    let io = c.io_dim();
    let (b, s) = (2usize, 3usize);

    // Feature f (0..io) carries the constant value f, tiled over the batch and the sequence.
    // After the split, the values of each segment show exactly its feature range.
    let device = Device::default();
    let mut data = Vec::with_capacity(b * s * io);
    for _ in 0..(b * s) {
        for f in 0..io {
            data.push(f as f32);
        }
    }
    let input = Tensor::<1>::from_floats(data.as_slice(), &device).reshape([b, s, io]);

    let [notes_on, restrike, groups, members, stack, _acting, _change] = c.split(input);
    assert_eq!([b, s, c.note_on_width()], notes_on.dims());
    assert_eq!([b, s, c.restrike_width()], restrike.dims());
    assert_eq!([b, s, c.instrument_group_bins], groups.dims());
    assert_eq!([b, s, c.instrument_member_bins], members.dims());
    assert_eq!([b, s, c.stack_width()], stack.dims());

    // The first feature of each segment is the running offset (contiguous, in order).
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
    assert_eq!(off as f32, first(groups));
    off += c.instrument_group_bins;
    assert_eq!(off as f32, first(members));
    off += c.instrument_member_bins;
    assert_eq!(off as f32, first(stack));
}
