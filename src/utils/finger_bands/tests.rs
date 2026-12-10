//! Tests for the `finger_bands` bucketing and symbol-packing helpers.
//!
//! Covers `quant_delta` interval bins, `register_bin` 26-semitone bands, churn and occupancy
//! buckets, `pack` bit layout, and `Interner` ID assignment and Shannon entropy (`2^H`).

use super::*;

#[test]
fn quant_delta_is_exact_within_four_semitones_centered_at_four() {
    // |d| ≤ 4 maps to d+4 ∈ 0..=8 (0 = −4, 4 = unison, 8 = +4).
    assert_eq!(0, quant_delta(-4));
    assert_eq!(4, quant_delta(0));
    assert_eq!(8, quant_delta(4));
    assert_eq!(5, quant_delta(1));
}

#[test]
fn quant_delta_bands_larger_leaps_with_a_sign_split() {
    // Beyond 4: bands `5-7`, `8-12`, `13-19`, `>=20` use bases `9, 11, 13, 15`.
    // Positive steps take `base + 1`, and negative steps take `base`.
    assert_eq!(9, quant_delta(-5)); // band0 neg
    assert_eq!(10, quant_delta(5)); // band0 pos
    assert_eq!(11, quant_delta(-8)); // band1 neg
    assert_eq!(12, quant_delta(8)); // band1 pos
    assert_eq!(13, quant_delta(-13)); // band2 neg
    assert_eq!(14, quant_delta(19)); // band2 pos (still ≤19)
    assert_eq!(15, quant_delta(-20)); // band3 neg
    assert_eq!(16, quant_delta(100)); // band3 pos
}

#[test]
fn register_bin_folds_pitch_into_five_bands_and_flags_absence() {
    // Return sentinel `5` for `None`, else `(b - 1) / 26` clamped to `0..=4`.
    assert_eq!(5, register_bin(None));
    assert_eq!(0, register_bin(Some(1))); // (0)/26 = 0
    assert_eq!(0, register_bin(Some(26))); // (25)/26 = 0
    assert_eq!(1, register_bin(Some(27))); // (26)/26 = 1
    assert_eq!(4, register_bin(Some(127))); // (126)/26 = 4
    assert_eq!(4, register_bin(Some(1000))); // clamped to 4
}

#[test]
fn churn_and_occupancy_buckets_saturate_at_their_top_rows() {
    // churn: literal 0..4 then a 5+ saturating row (index 5).
    assert_eq!(0, churn_bucket(0));
    assert_eq!(5, churn_bucket(5));
    assert_eq!(5, churn_bucket(42));
    // occupancy: cold(0), low(1-2), mid(3-4), high(5+).
    assert_eq!(0, occ_bucket(0));
    assert_eq!(1, occ_bucket(2));
    assert_eq!(2, occ_bucket(3));
    assert_eq!(3, occ_bucket(9));
}

#[test]
fn pack_puts_the_event_in_the_high_three_bits_and_masks_the_value_to_five() {
    // (ev << 5) | (valbin & 0x1f): event sorts first, value occupies the low 5 bits.
    assert_eq!((EV_ONSET << 5) | 5, pack(EV_ONSET, 5));
    assert_eq!(EV_REGISTER << 5, pack(EV_REGISTER, 0));
    // Mask value to 5 bits (`0x1f`) so bit `0x20` drops without changing the event bits.
    assert_eq!(pack(EV_HOLD, 0), pack(EV_HOLD, 0x20));
}

#[test]
fn interner_assigns_dense_ids_and_counts_repeats() {
    let mut it = Interner::default();
    let a = it.intern(vec![1, 2]);
    let b = it.intern(vec![3, 4]);
    let a2 = it.intern(vec![1, 2]); // same symbol ⇒ same id, bumps its count
    assert_eq!(0, a);
    assert_eq!(1, b);
    assert_eq!(a, a2);
    // symbol a seen twice out of 3 total interns.
    assert!((it.freq(a, 3) - 2.0 / 3.0).abs() < 1e-9);
    assert!((it.freq(b, 3) - 1.0 / 3.0).abs() < 1e-9);
}

#[test]
fn interner_entropy_of_two_equiprobable_symbols_is_one_bit() {
    let mut it = Interner::default();
    it.intern(vec![0]);
    it.intern(vec![1]);
    // two symbols each with p=0.5 ⇒ H = 1 bit ⇒ perplexity 2^1 = 2.
    assert!((it.entropy_bits(2) - 1.0).abs() < 1e-9);
}

#[test]
fn churn_label_marks_only_the_saturating_row_with_a_plus() {
    assert_eq!("0", churn_label(0));
    assert_eq!("4", churn_label(4));
    assert_eq!("5+", churn_label(5)); // CHURN_BUCKETS - 1 = the saturating row
}
