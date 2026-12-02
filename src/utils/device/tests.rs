//! Pins of the burn 0.22.1 autodiff behaviour that midi-gen's take-downs rely on (see
//! `CLAUDE.md` §Autodiff device discipline, and `docs/burn/autodiff-semantics.md` of
//! burn-stack, §5.1).
//!
//! Every take-down of gradient-free work (a metric, a logged copy, a sanity check) is an
//! unconditional `inner()`. That is sound only because `inner()` (an alias of
//! `without_autodiff()`) takes an autodiff tensor down AND returns a plain tensor unchanged —
//! so a function that runs both in training and on `model.valid()` needs no autodiff flag.
//! The metric read-back batches its copies in one `Transaction`, which must be homogeneous.

use super::*;

#[test]
fn inner_takes_an_autodiff_tensor_down() {
    let device = Device::default().autodiff();
    let t = Tensor::<1>::from_floats([1.0, 2.0], &device);
    assert!(t.is_autodiff());
    let plain = t.inner();
    assert!(!plain.is_autodiff());
    assert_eq!(
        vec![1.0, 2.0],
        plain.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn inner_returns_a_plain_tensor_unchanged() {
    let t = Tensor::<1>::from_floats([3.0, 4.0], &Device::default());
    assert!(!t.is_autodiff());
    // No panic, no lift: a plain tensor stays plain, with its values.
    let same = t.inner();
    assert!(!same.is_autodiff());
    assert_eq!(
        vec![3.0, 4.0],
        same.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn a_transaction_of_plain_tensors_reads_back_in_order() {
    // The metric read-back's shape: every copy taken down, then ONE sync. The first copy is
    // a taken-down autodiff tensor, the second was plain from the start.
    let device = Device::default().autodiff();
    let taken_down = Tensor::<1>::from_floats([5.0], &device).inner();
    let plain = Tensor::<1>::from_floats([6.0, 7.0], &Device::default());
    let data = burn::tensor::Transaction::default()
        .register(taken_down)
        .register(plain)
        .execute();
    let read: Vec<Vec<f32>> = data
        .into_iter()
        .map(|d| d.iter::<f32>().collect())
        .collect();
    assert_eq!(vec![vec![5.0], vec![6.0, 7.0]], read);
}

#[test]
#[should_panic(expected = "Tensor is on the wrong backend")]
fn a_transaction_that_mixes_plain_and_autodiff_panics() {
    // The fact the docs keep beside the burn doc: a `Transaction` dispatches on the kind of
    // its FIRST tensor and unwraps the rest as that kind, so one autodiff copy after a plain
    // one panics. This is why every metric copy is taken down before it is registered.
    let plain = Tensor::<1>::from_floats([1.0], &Device::default());
    let autodiff = Tensor::<1>::from_floats([2.0], &Device::default().autodiff());
    let _ = burn::tensor::Transaction::default()
        .register(plain)
        .register(autodiff)
        .execute();
}
