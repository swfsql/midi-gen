//! Batch-axis helpers over the SSM caches of the layer stack (`Vec<Mamba3Cache>`, one cache
//! per layer).
//!
//! Both run on burn-stack's cache traversal ([`CacheTensors::zip_tensors`]), which visits
//! every tensor of a cache and keeps axis 0 as the batch. So they cover every tensor that a
//! Mamba-3 cache holds, and a new cache field upstream needs no change here.
//!
//! The cache carry between training windows is burn-stack's
//! [`cache_detach`](burn_mamba::burn_stack::modules::cache_detach), and a copy of the caches
//! is a plain `clone()` (a `Vec` of caches is `Clone`).

use burn::prelude::*;
use burn_mamba::burn_stack::modules::TensorZip;
use burn_mamba::prelude::*;

/// Broadcast a batch-1 cache set to batch `n` along the batch dim (dim 0) of every cache
/// tensor, via a zero-copy `expand` (no materialization).
///
/// `expand` is autodiff-aware — its backward sums the gradient from the `n` broadcast slots
/// back into the single source cache — so a state shared this way still trains end to end.
pub fn broadcast_batch(caches: Vec<Mamba3Cache>, n: usize) -> Vec<Mamba3Cache> {
    struct Broadcast(usize);
    impl TensorZip for Broadcast {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            drop(b);
            // Expand dim 0 (batch, currently 1) to `n`, keeping every other dim as-is
            // (`-1` = leave unchanged).
            let mut shape = [-1i32; D];
            shape[0] = self.0 as i32;
            a.expand(shape)
        }
    }
    caches.clone().zip_tensors(caches, &mut Broadcast(n))
}

/// Per-batch-slice blend of two cache sets along the batch dim (dim 0): where
/// `keep_old[b] == 1` take `old`'s slice, else `new`'s. It **reverts frozen rows**: run a
/// step over every row, then restore the pre-step state of the rows that must not advance.
/// `keep_old` is `[batch]` (1.0 = frozen/keep-old, 0.0 = advance/take-new).
pub fn blend_caches(
    new: Vec<Mamba3Cache>,
    old: Vec<Mamba3Cache>,
    keep_old: Tensor<1>,
) -> Vec<Mamba3Cache> {
    struct Blend(Tensor<1>);
    impl TensorZip for Blend {
        fn zip<const D: usize>(&mut self, new: Tensor<D>, old: Tensor<D>) -> Tensor<D> {
            let b = new.dims()[0];
            let mut shape = [1usize; D];
            shape[0] = b;
            let m = self.0.clone().reshape(shape); // [b, 1, …, 1], broadcasts over the rest
            old * m.clone() + new * (m.neg() + 1.)
        }
    }
    new.zip_tensors(old, &mut Blend(keep_old))
}

#[cfg(test)]
mod tests;
