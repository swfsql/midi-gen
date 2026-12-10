//! Batch-axis helpers over layer-stack caches (`Vec<Mamba3Cache>`, one cache per layer).
//!
//! Both helpers use burn-stack's cache traversal ([`CacheTensors::zip_tensors`]), which visits
//! every tensor of a cache with axis 0 as batch. New upstream cache fields require no change
//! here.
//!
//! To carry caches between training windows, call burn-stack's
//! [`cache_detach`](burn_mamba::burn_stack::modules::cache_detach). To copy caches, call
//! `clone()`.

use burn::prelude::*;
use burn_mamba::burn_stack::modules::TensorZip;
use burn_mamba::prelude::*;

/// Broadcast a batch-1 cache set to batch `n` along dim 0 via zero-copy `expand`.
///
/// Autodiff sums the gradients from all `n` broadcast rows back into the single source cache,
/// so a shared initial state trains end to end.
pub fn broadcast_batch(caches: Vec<Mamba3Cache>, n: usize) -> Vec<Mamba3Cache> {
    struct Broadcast(usize);
    impl TensorZip for Broadcast {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            drop(b);
            // Expand dim 0 from 1 to `n`, leaving all other dimensions unchanged (`-1`).
            let mut shape = [-1i32; D];
            shape[0] = self.0 as i32;
            a.expand(shape)
        }
    }
    caches.clone().zip_tensors(caches, &mut Broadcast(n))
}

/// Blend two cache sets along dim 0: take `old` where `keep_old[b] == 1`, else `new`.
///
/// Reverts frozen rows after a recurrent step over the whole batch. `keep_old` has shape
/// `[batch]` (`1.0` = keep `old`, `0.0` = take `new`).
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
