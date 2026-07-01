use burn::prelude::*;
use burn_mamba::prelude::*;

// pub trait CacheExt {
//     fn new_cache(&self, batch: usize) -> Mamba3SingleSsdCache;
// }

// impl CacheExt for Mamba3 {
//     fn new_cache(&self, batch: usize) -> Mamba3SingleSsdCache {
//         let d_inner = self.d_inner();
//         let nheads = self.nheads();
//         let per_head_dim = self.per_head_dim();
//         let device = self.in_proj.weight.device();

//         let ssm_bhpr = Tensor::zeros([batch, nheads, per_head_dim, self.state_rank], &device);
//         let k_state_bmhr = Tensor::zeros([batch, self.mimo_rank, nheads, self.state_rank], &device);
//         let v_state_bhp = Tensor::zeros([batch, nheads, per_head_dim], &device);
//         let rotation = match self.rotation {
//             RotationKind::Quaternion4D => {
//                 RotationState::identity_quaternion(batch, nheads, self.num_quat_blocks, &device)
//             }
//             RotationKind::Complex2D => {
//                 RotationState::zeros_angle(batch, nheads, self.num_rope_angles, &device)
//             }
//         };
//         Mamba3SingleSsdCache {
//             ssm_bhpr,
//             k_state_bmhr,
//             v_state_bhp,
//             rotation,
//         }
//     }
// }

/// Broadcast a batch-1 `SingleSsd` cache set to batch `n` along the batch dim
/// (dim 0) of every cache tensor, via a zero-copy `expand` (no materialization).
///
/// Used by the (b) instrument set-phase: the null tick is stepped at batch=1
/// (every slot would be identical), producing a single post-null cache state that
/// is then shared across the all-instruments batch. `expand` is autodiff-aware —
/// its backward sums the gradient from the `n` broadcast slots back into the
/// single source cache — so the null→instrument transition is trained end to end
/// when the encoder/decoder are not bypassed.
pub fn broadcast_batch(caches: Mamba3Caches, n: usize) -> Mamba3Caches {
    use burn_mamba::mamba3::single_ssd::cache;
    // Expand dim 0 (batch, currently 1) to `n`, keeping every other dim as-is
    // (`-1` = leave unchanged).
    fn expand0<const D: usize>(t: Tensor<D>, n: usize) -> Tensor<D> {
        let mut shape = [-1i32; D];
        shape[0] = n as i32;
        t.expand(shape)
    }
    match caches {
        Mamba3Caches::DoubleSsd(_caches) => unimplemented!(),
        Mamba3Caches::SingleSsd(caches) => {
            let mut out = Vec::with_capacity(caches.caches.len());
            for c in caches.caches {
                out.push(cache::Mamba3SingleSsdCache {
                    ssm_bhpr: expand0(c.ssm_bhpr, n),
                    k_state_bmhr: expand0(c.k_state_bmhr, n),
                    v_state_bhp: expand0(c.v_state_bhp, n),
                    rotation: match c.rotation {
                        RotationState::Angle(t) => RotationState::Angle(expand0(t, n)),
                        RotationState::Quaternion(t) => RotationState::Quaternion(expand0(t, n)),
                    },
                });
            }
            Mamba3Caches::SingleSsd(cache::Mamba3SingleSsdCaches { caches: out })
        }
    }
}

/// Clone a cache set. The outer [`Mamba3Caches`] enum isn't `Clone`, but the inner
/// `Mamba3SingleSsdCaches` is (it derives `Module`), so we clone that. Used by the V2
/// generation flow to run a **peek** decode (dirty z) whose advanced state is discarded,
/// leaving the original cache for the real decode (clean z).
pub fn clone_caches(caches: &Mamba3Caches) -> Mamba3Caches {
    match caches {
        Mamba3Caches::DoubleSsd(_) => unimplemented!(),
        Mamba3Caches::SingleSsd(c) => Mamba3Caches::SingleSsd(c.clone()),
    }
}

/// Per-batch-slice blend of two cache sets along the batch dim (dim 0): where
/// `keep_old[b] == 1` take `old`'s slice, else `new`'s. Used by V2 generation to **revert
/// frozen lanes** — run the encoder/decoder over all 16 lanes, then restore the frozen
/// lanes' pre-tick state so only the non-frozen lanes' recurrent state advanced.
/// `keep_old` is `[batch]` (1.0 = frozen/keep-old, 0.0 = advance/take-new).
pub fn blend_caches(new: Mamba3Caches, old: Mamba3Caches, keep_old: Tensor<1>) -> Mamba3Caches {
    use burn_mamba::mamba3::single_ssd::cache;
    fn blend<const D: usize>(new: Tensor<D>, old: Tensor<D>, keep_old: &Tensor<1>) -> Tensor<D> {
        let b = new.dims()[0];
        let mut shape = [1usize; D];
        shape[0] = b;
        let m = keep_old.clone().reshape(shape); // [b, 1, …, 1], broadcasts over the rest
        old * m.clone() + new * (m.neg() + 1.)
    }
    match (new, old) {
        (Mamba3Caches::SingleSsd(new), Mamba3Caches::SingleSsd(old)) => {
            let mut out = Vec::with_capacity(new.caches.len());
            for (n, o) in new.caches.into_iter().zip(old.caches.into_iter()) {
                out.push(cache::Mamba3SingleSsdCache {
                    ssm_bhpr: blend(n.ssm_bhpr, o.ssm_bhpr, &keep_old),
                    k_state_bmhr: blend(n.k_state_bmhr, o.k_state_bmhr, &keep_old),
                    v_state_bhp: blend(n.v_state_bhp, o.v_state_bhp, &keep_old),
                    rotation: match (n.rotation, o.rotation) {
                        (RotationState::Angle(nt), RotationState::Angle(ot)) => {
                            RotationState::Angle(blend(nt, ot, &keep_old))
                        }
                        (RotationState::Quaternion(nt), RotationState::Quaternion(ot)) => {
                            RotationState::Quaternion(blend(nt, ot, &keep_old))
                        }
                        _ => unreachable!("mismatched rotation kinds"),
                    },
                });
            }
            Mamba3Caches::SingleSsd(cache::Mamba3SingleSsdCaches { caches: out })
        }
        _ => unimplemented!(),
    }
}

pub fn unset_grad_and_detach(caches: Mamba3Caches) -> Mamba3Caches {
    use burn_mamba::mamba3::single_ssd::cache;
    let mut detached_caches = Vec::with_capacity(caches.caches_len());
    match caches {
        Mamba3Caches::DoubleSsd(_caches) => unimplemented!(),
        Mamba3Caches::SingleSsd(caches) => {
            for cache in caches.caches {
                detached_caches.push(cache::Mamba3SingleSsdCache {
                    ssm_bhpr: cache.ssm_bhpr.set_require_grad(false).detach(),
                    k_state_bmhr: cache.k_state_bmhr.set_require_grad(false).detach(),
                    v_state_bhp: cache.v_state_bhp.set_require_grad(false).detach(),
                    rotation: match cache.rotation {
                        RotationState::Angle(t) => {
                            RotationState::Angle(t.set_require_grad(false).detach())
                        }
                        RotationState::Quaternion(t) => {
                            RotationState::Quaternion(t.set_require_grad(false).detach())
                        }
                    },
                });
            }
        }
    }
    Mamba3Caches::SingleSsd(cache::Mamba3SingleSsdCaches {
        caches: detached_caches,
    })
}

#[cfg(test)]
mod tests;
