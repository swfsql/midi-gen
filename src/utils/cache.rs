use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache::Mamba3SingleSsdCache;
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
