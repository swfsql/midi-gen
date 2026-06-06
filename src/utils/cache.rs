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
