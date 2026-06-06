pub mod auto_encode;
pub mod quantization;
pub mod note_sequence;

use burn::prelude::*;
use burn::tensor::DType;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use log::info;
use std::path::{Path, PathBuf};

pub const ARTIFACT_DIR: &str = "/shared/artifacts";
pub fn get_sub_dir(sub_dir: &str) -> PathBuf {
    let parent = PathBuf::from(ARTIFACT_DIR);
    let sub_dir = parent.join(sub_dir);
    // let sub_dir = sub_dir.canonicalize().unwrap();
    assert_eq!(
        parent,
        sub_dir.parent().unwrap(),
        "{parent:?} not a parent of {:?}",
        sub_dir
    );
    sub_dir
}

// Remove existing artifacts before to get an accurate learner summary
pub fn create_artifact_sub_dir(artifact_sub_dir: &Path) {
    let parent = PathBuf::from(ARTIFACT_DIR);
    assert_eq!(parent, artifact_sub_dir.parent().unwrap());
    info!(
        "cleaning/creating artifact directory {}/*",
        artifact_sub_dir.to_string_lossy()
    );
    std::fs::remove_dir_all(&artifact_sub_dir).ok();
    std::fs::create_dir_all(&artifact_sub_dir).ok();
}

pub fn unset_grad_and_detach<B: Backend>(
    caches: Vec<Mamba2BlockCache<B>>,
) -> Vec<Mamba2BlockCache<B>> {
    let mut detached_cache = Vec::with_capacity(caches.len());
    for cache in caches {
        detached_cache.push(Mamba2BlockCache {
            // 3.. 2.. 1.. detach!
            // TODO: detach after require_grad unset may be redundant
            conv: cache.conv.set_require_grad(false).detach(),
            ssm: cache.ssm.set_require_grad(false).detach(),
        });
    }
    detached_cache
}

// pub fn div_eps<B: Backend>() -> B::FloatElem {
//     use burn::tensor::Element;
//     use ElementConversion;
//     match <B::FloatElem as Element>::dtype() {
//         DType::F64 => {
//             let raw_exp = -(-f64::MIN_EXP as f32 * 2.3f32).powf(0.35f32);
//             let eps_exp = (f64::EPSILON as f32).log10();
//             let avg = (raw_exp + eps_exp) / 2f32;
//             10f32.powf(avg).elem()
//         }
//         DType::F32 | DType::Flex32 => {
//             let raw_exp = -(-f32::MIN_EXP as f32 * 2.3f32).powf(0.35f32);
//             let eps_exp = f32::EPSILON.log10();
//             let avg = (raw_exp + eps_exp) / 2f32;
//             10f32.powf(avg).elem()
//         }
//         DType::F16 => {
//             let raw_exp = -(-half::f16::MIN_EXP.to_f32() * 2.3f32).powf(0.35f32);
//             let eps_exp = half::f16::EPSILON.to_f32().log10();
//             let avg = (raw_exp + eps_exp) / 2f32;
//             10f32.powf(avg).elem()
//         }
//         DType::BF16 => {
//             let raw_exp = -(-half::bf16::MIN_EXP.to_f32() * 2.3f32).powf(0.35f32);
//             let eps_exp = half::bf16::EPSILON.to_f32().log10();
//             let avg = (raw_exp + eps_exp) / 2f32;
//             10f32.powf(avg).elem()
//         }
//         DType::I64 | DType::I32 | DType::I16 | DType::I8 | DType::U64 | DType::U32 | DType::U16 | DType::U8 => {
//             unreachable!()
//         }
//         DType::Bool => {
//             unreachable!()
//         }
//         DType::QFloat(_) => {
//             unimplemented!()
//         }
//     }
// }