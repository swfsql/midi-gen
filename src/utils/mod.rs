//! Shared helpers for artifact paths, caches, runtime dtype, finite guards, and diagnostics.

pub mod cache;
pub mod device;
pub mod finger_bands;
pub mod finger_count;
pub mod frame_analysis;
pub mod quantization;
pub mod sanity;
pub mod stack_dump;

use log::info;
use std::path::{Path, PathBuf};

/// Return `sub_dir` joined under `parent`.
///
/// # Panics
///
/// Panics if the joined path is not a direct child of `parent` (for example, `a/b`).
pub fn get_sub_dir(parent: &Path, sub_dir: &str) -> PathBuf {
    let sub_dir = parent.join(sub_dir);
    assert_eq!(
        parent,
        sub_dir.parent().unwrap(),
        "{parent:?} is not a parent of {sub_dir:?}."
    );
    sub_dir
}

/// Delete and recreate `artifact_sub_dir` as a direct child of `parent`.
///
/// # Panics
///
/// Panics if `artifact_sub_dir.parent()` is not `parent`.
pub fn create_artifact_sub_dir(parent: &Path, artifact_sub_dir: &Path) {
    assert_eq!(parent, artifact_sub_dir.parent().unwrap());
    info!(
        "Recreating artifact directory {}.",
        artifact_sub_dir.to_string_lossy()
    );
    std::fs::remove_dir_all(artifact_sub_dir).ok();
    std::fs::create_dir_all(artifact_sub_dir).ok();
}

#[cfg(test)]
mod tests;
