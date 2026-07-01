//! Tests for the artifact-path helpers.
//!
//! [`get_sub_dir`] must join a single-segment name under the fixed [`ARTIFACT_DIR`] and
//! guards (via assert) that the result is a *direct* child — a nested path would escape
//! the expected artifacts root, so that guard must actually fire.

use super::*;

#[test]
fn get_sub_dir_joins_a_direct_child_of_the_artifact_dir() {
    let d = get_sub_dir("run--001");
    assert_eq!(PathBuf::from(ARTIFACT_DIR).join("run--001"), d);
    assert_eq!(PathBuf::from(ARTIFACT_DIR), d.parent().unwrap());
}

#[test]
#[should_panic]
fn get_sub_dir_rejects_a_nested_path() {
    // "a/b" would sit under ARTIFACT_DIR/a, not ARTIFACT_DIR — the parent-check asserts.
    let _ = get_sub_dir("a/b");
}
