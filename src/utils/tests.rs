//! Tests for the artifact-path helpers.
//!
//! [`get_sub_dir`] must join a single-segment name under the parent directory that it gets.
//! It asserts that the result is a *direct* child of that parent. A nested path would escape
//! the expected artifacts root, so that assert must fire.

use super::*;

#[test]
fn get_sub_dir_joins_a_direct_child_of_its_parent() {
    let parent = Path::new("artifacts");
    let d = get_sub_dir(parent, "run--001");
    assert_eq!(Path::new("artifacts/run--001"), d);
    assert_eq!(parent, d.parent().unwrap());
}

#[test]
#[should_panic]
fn get_sub_dir_rejects_a_nested_path() {
    // "a/b" would sit under artifacts/a, not under artifacts. The parent check asserts.
    let _ = get_sub_dir(Path::new("artifacts"), "a/b");
}
