//! Tests for the artifact-path helpers.
//!
//! [`get_sub_dir`] joins a single-segment name under `parent` and asserts that the result is
//! a direct child. A nested path escapes the artifacts root and triggers a panic.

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
    // `"a/b"` nests under `artifacts/a` rather than `artifacts`, so the parent check panics.
    let _ = get_sub_dir(Path::new("artifacts"), "a/b");
}
