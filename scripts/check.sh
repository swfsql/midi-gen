#!/usr/bin/env bash
# The check of this repo. Run it before each commit. It runs six steps, in this
# order, and it stops at the first step that fails:
#
#   1. The host paths and the prose. No tracked or untracked file holds a path
#      of this box. Each `.rs` and `.md` file that differs from HEAD has no
#      more hard STE violations than at HEAD, and a new file has none.
#   2. `cargo check` of the lib, the tests and the binary, on flex, with the
#      finite guards.
#   3. `cargo check` of the lib and the binary with `dev-f16`.
#   4. `cargo check` of the lib and the binary with CUDA and fusion. This is a
#      check, not a release build.
#   5. The tests, on flex, with the finite guards.
#   6. The docs of this crate.
#
# Each cargo step fails on a warning. No CI workflow runs this script.
set -euo pipefail
cd "$(dirname "$0")/.."

# Run a cargo command. Fail when its output holds a warning. A color code can
# come before the word, for example when `CARGO_TERM_COLOR=always`.
no_warnings() {
    local output esc=$'\e'
    output="$("$@" 2>&1)" || {
        printf '%s\n' "$output" >&2
        return 1
    }
    printf '%s\n' "$output"
    if grep -qE "^(${esc}\[[0-9;]*m)*warning" <<<"$output"; then
        echo "error: \`$*\` gave the warnings above." >&2
        return 1
    fi
}

# Fail when a file has more hard STE violations than it has at HEAD. A new
# file starts at zero. Files under `.scratch/` use a relaxed 35-word cap without
# `--enable history`. All other files use the strict 25-word cap with `--enable
# history`. `tmp/` and `downloads/` directories are skipped at any depth.
check_prose() {
    local lint="${STE_LINT:-}"
    if [ -z "$lint" ]; then
        local candidate
        for candidate in \
            "$HOME/.gemini/config/skills/asd-ste100/scripts/ste-lint.py" \
            "$HOME/.claude/skills/asd-ste100/scripts/ste-lint.py"
        do
            if [ -f "$candidate" ]; then
                lint="$candidate"
                break
            fi
        done
    fi
    if [ -z "$lint" ] || [ ! -f "$lint" ]; then
        echo "note: this box has no ste-lint.py, so the prose check did not run." >&2
        return 0
    fi
    # The count of hard violations of one file. The high baseline keeps the exit
    # status of the linter at 0. Line 2 of `--summary` is the row of the file, and
    # its first column is the hard count.
    hard_violations() {
        local target="$1"
        shift
        python3 "$lint" "$@" --summary --baseline 1000000 "$target" | awk 'NR == 2 { print $1 }'
    }
    local old_dir file before after failed=0
    local -a lint_options
    old_dir="$(mktemp -d)"
    while IFS= read -r file; do
        case "$file" in
            .scratch/*) lint_options=(--max-words 35) ;;
            *) lint_options=(--enable history) ;;
        esac
        before=0
        if git cat-file -e "HEAD:$file" 2>/dev/null; then
            mkdir -p "$old_dir/$(dirname "$file")"
            git show "HEAD:$file" >"$old_dir/$file"
            before="$(hard_violations "$old_dir/$file" "${lint_options[@]}")"
        fi
        after="$(hard_violations "$file" "${lint_options[@]}")"
        if [ "$after" -gt "$before" ]; then
            echo "error: $file has $after hard STE violations. HEAD has $before." >&2
            python3 "$lint" "${lint_options[@]}" "$file" >&2 || true
            failed=1
        fi
    done < <(
        {
            git diff --name-only --diff-filter=d HEAD -- '*.rs' '*.md'
            git ls-files --others --exclude-standard -- '*.rs' '*.md'
        } | grep -v -E '(^|/)(tmp|downloads)/' | sort -u
    )
    rm -rf "$old_dir"
    return "$failed"
}

# Step 1. This box gives the two roots, so this file names no path of a box.
repo_root="/$(pwd | cut -d/ -f2)"
home_root="/$(printf '%s' "$HOME" | cut -d/ -f2)"
if git grep --untracked -n -I -E "(^|[^[:alnum:]_./-])($repo_root|$home_root)(/|\$)" -- . ':(exclude)tmp' ':(exclude)*/tmp' ':(exclude)*/downloads'; then
    echo "error: the lines above hold a host path. Write a path relative to the repo." >&2
    exit 1
fi
check_prose

if git grep -n -E 'Tensor::from_inner\(' -- src/; then
    echo "error: never call Tensor::from_inner in src/ (see CODING_STANDARDS.md)." >&2
    exit 1
fi
if git grep -n -E '\.try_to_vec\(' -- src/; then
    echo "error: use try_into_vec_as instead of try_to_vec in src/." >&2
    exit 1
fi

# Steps 2 to 6.
no_warnings cargo check --lib --tests --bins --features "check-inf,check-nan"
no_warnings cargo check --lib --bins --features dev-f16
no_warnings cargo check --lib --bins --features "backend-cuda,fusion"
no_warnings cargo test --lib --features "check-inf,check-nan" -- --test-threads=1
no_warnings cargo doc --no-deps
