# 01: Fresh crates and zero warnings at the current pins

Status: resolved
Blocked by: None (can start immediately)
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the current pins (burn-mamba `a484504c`, burn `1893b608`), the lock file holds the newest compatible crates, and the three builds of the verification give zero warnings. Today they give two manifest warnings: an unused `burn-store` on each build, and an unused `unicode-width` on the builds without CUDA. The bump then starts from a clean state.

## Acceptance criteria

### Dependencies

- [x] `cargo update` runs at the current pins. The git pins do not move.
- [x] `burn-store` is removed if no code uses it. If a use exists, the commit says which.
- [x] `unicode-width` is removed, unless a transitive version conflict needs the pin (its `# conflicts` note). If the pin stays, the commit names the conflict and keeps the pin with no warning.
- [x] No other manifest change.

### Verification

- [x] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [x] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [x] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [x] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [x] One commit on the current branch.

## Comments

**2026-12-01, implementation.**

- No code uses `burn-store` or `unicode-width`, so both lines are gone from `Cargo.toml`. `burn-store` stays in `Cargo.lock` only as an inactive weak feature of `burn` (`burn-store?/std`). `cargo tree -i burn-store` prints nothing, with and without `backend-cuda,fusion`. Before the update, the lock held one `unicode-width` (0.2.2), and only the CUDA tree pulled it in, through naga. The caret `"0.2.0"` line pinned nothing, so no conflict needed it.
- **A lock-only pin on the pliron family.** Inside the family, pliron declares its dependencies as `version = "0"`. A bare `cargo update` therefore moves `pliron-derive` to 0.20 under `pliron` 0.17, and it adds `pliron` 0.20 under `pliron-llvm` 0.17. The 0.17 macros then fail to expand, and the CUDA build breaks in `pliron-0.17.0` ("unexpected end of macro invocation"). Only `backend-cuda` reaches pliron (`cubecl-core`, `cubecl-cpu`), so the flex and `dev-f16` builds do not show the break. The fix is two commands, and it does not touch the manifest:

  ```bash
  cargo update -p pliron@0.20.0 --precise 0.17.0
  cargo update -p pliron-derive --precise 0.17.0
  ```

  The second command also moves `convert_case` back from 0.12 to 0.11. The other `version = "0"` dependencies of pliron did move to new 0.x minors (`awint` 0.19, `hi_sparse_bitset` 0.10), and the CUDA build compiles them.
- Follow-up, outside this ticket ("No other manifest change"): `src/` does not use `serde_json`, the one line left under `# conflicts`. Cargo gives no warning for it, because the dependency tree also reaches it. A later manifest pass can check whether it still unifies a version.
