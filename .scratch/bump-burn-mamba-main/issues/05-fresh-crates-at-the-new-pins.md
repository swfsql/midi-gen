# 05: Fresh crates at the new pins

Status: resolved
Blocked by: 04
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the new pins (burn-mamba `1ad0fba5`, burn `0.22.1`), the lock file holds the newest compatible crates, including the new dependency tree that burn-stack brings, and the three builds still give zero warnings.

## Acceptance criteria

- [x] `cargo update` runs at the new pins. The git pin of burn-mamba and the burn version do not move.
- [x] `cargo tree` still resolves exactly one burn, with and without `backend-cuda,fusion`.
- [x] A warning that the update brings (for example, a deprecation) is fixed in this commit.

### Verification

- [x] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [x] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [x] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [x] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [x] One commit on the current branch.

## Comments

**2026-12-01, from ticket 01.** A bare `cargo update` can break the CUDA build: it can move `pliron-derive`, and add a `pliron`, to a 0.x minor above the one that `cubecl` uses. The cause is that pliron declares its in-family dependencies as `version = "0"`. The flex and `dev-f16` builds do not reach pliron, so only the CUDA build shows the break. If the pliron family of the lock splits, pin it back to the version of the `pliron` that `cubecl-core` resolves, with `cargo update -p pliron@<new> --precise <cubecl's>` and `cargo update -p pliron-derive --precise <cubecl's>`. Ticket 01's comments give the details.

**2026-12-02, implementation.**

- **The update.** A bare `cargo update` locked 6 packages. Only `Cargo.lock` changes, and `Cargo.toml` does not:
  - Moved: `android_system_properties` 0.1.6 → 0.1.7, `futures-lite` 2.6.1 → 2.7.0, `image-webp` 0.2.4 → 0.2.5, `pin-project-lite` 0.2.18 → 0.2.19, and `rustls` 0.23.46 → 0.23.47.
  - Added: `windows-sys` 0.59.0. `rustix` 0.38.44 now takes it as its Windows target dependency, in place of 0.52.0 (0.52.0 stays in the lock for other crates). No build of midi-gen reaches that `rustix`, on any target: it comes only through `which` 4.4.2 ← `bindgen` 0.69.5 ← `turso_sdk_kit`.
  - Which builds reach the moved crates: the flex builds reach `futures-lite` and `pin-project-lite`, and only the CUDA build also reaches `rustls`. No build reaches `android_system_properties` or `image-webp`, so they move only in the lock.
- **The pins did not move.** burn-mamba stays at `1ad0fba5`, burn-stack (through burn-mamba) at `2f1fc062`, and burn and burn-pack at crates.io `0.22.1`.
- **One burn.** With and without `backend-cuda,fusion`, `cargo tree -i burn@0.22.1 --depth 0` gives `burn v0.22.1`. `cargo tree -d --depth 0` lists no duplicated `burn*` crate and no duplicated `pliron*` crate.
- **No pliron split.** The update does not touch the pliron family. `pliron`, `pliron-derive` and `pliron-llvm` all stay at 0.19.0, so the pin-back of ticket 01 was not needed.
- **No new warning.** So there was nothing to fix.
- **Behind latest, and not moved** (`cargo update --dry-run --verbose`). A compatible update cannot move them, so they are outside this ticket:
  - Five semver-major moves need a change to a requirement in `Cargo.toml`: `rand` 0.9.5 (0.10.4 is out), `rand_chacha` 0.9.0 (0.10.0), `rand_distr` 0.5.1 (0.6.0), `pretty_env_logger` 0.5.0 (0.6.0) and `temp-dir` 0.1.16 (0.2.0).
  - `cudarc` 0.17.8 is the version of midi-gen's own optional `cudarc` line. No feature turns that line on, and `src/` does not use it, so no build reaches 0.17.8. The CUDA build already uses 0.19.10 through `cubecl-cuda`. Follow-up for a later manifest pass, as with ticket 01's `serde_json`: this line looks dead.
  - `generic-array` 0.14.7 (0.14.9 is out): `crypto-common` 0.1.7 requires `=0.14.7`.
- **Verification.**
  - `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
  - `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: 281 passed.
  - `cargo check --lib --bins --features dev-f16`: zero warnings.
  - `cargo build --release --features "backend-cuda,fusion"`: zero warnings. It recompiled 56 crates, including `futures-lite`, `pin-project-lite` and `rustls`. It was built and not run.
- **Review.** `/mattpocock-skills:code-review` ran against `git diff 8ad7e9e` (Standards and Spec axes). It found no hard violation, no missing requirement and no scope creep. The fixes are wording in this comment, and they are in this commit:
  - The `windows-sys` and moved-crate bullets now say which builds reach each crate. Before, they said that the CUDA build recompiled all the moved crates, which is false for `android_system_properties` and `image-webp`.
  - The `cudarc` bullet names the dead manifest line, where it read as one more semver-major hold.
  - An unchecked claim (that ticket 04 resolved burn-stack's tree against a fresh index) is gone.
