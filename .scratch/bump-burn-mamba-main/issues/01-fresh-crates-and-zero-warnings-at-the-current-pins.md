# 01: Fresh crates and zero warnings at the current pins

Status: ready-for-agent
Blocked by: None (can start immediately)
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the current pins (burn-mamba `a484504c`, burn `1893b608`), the lock file holds the newest compatible crates, and the three builds of the verification give zero warnings. Today they give two manifest warnings: an unused `burn-store` on each build, and an unused `unicode-width` on the builds without CUDA. The bump then starts from a clean state.

## Acceptance criteria

### Dependencies

- [ ] `cargo update` runs at the current pins. The git pins do not move.
- [ ] `burn-store` is removed if no code uses it. If a use exists, the commit says which.
- [ ] `unicode-width` is removed, unless a transitive version conflict needs the pin (its `# conflicts` note). If the pin stays, the commit names the conflict and keeps the pin with no warning.
- [ ] No other manifest change.

### Verification

- [ ] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [ ] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [ ] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [ ] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [ ] One commit on the current branch.

## Comments
