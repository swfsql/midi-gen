# 05: Fresh crates at the new pins

Status: ready-for-agent
Blocked by: 04
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the new pins (burn-mamba `1ad0fba5`, burn `0.22.1`), the lock file holds the newest compatible crates, including the new dependency tree that burn-stack brings, and the three builds still give zero warnings.

## Acceptance criteria

- [ ] `cargo update` runs at the new pins. The git pin of burn-mamba and the burn version do not move.
- [ ] `cargo tree` still resolves exactly one burn, with and without `backend-cuda,fusion`.
- [ ] A warning that the update brings (for example, a deprecation) is fixed in this commit.

### Verification

- [ ] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [ ] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [ ] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [ ] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [ ] One commit on the current branch.

## Comments
