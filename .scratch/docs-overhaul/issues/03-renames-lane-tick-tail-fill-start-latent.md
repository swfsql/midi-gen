# 03: Renames: lane tick, tail fill, start latent, and the naming calls of phase B

Status: ready-for-agent
Blocked by: 02
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** Each name for one lane at one tick says "lane tick". The
constant input before the first tick is the "pre-song io". The ticks that
complete the last window of a song are the "tail fill", not padding. No name
keeps a word of the removed VQ-VAE stage. Phase B's four naming calls are
done. The spec gives the rule, the table and the frozen names (Implementation
Decisions, "Tickets 02 to 05").

## Context

This ticket is the second of four rename tickets (02 to 05). Ticket 02 renamed
the time terms. Ticket 06 rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 03 in the spec is done.
- [ ] No name, message or comment uses "row" for a lane tick, "padding" for
      the tail fill, or "latent" for anything but a class latent. Names include
      identifiers, config fields, file names and test names.
- [ ] `Env::inference_device` is `plain_device`. The three decode asserts use
      one shared message constant.
- [ ] The frozen names of the spec do not change.
- [ ] Each doc that names a renamed item follows in the same commit, as the
      spec lists. In `CLAUDE.md`, only the names change. Resolved tickets do
      not change.
- [ ] `BACKLOG.md` uses these terms in all of its sections. Its §History has
      one decoder line for each renamed config field or record param.
- [ ] No test is deleted. A renamed test keeps its assertions, and
      `docs/agents/testing.md` follows.
- [ ] If this ticket renames a persisted config field or a param of the model
      record, `Cargo.toml` bumps the minor version in the first such commit.
      Else the version does not change.
- [ ] `scripts/check.sh` passes before each commit.

## Names that stay

| Name | What it is |
|---|---|
| "row" for one sequence of a batch, also each lane after the lanes fold into the batch | burn-stack's row |
| `start_latents`, `ClassLatent`, the class-latent cursors | burn-stack's class latents. A start latent is a class latent of the `Start` level |
| the `caches` and `ar_caches` test builders | phase B's call: they stay |
| `drum_mask_m` | the `_m` convention |
| padding of the scan inside burn-mamba | burn-stack's padding |

## Run directory

If a persisted config field or a record param changes, an old run directory
does not load. The next run needs a fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Lane tick, Io, Pre-song io, Start latent. burn-stack's
  glossary: Row, Padding, Class latent.
- The row writer and the row overlay (`src/song/note_sequence/`), the windows
  and their tail (`src/auto_regressive/train/`), the cleaner of the decode
  (`src/auto_regressive/generation/`, `src/sampling/`), and the decode asserts.
- Seams: "Aligned grid", "Heads and metrics" (the tail-fill test) and "Decode
  and generation" of `docs/agents/testing.md`.
