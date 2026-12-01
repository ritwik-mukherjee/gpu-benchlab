# Provenance commit map

Every published result records the commit of the benchmark code that produced it, in
`provenance.git_commit`. **None of those hashes is reachable from any branch of this
repository** any more, and none exists on the GitHub remote.

## Why

The repository's history was rewritten, and only the rewritten history is on GitHub.
The rewrite changed **authorship metadata only**: every rewritten commit has a tree hash identical to its
original, so the code at each commit is byte-for-byte the same. Changing the author
changes every commit hash, so the hashes stored in evidence no longer name a commit on
any branch.

Evidence files are immutable and are **not** edited to carry the new hashes. This table
is the bridge instead.

## How the mapping was established

For each recorded hash, the original commit object still existed in the local object
store (unreferenced). Its tree hash (`git rev-parse <old>^{tree}`) was matched against
every commit in `git log --all`; each matched exactly one current commit. Checked
2026-12-01.

```bash
git rev-parse <old>^{tree}
git log --all --format='%h %T' | grep <tree>
```

The unreferenced originals will eventually be removed by `git gc`. After that the
mapping can no longer be re-derived locally, which is why it is recorded here.

## Hashes recorded inside published evidence (`provenance.git_commit`)

| Recorded hash | Current commit | Occurrences | Where |
|---|---|---|---|
| `1f153b9` | `8d02620` | 10 | Phase 3: `ab/`, `single/` |
| `cd992a8` | `abe7b79` | 4 | Phase 4: correctness and CPU run |
| `62e35cf` | `bd78579` | 2 | Phase 5A: `pytorch/` checks |
| `dd221e0` | `996ce14` | 2 | Phase 5A: `pytorch/` checks |
| `21aa5c7` | `269f1d7` | 42 | Phase 5A: `runs/`, `ort/` |
| `9a1399e` | `fa0a73d` | 22 | Phase 5A: `runs/`, `ort/`, `pytorch/` |
| `f16bbd6` | `87b02eb` | 2 | Phase 5B: `ort-verify/` |
| `a02c94f` | `d7ee82a` | 40 | Phase 5B: `runs/` |
| `24afe32` | `f29550b` | 23 | Phase 6G: `runs/` (`git_dirty: true`), `correctness/`, `engine-provenance/` (`git_dirty: false`) |
| `867545b` | `67c5c43` | 2 | `examples/sample-output/` (simulated) |

"Occurrences" counts `"git_commit"` fields (a result stores it in more than one file)
across all JSON under `results/published/` and `examples/`.

## Hashes cited in documentation

| Cited hash | Current commit | Subject |
|---|---|---|
| `1f153b9` | `8d02620` | feat: add PyTorch backend with ResNet-50, CPU and CUDA paths |
| `ded3dea` | `a73bfde` | docs: add the Phase 5A GPU validation runbook and its procedures |
| `a02c94f` | `d7ee82a` | test: let the ORT backend's device-resident input be read back |
| `3ad58be` | `9eabbbc` | docs: plan Phase 6 TensorRT, and add the Stage 1 smoke test |
| `93bcc3c` | `db7ebd7` | fix: TensorRT sanity pass must fail when the device copy does not happen |
| `e514ded` | `48628cf` | fix: engine filenames kept only part of their identity, and the build was mis-phased |
| `077e036` | `14bc924` | fix: a missing CUDA device is unavailable for TensorRT too |
| `6ddd555` | `79c6437` | fix: harden TensorRT execution and engine cache identity |
| `24afe32` | `f29550b` | docs: verify CUDA 13 TensorRT dependency selection |
| `5679b98` | `2540440` | docs: document Phase 6G methodology and TensorRT smoke config |

Historical documents (ENGINEERING_LOG entries, ADRs, superseded plans, evidence READMEs)
keep the hashes they were written with.
