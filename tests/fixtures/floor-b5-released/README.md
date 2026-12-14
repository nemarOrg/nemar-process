# A floor stored at 1.0.0-b5 by the released image

`desc-nemarfloor_decisions.json` is the dataset decisions file of a `nemar-floor` `1.0.0-b5` product printed by the released image `ghcr.io/nemarorg/nemar-python:0.1.10-cpu` (built from nemarOrg/nemar-process tag `v0.1.10`, commit 8df99f0e8905f55a9aec446a50a761fd17616139, the first release with `RECIPE_VERSION = "1.0.0-b5"`), run under Docker on Linux x86-64 with `nemar-recipe run nemar-floor` on this repository's `tests/fixtures/eeg/dataset`.
The arguments were dataset `on007823` version `v1.0.0`, no `--source-commit`, the stand-in image digest `sha256:bbbb...` (64 `b`) and the run id `run-d6-fixture`.
SHA-256 `a1c06fa569a723ba18e1f21721579c536812eea59bd28205d5ff476daf85fe5f`.

The file is platform-bound: the replay holds the drift kernel's SHA-256 and the Zapline-plus factors byte for byte, and the same released code run on macOS (arm64) writes a different kernel and different factors.
An earlier copy made that way (SHA-256 `b3d30432...7178`, the bytes nemarOrg/nemar-cli holds in `test/fixtures/derivative-public-view/nemar-floor/`, card D6) replayed on macOS and was refused `replay_mismatch` on Linux CI.
This copy replays where production runs the recipes, on Linux, so the released case can fail on a Mac.
The plan hash is the same in both (`sha256:1626deae...455f`).

`tests/recipes/test_ica_from_floor.py` replays it with `nemar-ica` `1.0.0-b6` (`--floor-decisions`), beside a parent made by this code under the b5 label, so a change of the decisions format cannot pass on a synthetic parent alone.
This fixture was made with `eegprep@0.5.0+172b4d483ba64782a42a27fcc928162a39708db7` and supplies the proof for its `FLOOR_ENGINE_EQUIVALENTS` entry under [A floor from a declared-equivalent eegprep engine is admitted; the per-recording replay stays the guard](../../../docs/decisions/0002-floor-from-an-equivalent-eegprep-engine.md), so remaking it under the new pin would remove that proof.
