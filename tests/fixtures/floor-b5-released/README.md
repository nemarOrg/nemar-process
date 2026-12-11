# A floor stored at 1.0.0-b5 by released code

`desc-nemarfloor_decisions.json` is the dataset decisions file of a `nemar-floor` `1.0.0-b5` product written by released code: nemarOrg/nemar-process at tag `v0.1.10` (commit 8df99f0e8905f55a9aec446a50a761fd17616139, the source release of image 0.1.10, the first with `RECIPE_VERSION = "1.0.0-b5"`), run locally with `nemar-recipe run nemar-floor` on this repository's `tests/fixtures/eeg/dataset`, in the CPU environment.
The arguments were dataset `on007823` version `v1.0.0`, no `--source-commit`, the stand-in image digest `sha256:bbbb...` (64 `b`) and the run id `run-d6-fixture`.
It is byte for byte the copy nemarOrg/nemar-cli holds in `test/fixtures/derivative-public-view/nemar-floor/` (commit 8243dc007aeb2e06a9e8eaf8d11a31e3f776b602, card D6), SHA-256 `b3d30432842b5471f574ed6ebafaa1818af665485c91ed5b0ea5f2e4e1ff7178`.
It was not printed by the image itself.

`tests/recipes/test_ica_from_floor.py` replays it with `nemar-ica` `1.0.0-b6` (`--floor-decisions`), beside a parent made by this code under the b5 label, so a change of the decisions format cannot pass on a synthetic parent alone.
