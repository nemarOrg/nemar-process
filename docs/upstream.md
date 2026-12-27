# Upstream projects

This repository depends on two projects it does not own: eegprep (`sccn/eegprep`) and signalJourney (`signalJourney/signalJourney`).
The rule for both is the same: a gap is fixed upstream, never patched here, and anything this repository copies is copied byte for byte with its source recorded.

Abbreviations used here: JavaScript Object Notation (JSON), Python Package Index (PyPI), Secure Hash Algorithm 256 (SHA-256), random sample consensus (RANSAC), electroencephalography (EEG).

## signalJourney

**The packaging issue:** [signalJourney/signalJourney#6](https://github.com/signalJourney/signalJourney/issues/6), "Publish the validator to PyPI with the schema packaged" (filed 2026-11-04, released as `signalJourney` 0.2.0 on 2026-11-14).

The release is a wheel that packages its schema.
`Validator()` loads that schema through `importlib.resources`, raises `SchemaResolutionError` at construction for a `$ref` it cannot resolve, and logs on the logger `signaljourney_validator` instead of printing.
This repository therefore does two things:

1. installs the release, `signalJourney==0.2.0`, declared once in the dependency group `signaljourney` of `pyproject.toml` and shared by the `dev` and `runtime` groups (the distribution is `signalJourney`, the import package is `signaljourney_validator`, the command is `signaljourney-validate`);
2. keeps no copy of the schema and pins its tree digest instead: `recipes/nemar_process/sj.py` holds the constant `SIGNALJOURNEY_SCHEMA_TREE_SHA256`, the digest of the 37 files of `signaljourney_validator/schema/` in that release (`nemar_process.sj.tree_sha256`: the lines `<path> NUL <file sha256> LF`, in the order of the paths' components, hashed again).

`nemar_process.sj.validator()` computes the digest of the installed schema before it builds the validator, and raises `RuntimeError` when it differs from the constant or when the validator names no schema version, before any record is validated.
A record is therefore never validated against a schema this repository has not reviewed, whatever the lock or the environment holds.
It never prints: the validator's progress goes to its logger.

`tests/images/test_sj.py` pins all of it: the installed release is 0.2.0, the constant is the digest of the installed schema, a constant changed by one character refuses to start, and a changed, added, removed or renamed file is a different digest.
The same file compares the two example records of `tests/fixtures/sj/` with the release's own, byte for byte.
The constant was first recorded for the copy of commit 169c3261 that this release replaced, and the 37 files of the release are byte for byte the same as that copy, so no byte of the schema changed with the move.

### What the `nemar-floor` recipe needed from signalJourney

The recipe's records validate against the packaged schema, and three gaps in it are filed (phase 3, 2026-11-04).
Each is worked around inside the recipe, and the workaround is named beside the code.

| Issue | Gap | The workaround here |
|---|---|---|
| [signalJourney/signalJourney#7](https://github.com/signalJourney/signalJourney/issues/7) | no checksum (or size) on output and input targets that reference files | `extensions.nemar.outputs` and `inputs` carry the size and SHA-256 of every file |
| [signalJourney/signalJourney#8](https://github.com/signalJourney/signalJourney/issues/8) | the `nemar` extension namespace is an empty open object | `extensions.nemar` has two profiles, `recording` and `dataset` (see [recipes.md](recipes.md)) |
| [signalJourney/signalJourney#9](https://github.com/signalJourney/signalJourney/issues/9) | the validator accepts malformed timestamps, non-finite numbers and dangling references | `records.check` tests them (timestamps, references) and the writer refuses NaN and infinity |

### Moving the release

```bash
# 1. change the pin in the `signaljourney` group of pyproject.toml, then:
uv lock
uv sync --frozen
# 2. recompute the digest of the schema the new release packages:
PYTHONPATH=recipes uv run python -c "import importlib.resources as r; from nemar_process.sj import tree_sha256; print(tree_sha256(r.files('signaljourney_validator') / 'schema'))"
# 3. review what changed in the schema, in a checkout of signalJourney (tags v<old> and v<new>):
git diff v<old> v<new> -- src/signaljourney_validator/schema
# 4. change SIGNALJOURNEY_SCHEMA_TREE_SHA256 in recipes/nemar_process/sj.py to the digest of step 2, then:
uv run pytest tests/images
```

The pin, the lock, the reviewed schema difference and the constant move in the same pull request.
`uv lock` also rewrites the version line of `nemar-process` itself (`0.1.1-dev3` as `0.1.1.dev3`), which only the release bot changes (`docs/release.md`): put that one line back as it was.
A changed schema can change what a record needs, so look at `tests/recipes` (every record still validates) before the constant moves, and re-copy `tests/fixtures/sj/` from the new `schema/examples/` if the examples changed.

## eegprep

The recipes phases pin each eegprep function they use and file an upstream issue for every gap they find; their links belong here.
Where a recipe works around a gap, the code names the issue beside the workaround, and a fix upstream makes the workaround unnecessary.

**[sccn/eegprep#533](https://github.com/sccn/eegprep/issues/533)**, "clean_flatlines fails with AttributeError on a dataset loaded with an empty etc" (filed 2026-11-04, found while building the smoke fixture).
`clean_flatlines` of eegprep 0.5.0 raises `AttributeError: 'numpy.ndarray' object has no attribute 'get'` as soon as it removes a channel from a set that `pop_loadset` returned with an empty `etc`, because `update_clean_channel_mask` calls `.get` on `EEG["etc"]`.
`pop_saveset` writes an empty `etc` as an empty matrix and `pop_loadset` reads it back as an array, so the failure follows a plain save and load; setting `EEG["etc"] = {}` after loading avoids it.
The commit of `develop` the images pin (below) reads an empty `etc` back as a dictionary, so for a set the gap is closed there: the loader's repair (`common/io.py`) is a no-op for such a set and stays for 0.5.0 and for any other `etc` that is not a dictionary.
The smoke fixture is still written with a key in its `etc` (`scripts/make_smoke_fixture.py`, with a comment pointing here) because it must also load under 0.5.0, and a recipe that loads sets it did not write should still expect the failure on that release.

### The commit the images pin (`nemar-ica`, 2026-11-15)

No eegprep release holds pAMICA's `pop_runica(icatype='pamica')` (sccn/eegprep#617), the ASR state (#621) or eegprep-lean (#616, and #626 and #627 for its reader of a store's electrode positions): PyPI's newest is 0.5.0 (2026-11-04), and `develop` still says `0.5.0`.
The images therefore took eegprep from the merge commit of #617 on `develop`, `edf694c8344b9c4c68672eac3acf9a819f1462a8`, and every record, the engine stamp and `nemar-recipe version` named it (`0.5.0+edf694c8344b9c4c68672eac3acf9a819f1462a8`); since 2026-11-26 they take a later commit of `develop` (the next section).
A release that contains it moves the pin to that release, which drops the suffix and gives a new engine string.
Three behaviors of 0.5.0 that this repository's tests pinned have changed at that commit, and the tests were changed to say so:

- `pop_loadbv` and `pop_loadset` refuse a data or marker file named outside the file's directory (an absolute path or a `..`), with a `ValueError` that names the reference; 0.5.0 followed it. A symbolic link that leaves the dataset is still followed, so the recipes' own check stays.
- `pop_loadset` returns an empty `etc` as a dictionary (sccn/eegprep#533 is fixed for that case); the loader's repair of a non-dict `etc` stays, and its load step now records `etcNormalized` false for such a set where it recorded true.
- A set with no sampling rate raises a `ValueError` at load; it used to load and fail the first check after it with a `TypeError`.

One gap found by `nemar-ica`, filed upstream as sccn/eegprep issue 625 and never worked around: the Zarr reader in eegprep-lean (`to_eeg`) built label-only channel locations, and did not read the electrode positions, system and units that a store carries in its root attributes, so ICLabel could not classify a recording read from a store. Pull request 626 fixed it, pull request 627 then fixed three edge cases of that reading, and the images take eegprep-lean from its `develop` merge commit (`2736f99265f278ea9b9184a8b639a2e384f7859b`, which holds #626 and #616), so ICLabel classifies a recording read from a store that declares positions. That `pop_iclabel` raises a `ValueError` from `topoplot` ("no channel has a finite theta and radius") on channels with no locations is correct behavior, and a store that declares none, or whose unit or coordinate system the reader refuses, still ends at the pre-check `iclabel_locations` with the detail `iclabel_no_locations`.

### The move to the merge commit of #698 (`nemar-quality` 0.2.0, 2026-11-26)

`nemar-quality` 0.2.0 reports the mutual information reduction through `eeg_mir` (sccn/eegprep#698, the upstream-first rule), so the images take eegprep from that pull request's merge commit on `develop`, `871bc7f8a03b6d925330c598e8dcd18b835614d3` (`0.5.0+871bc7f8a03b6d925330c598e8dcd18b835614d3`); eegprep-lean stays at its own pin.
The move brings every change merged since `edf694c8`; these change what the recipes do, and the tests were changed to say so:

- ICLabel runs its packaged network as ONNX through onnxruntime (sccn/eegprep#386), not torch: the `iclabel` extra is added (without it `pop_iclabel` raises `ImportError`), `netICL.mat` is no longer installed, and the record names the file eegprep says ran (`network`, `iclabel.onnx`) with its SHA-256.
  The probabilities differ from the torch network's by float32 rounding (at most about 1e-6 on eegprep's evaluation set), so an ICLabel probability can move in its sixth decimal and a near tie can change its dominant class.
  The ONNX session takes onnxruntime's default thread count, outside the recipe's thread pin (eegprep builds it with no session options), and nemar-ica's runner file says so (`iclabel.onnxruntime_threads`); on one machine its output was bit-identical at 1, 2, 4 and 8 threads.
  onnxruntime is pinned (`onnxruntime==1.32.0`, beside `pamica`), stamped in every record's engine (`determinism.OPTIONAL_ENGINES`) and stood for by nemar-ica's recipe version (`steps.ONNXRUNTIME_VERSION`).
  [sccn/eegprep#763](https://github.com/sccn/eegprep/issues/763) asks for a thread count, or `SessionOptions`, on the ICLabel session, and for a public way to read what it was built with.
- `pop_load_frombids` reads a frame by the orientation the BIDS coordinate-systems appendix gives it (sccn/eegprep#693, fixing #692): `CTF`, `4DBti` and `KitYokogawa` positions are no longer turned, so nemar-ica's withholding of them (`frame_rotated`, nemarOrg/nemar-process#94) is gone, and a frame eegprep's table does not list (`Other`, `ACPC`, a name BIDS does not define, a coordsystem that names none) gives no positions at all, where it was read as right-anterior-superior: such a recording takes the floor's no-locations branch and, unless its data file carries positions, fails nemar-ica's `iclabel_locations` check with `iclabel_frame_unoriented` (the owner's ruling, 2026-11-26: it fails closed, and placing such channels by name is a follow-up, [nemarOrg/nemar-process#102](https://github.com/nemarOrg/nemar-process/issues/102)).
- `clean_channels` takes the RANSAC seed as an argument (sccn/eegprep#605, closing #540) whose default, 5489, draws as before; it needs more than half of the channels located, counts a NaN coordinate as located (#650) and refuses identical, collinear or non-finite positions with a `ValueError` (#609).
  The floor's guard now asks for more than half (exactly half takes the no-locations branch) and hands RANSAC the channels it counts as unlocated with no position, so neither change fails a recording; a nearly collinear montage that passes the guard's rank test can still be refused by eegprep (`step_failed` at `bad_channels`).
- `runamica15` writes `min_dll` and `min_grad_norm` as real numbers (sccn/eegprep#680), so the `amica15` binary's convergence stops now fire and a binary fit can stop before `max_iter`.
- `pop_reref` computes the average reference in float64 as `data - mean` (sccn/eegprep#606), which differs from the old product in the last bits (about 1e-13 µV), so a decomposition is not bit-identical to one at the old pin.
- `clean_asr` raises `ASRCalibrationError` when the clean reference gives only two or three RMS windows (sccn/eegprep#655), which ends such a recording at `asr` (`step_failed`) where the old pin calibrated on them.
- `pop_runica` with pAMICA checks the thread pools before the fit and raises a `RuntimeError` when a pool runs another count than asked (sccn/eegprep#641, #648); the recipe's pin passes it.
- pAMICA's record (`etc.pamica`, which nemar-ica's `pamica` block copies whole) gains the rejection's account, `rejection_passes`, `n_good_samples` and `n_rejected_samples`, and leaves out `best_ll` and `best_iter` when the rejection is on (sccn/eegprep#674, closing #671); the rejection is off, so the record holds both, and turning it on needs the record's top-level copy of them changed.
- `clean_windows`, and ASR's choice of its calibration reference, score a channel whose RMS is the same in every window (a zero-scale channel) as +inf, as EEGLAB does (sccn/eegprep#649); the floor removes flat channels before them, so this reaches only a constant channel flat-line detection kept.
- `topoplot` merges near-coincident sensors (sccn/eegprep#672), so ICLabel's features move in the last bits and coincident sensors no longer give NaN probabilities; a recording with a single located position now fails `iclabel_locations`.
- An EDF or BDF annotation with blank text becomes a `boundary` event (sccn/eegprep#673), at which `pop_eegfiltnew` filters each side apart.

`compute_spectra` had no `detrend` argument at this commit (sccn/eegprep#689); it has one since the move to sccn/eegprep#1061 below.

### The move to the commit of #832 (ASR's reconstruction, 2026-11-28)

ASR could blow up a sound recording in `nemar-ica`, so the images take eegprep from the `develop` commit of sccn/eegprep#832, `4df5bbe8cd4adcdcc9e1235b59d05854338778f4` (`0.5.0+4df5bbe8cd4adcdcc9e1235b59d05854338778f4`); eegprep-lean stays at its own pin.
At an update that rejects some directions, ASR builds its reconstruction as `M * pinv(keep .* (V' * M)) * V'` (`asr_process.m` line 176), and the rejected rows of `keep .* (V' * M)` are zero, so their singular values are 0 in exact arithmetic.
With some LAPACK builds, the OpenBLAS of NumPy's wheels among them (the images use it), the singular value of such a row came out just above pinv's cutoff, `max(m, n) * eps(s_max)`, and pinv inverted it:
that update's reconstruction had a 2-norm of about 1e13 where a sound one stays at most 16.5, and the repaired data reached about 1e15 µV.
On a public dataset of 240 recordings, 8 had such an update (about one update in 7,450, so a longer recording meets it more often).
`nemar-ica` ended them `step_failed` at `asr` with `asr_unstable`, its check on ASR's output (`steps.ASR_GAIN_LIMIT`); before that check they ended at `ica` with a `ValueError` from `eeg_pvaf`, because the burst left the decomposition input a numerical rank of 1 or 2.
sccn/eegprep#832 pseudo-inverts only the kept rows, the same matrix in exact arithmetic, for both ASR variants.

`test_an_update_whose_rejected_row_pinv_would_invert_stays_bounded_through_the_recipes_asr` (`tests/recipes/test_nemar_ica.py`) runs the recipe's ASR call on a synthetic recording of 27 channels whose bursts each make ASR reject one direction.
With the OpenBLAS of NumPy's macOS arm64 wheel, 20 of its updates have a zero row's singular value above the cutoff: the call failed `asr_unstable` at `871bc7f8` (largest reconstruction norm 5.9e13) and returns at this commit (largest norm 2.7).
Where the LAPACK computes such a value well under the cutoff (Apple's Accelerate, NumPy's default on arm64 macOS, at most 0.14 of it), the case cannot arise and the test is skipped with that reason.
CI's recipe shard matrix (Linux x86-64, NumPy's OpenBLAS wheel) runs it.
Check the shard summaries for skips: only the two network tests are expected to skip.
The required `recipes` job checks the matrix result and the combined coverage.
sccn/eegprep#832's own tests hold the kept-rows form to the closed form `B' (B B')^-1` of the kept rows `B` on any LAPACK.
The first recording that showed the fault, read from the public Zarr copy on the CPU with that OpenBLAS (60 iterations), ends `asr_unstable` at `871bc7f8` and succeeds at this commit with the rank it asks for.
The check on ASR's output and `rank_collapsed` stay: they read the data and change nothing.

The move also brings the other commits merged since `871bc7f8`.
Most change the graphical interface, readers the recipes do not use, help pages and tests; these reach a recipe:

- At an update that rejects a direction, the reconstruction is computed from the kept rows, so where the old form was sound the matrix still differs in its last bits (within 1e-12 of it), and so do ASR's repaired data and everything `nemar-ica` derives from them: a decomposition is not bit-identical to one at the old pin.
  On the views fixture (`tests/fixtures/ica-views`, five iterations) the sphere moved by at most 4e-11 of its values and the ICLabel probabilities by at most 1e-6.
- `topoplot`, which ICLabel maps each component with, places a channel only when its theta and radius are each one finite number (a one-element array is read as its value), and leaves out every other channel before it scales the head, as EEGLAB's `readlocs` does (sccn/eegprep#697, which also checks its options against a list and draws `emarker` and `emarker2`; ICLabel and the recipe's pre-check pass only `noplot` and `gridscale`).
  Up to `871bc7f8` a channel with a `theta` field was kept among the channels mapped whatever the field held: an array, empty or of one element, and a NaN were all read as NaN.
  So a channel held as one-element arrays was never placed, and a first channel whose theta or radius is not one finite number set the plotting and interpolation radii to 1 and drew another map.
  The loaders give a located channel plain numbers and a channel with no position an empty array in each field (`pop_loadset` an empty 0 by 0 array, measured on a set `pop_saveset` wrote; `pop_load_frombids` and eegprep-lean's `to_eeg` an empty vector), and the floor clears a channel it counts as unlocated to the same (`qc.unlocated_cleared`).
  For the recipes, the maps therefore change where the first decomposed channel's theta or radius is not one finite number, beyond the last-bit movement every recording's probabilities take from the ASR change above; there ICLabel's top class, and with it nemar-quality's share of brain components, can change.
  `test_a_first_channel_with_no_position_adds_nothing_to_iclabels_scalp_maps` (`tests/recipes/test_nemar_ica_views.py`) holds the maps to those of the located channels alone, and it fails at `871bc7f8`.
- `pop_loadset` reads an empty text field (`setname`, `subject`, `group`, `condition`, `comments`) as `''` where it gave an empty array (sccn/eegprep#768), and maps the data file to memory only when `memmap` asks for it, no longer by a stored preference (#719); the recipes read none of those fields and pass no `memmap`.
- `compute_spectra` takes a keyword `freqfac` whose default, 1, computes as before (#697); the recipes pass none, and the plan records only the five defaults it named before.
- `clean_windows` words its "too few windows" `ValueError` differently (#667); a record keeps only an exception's class name.

None of them moved a byte of the floor's products: its golden decisions are unchanged, and the floor fixture's whole product tree, run at both commits with one NumPy, differs only in eegprep's version text, the digests of the records that hold it and the clocks.
`nemar-ica`'s recipe version stays: the engine names eegprep's commit, and so does the derivative key, while `RECIPE_VERSION` stands for the recipe's constants and the pins `nemar_ica/steps.py` lists, which do not include eegprep's.
`pop_loadbv` now always creates an event's `visible` field (#802), the MNE-based import strips an `EEG ` label prefix (#749) and `pop_biosig` reads BDF status triggers (#748), and none of it reaches the recipes: `pop_load_frombids` reads BrainVision, EDF and BDF through NEO, which did not change, and `pop_importbids` (#720, #780) is not called.

### The move to #1061 (Zapline-plus, 2026-12-01; its merge commit, 2026-12-02)

`nemar-floor` removes line noise with Zapline-plus (nemarOrg/nemar-process#142, docs/recipes.md "The line-noise step: Zapline-plus"), which eegprep has since sccn/eegprep#1061: the port of the EEGLAB plugin (`clean_data_with_zapline_plus`, `pop_zapline_plus`, `zapline_plus`) and `zapline_plus_apply`, which applies a fitted report's filters without fitting, with its MATLAB parity measured at about 1e-14 on five cases.
The images first took eegprep from the head of the pull request's branch, `a38e07bdcede5caa65ebd247930169c910c708cb` (2026-12-01), and now take it from the `develop` merge commit of #1061, `172b4d483ba64782a42a27fcc928162a39708db7` (`0.5.0+172b4d483ba64782a42a27fcc928162a39708db7`); eegprep-lean stays at its own pin, and `uv lock --check` passes with only the eegprep line moved.
The merge commit is a new engine string, so nemar-cli's `RECIPE_ENGINE` and the image pin move with it.
The floor reads Zapline-plus's option defaults from the signature of `run_zapline_plus`, in the plugin's module `eegprep.plugins.zapline_plus.clean_data_with_zapline_plus`, which `zapline_plus` passes its options to; it is not in the package's exports, and a change of a default there changes the floor's recorded parameters and plan hash, so it shows.
At the pinned commit the report gives each chunk's filter as its two low-rank factors, `unmixing` (components by channels) and `mixing` (channels by components), which the fit applies itself, and `zapline_plus_apply` applies a report of factors the same way, bit for bit; the floor stores the factors as reported (`nemar_floor/linenoise.py`), `2 * C * k` values a chunk in place of the whole `C * C` matrix, with no numerics of its own.
The port also has an opt-in extra pass, `extra_pass_db` (an EEGPrep extension; `None` is the MATLAB plugin's behavior and gives the same bytes as before it): after the plugin's own cleaning, each frequency whose excess is still above the threshold is fitted and cleaned once more, as a further stage with its own factors that `zapline_plus_apply` replays in order, and `analyticsResults` gains `stageFrequencies`, `stagePasses`, `excessDbBeforeExtraPass` and `excessDbFinal`. The floor sets it to 3 dB and records all of it (docs/recipes.md).
eegprep's `THIRD_PARTY_NOTICES.md` states the license of the NoiseTools functions the port follows: Zapline-plus's MIT License (relicensed 2026-11-30) covers them, as it does the whole plugin.

Between the branch head and the merge commit, #1061 changed its interface in three ways, and the floor follows them:

- `zapline_plus`'s frequency argument is named `noisefreqs`, as in MATLAB, where it was `fline`; the floor passes it by position, and `run_zapline_plus` already named it `noisefreqs`, so neither the call nor the recorded parameters change. `pop_zapline_plus` writes an empty dialog frequency as `'noisefreqs', []` in its history; the recipes do not call it.
- A chunk of `report["filters"]` no longer carries `projector`, the channels-by-channels product of its factors: only `unmixing` and `mixing` remain, and `zapline_plus_apply` refuses a chunk that removes components without both. The floor stored the factors alone already (`lowrank_factors_float64le_base64`, unchanged); it no longer adds an unused `projector` key to the chunks it hands `zapline_plus_apply`.
- Docstrings, test imports and the notices moved; no numerics did.

The other `develop` commits the merge brings change the graphical interface and the `pop_rejchan` dialog's text, which no recipe calls.

Together the two moves bring the commits on `develop` between `4df5bbe8` and the merge commit `172b4d48`: 339 commits, every commit and not only merges, as counted by `gh api repos/sccn/eegprep/compare/4df5bbe8...172b4d48 --jq .ahead_by` (301 of them were already in the branch head `a38e07bd`, and the move to the merge commit adds 38), most of them the graphical interface, readers the recipes do not use, help pages and tests; these reach a recipe:

- `compute_spectra` takes `detrend` (`False`, `"constant"` or `"linear"`, sccn/eegprep#689, merged as #690), passed to SciPy's `welch` for each window; its default, `False`, computes as before, and the line-noise measurement records only the five defaults it named before.
  `test_compute_spectra_detrends_each_window_by_its_mean_when_asked` (`tests/recipes/test_quality_plugins.py`), the strict expected failure that waited for it, now passes and is an ordinary test; nemar-spectrum still cuts and detrends its windows itself, and moving it onto `detrend` is a version of that plugin (nemarOrg/nemar-process#149).
- ASR's covariance in `asr_process_r` is taken with `finite_matmul` in place of `@`, the same product for finite data.
- `pop_load_frombids` decodes EDF and BDF itself ("Read BIDS EDF and BDF without BioSig", then "Read gapless EDF+D without MNE"), with BioSig's calibration stored as float32 before the floor's float64 cast; an EDF+D or BDF+D with gaps goes to MNE through `pop_mneio`.
  The floor's fixture loads to the same decisions (its golden files did not move with the pin), but two crafted files read differently: a header that declares one record over a file that holds two now loads one record (MNE loaded two), and a header whose length field is wrong now loads (MNE refused it).
  The header check (`common/headers.py`) still counts the larger of the declared and held records, so the limit stays a bound whichever reader reads the file; `tests/recipes/test_headers.py` and `tests/recipes/test_loader.py` hold the new reader's behavior.

The floor's golden files moved with Zapline-plus (docs/recipes.md), not with this move: before Zapline-plus was put in, the floor's golden decisions, gate I1 and its step and line-noise tests passed at the new commit unchanged.

### The move to #1139 (pAMICA's log-likelihood history, 2026-12-07)

`eeg_pamica` read the fitted model's whole log-likelihood history to compute `iterations`, `best_ll` and `best_iter`, and then dropped it, so a fit that ended at `max_iter` could not say whether it was still improving (sccn/eegprep#1137).
sccn/eegprep#1139, which closes it, keeps it: `EEG['etc']['pamica']['ll_history']` is the history as float64, one value an iteration, 0-based like `best_iter`, so with the rejection off (as `nemar-ica` runs it) `ll_history[best_iter]` is `best_ll`.
The images take eegprep from the `develop` merge commit of #1139, `4e98308309cce706970d890834a763eadae7dca1` (`0.5.0+4e98308309cce706970d890834a763eadae7dca1`); eegprep-lean stays at its own pin, `2736f992`, and `uv lock --check` passes with only the eegprep lines moved.
The `pamica` block is `EEG['etc']['pamica']` copied whole, so the history reaches `_ica.json` and the recording's record with no change of the recipe's code or version (docs/recipes.md, "What a change stands for").
On the repository's EEG fixture the four matrices, the sphere, `_components.tsv`, `_icclasses.json` and the spectrum are byte-identical at both commits, and `_ica.json` differs only by `pamica.ll_history` and the commit text.
The history adds about 28 bytes an iteration to `_ica.json` and about 32 to the record (indented JSON), about 0.13 MB at 4000 iterations and 0.26 MB at 8000, well inside the record's limit of 4 MiB; the dataset record, the recordings table and the `dataQuality` document do not carry the `pamica` block.

The move brings the commits on `develop` between `172b4d48` and `4e983083`: 462 commits, every commit and not only merges (`gh api repos/sccn/eegprep/compare/172b4d48...4e983083 --jq .ahead_by`; 60 merges on `develop`'s first-parent line; behind by 0), most of them the graphical interface, readers the recipes do not use, help pages and tests.
Unchanged at both commits, every module a recipe computes with: the ICLabel and Zapline-plus plugins; `clean_asr`, `clean_windows`, `clean_channels`, `clean_channels_nolocs`, `clean_flatlines`, `clean_drifts`, `asr_state` and `clean_rawdata/private`; `spectopo.py` (`compute_spectra`); `topoplot`; `_ica_utils.py`; `pop_runica`; `eeg_pvaf`; `eeg_mir`; `pop_reref`; `pop_load_frombids.py` and the BIDS modules it imports (`bids`, `coords`, `montage`, `raw`, `sidecar`); `miscfunc/misc.py`; and `packages/eegprep-lean`.
These changed and reach a recipe:

1. `eeg_pamica`: `ll_history` (#1139), in `nemar-ica` only; nothing else in the module changed.
2. `EEG_BIDS/edf_bdf.read_edf_bdf` (sccn/eegprep#868 with #1067), which `pop_load_frombids` uses for every EDF and BDF file, in both recipes:
   with no `Status` channel, a last channel whose label matches `status|trig|event|marker|^sti` and that holds at most 20 values in its first 100 samples and at most 1000 overall becomes events and is removed, as EEGLAB's `biosig2eeglab` does;
   an `EDF+D` or `BDF+D` file with gaps is joined natively with one boundary event a gap, where it went to MNE through `pop_mneio`;
   channels at mixed rates are repeated up to their common rate, where the reader raised;
   a file holding fewer records than announced is read to its last complete record, where it raised, and an announced count of 0 reads every record;
   the data start at the header-length field;
   annotations are parsed one record at a time, and BDF `Status` words are decoded from the records already read.
   The mixed rates and the short files turn recordings that failed to load into processed ones; the event channel drops one channel from the data (a BIDS `channels.tsv` row is matched by label, and a missing one is skipped with a warning).
   The repository's EEG fixture is none of these: a plain EDF of 22 signals, a 5888-byte header, 47 records of 6 s, its last channel `ECG`.
3. `eeg_checkset` (called by `pop_load_frombids` and on the Zarr input) fills the `reject` and `stats` defaults, normalizes `session`, `run`, `urchanlocs`, `urevent`, the descriptions and `icachansind`, and matches `nbchan`, `pnts` and `trials` to the data's shape: fields only, no sample.
4. `pop_loadset` (the `.set` input) and `eeg_emptyset`: an empty history loads as text, and field types follow EEGLAB (through the new helpers `_matlab_fields` and `_file_io`): fields only.
5. `pop_select`: the removed-channel bookkeeping when `chanlocs` is shorter than the data, and a point-range branch no recipe calls.
   The signatures of `pop_loadset`, `pop_select` and `eeg_checkset` did not change, and the plan leaves out the engine (`common/plan.py`), so the plan hashes do not move.
6. `clean_artifacts`, which no recipe calls: when ASR leaves no unchanged stretch, nothing is rejected, as in EEGLAB.
   `common/qc.py` mirrors only that function's rule for a sample ASR changed (a summed change across the channels of at least 1e-8 µV), which did not change, so `asrBurstFraction` does not move.
7. eegprep's `pyproject.toml`: the floors of the `biosig` extra and of IPython (the console extra and the dev group), neither of which the runtime group installs; eegprep's version stays `0.5.0`.

The floor's golden decisions on the fixture did not move.
sccn/eegprep#1141, the fix of sccn/eegprep#1140 (eegprep's AMICA paths return components without EEGLAB's RMS scaling), is not at this commit; the recipe scales them itself (docs/recipes.md, "The components' scale").

### The move to `develop` at 67ee52f (eegprep's own RMS scaling, 2026-12-14)

The images take eegprep from `develop` at `67ee52f33b7566f96b15b3549a1a0949cf9f1e51`, the merge of sccn/eegprep#1171 (2026-12-10) and `develop`'s head on 2026-12-14 (`git ls-remote https://github.com/sccn/eegprep refs/heads/develop`), so every floor and ICA product re-keys once, with the image that releases it, and not again for the scaling.
eegprep's own version moved in the range, from `0.5.0` to `0.6.0` (sccn/eegprep#1135, the version plugins name), which no PyPI release is (the latest is `0.5.0`), so the engine reads `eegprep@0.6.0+67ee52f33b7566f96b15b3549a1a0949cf9f1e51` (docs/recipes.md, "eegprep's version text").
eegprep-lean stays at its own pin, `2736f992`, which still says `0.5.0`, and `uv lock --check` passes with only the eegprep lines moved; eegprep's dependencies and the extras the runtime group takes did not change.

The move brings the commits on `develop` between `4e983083` and `67ee52f3`: 111 commits, every commit and not only merges (`gh api repos/sccn/eegprep/compare/4e983083...67ee52f3 --jq .ahead_by`; behind by 0; 35 of them merge commits), landed as 24 pull requests on `develop`'s first-parent line (14 merge commits and 10 squashed ones).
None is a change of speed.
Unchanged at both commits, every module a recipe computes with but the five named below: the ICLabel and Zapline-plus plugins; `clean_asr`, `clean_channels`, `clean_channels_nolocs`, `clean_flatlines`, `clean_drifts`, `clean_artifacts`, `asr_state` and `clean_rawdata/private`; `spectopo.py` (`compute_spectra`); `topoplot`; `_ica_utils.py` (`scale_ica_to_rms_microvolt` itself); `pop_runica`, `eeg_runica` and `eeg_picard`; `runamica.py`; `eeg_pvaf`; `eeg_mir`; `eeg_eegrej`; `pop_loadset` and `pop_saveset`; the BIDS modules `pop_load_frombids` reads with (`bids`, `coords`, `montage`, `raw`, `sidecar`); `miscfunc/misc.py`; and eegprep-lean's code (only its version text moved in the tree, and the pin does not take it).

These changed and reach a recipe:

1. `eeg_pamica` and `eeg_amica` (sccn/eegprep#1141, commits `1ec5e86f`, `0c95dde6` and `d17c86d7`, closing sccn/eegprep#1140), in `nemar-ica` only: both, and `load_amica_model`, now end with `scale_ica_to_rms_microvolt(finalize_ica_fields(...))`, as `eeg_runica` and `eeg_picard` already did, so every fit `pop_runica` returns has unit-RMS mixing columns and keeps the weights and the sphere it was given in `etc.icaweights_beforerms` and `etc.icasphere_beforerms`; the rest of the commits document how to recover pAMICA's own unmixing and type the settings of a replay.
   The recipe stops calling the function after the fit and only checks the scale (docs/recipes.md, "The components' scale"), so the components are scaled once, as before, and `etc.icaweights_beforerms` holds the unscaled weights, where a second call left the scaled ones; `component_scale` gains `applied_by`, which moves `nemar-ica`'s plan hash and no recipe version.
2. `eeg_checkset` (sccn/eegprep#1144, `aa2bc207`): it scales a decomposition to RMS 1 only when the activations are empty or not sized to the weights and the data (EEGLAB's `eeg_checkset.m:1013`), where it scaled every call; `pop_reref` empties the activations when it rewrites a decomposition, so they are recomputed.
   In the recipes `eeg_checkset` runs on loaded data with no decomposition (`pop_load_frombids`, the Zarr input), where nothing changes; after `nemar-ica`'s fit it can no longer scale an already scaled fit again and overwrite the copy of the weights before the scaling.
   `nemar-ica` re-references before the fit, so `pop_reref`'s decomposition branch is not reached.
   The same pull request scales `eeg_mne2eeg_epochs`'s decomposition, which no recipe calls.
3. `clean_windows` (sccn/eegprep#1171, `34e8135a`): a kept run that is only the first or only the last sample is removed from the returned dataset, as EEGLAB's `pop_select` does; the returned sample mask is unchanged and still marks it kept.
   `nemar-floor` (and `nemar-ica`'s floor, in the job or replayed) keeps the mask and discards the returned dataset (`nemar_floor/pipeline.py`, step 8), so no decision, table or mask moves.
   `vis_artifacts`, changed with it, is a plot no recipe calls.
4. `pop_select` (sccn/eegprep#1132, `e22c7e30`): a removal range given by points or times that starts after the last sample is dropped with a warning, and a time range is clamped to the end with EEGLAB's round-off tolerance.
   The recipes call `pop_select` only with channels (types, `channel=` or `nochannel=`), never a point or time range, so the branch is not reached.
5. The EDF and BDF reader (sccn/eegprep#1132): `read_edf_bdf`, which `pop_load_frombids` uses for every EDF and BDF file, is split into `_open_edf_bdf`, `_record_gaps` and `_add_gap_boundaries` so that `pop_biosig` can add the boundaries of an `EDF+D` or `BDF+D` file too; `read_edf_bdf` reads the same samples and events (a gap's boundary latency lies inside the data for every record it can follow, so the new bound drops none).
   `pop_biosig`, which gains them, is not called by any recipe.

The rest reach no recipe:

- The plugin framework (sccn/eegprep#1135, #1136): manifest-declared plugins installed, checked and removed from a manager, the packaged extension catalog removed (with the `resources/**/*.json` package data, which held only that catalog), the version `0.6.0`, and `import eegprep` resolving a name it does not export from the manifests of installed plugins (the image installs none, and every name the recipes use is one eegprep exports).
- The console and the graphical interface (#1134, #1138, #1148, #1150, #1152, #1156, #1162, #1166, #1167, #1168, #1169, #1172, #1176, #1177): live log streaming, history replay and `pop_runscript`, STUDY menus and pages, `pop_chanplot`, `pop_precomp`, dialogs, the `eegplot` slider.
- STUDY computation (#1164, #1174): `std_precomp` matches channels by label across datasets, logs its progress, and refuses duplicate labels; no recipe builds a STUDY.
- Plots (#1160, #1178): `headplot` and `erpimage`.
- Tests, help pages and the changelog, and the pinned EEGLAB test reference (#1132).

The floor's golden decisions and plan hashes did not move, and no test of the floor or of the readers changed with the move.
By the owner's decision of 2026-12-14, `floor_source.FLOOR_ENGINE_EQUIVALENTS` declares `eegprep@0.6.0+67ee52f3...` equivalent to `eegprep@0.5.0+172b4d48...`, as it declared `4e983083`, so the floors production stored under image 0.1.10 stay usable; the released `1.0.0-b5` floor's replay on Linux x86-64 in CI is the entry's proof ([ADR 0002](decisions/0002-floor-from-an-equivalent-eegprep-engine.md)).

### Gaps found by the `nemar-floor` recipe (phase 3, 2026-11-04 and 2026-11-05)

Every reproduction was run against eegprep 0.5.0; the first and the eighth were also read on the `develop` branch of the same day.
Public wording only: "a processing pipeline wants X".

| Issue | Gap | What the recipe does meanwhile |
|---|---|---|
| [sccn/eegprep#533](https://github.com/sccn/eegprep/issues/533) (a comment adds the other failures) | an `etc` that is empty after a save and load is an array, and `clean_drifts`, `clean_windows`, `clean_flatlines`, `clean_channels`, `clean_channels_nolocs` and `pop_load_frombids` of a set all fail on it | the loader replaces a non-dict `etc` with `{}` and drops stale cleaning keys (`common/io.py`) |
| [sccn/eegprep#534](https://github.com/sccn/eegprep/issues/534) | no adaptive line-noise removal (no ZapLine, no CleanLine) | closed by the Zapline-plus port, sccn/eegprep#1061, whose merge commit the images pin (above); the floor's line-noise step is Zapline-plus since `1.0.0-b3`, in place of the fixed band-stops through `pop_eegfiltnew` |
| [sccn/eegprep#535](https://github.com/sccn/eegprep/issues/535) (a comment adds `clean_flatlines`) | `clean_channels`, `clean_channels_nolocs` and `clean_windows` return the result and not what they measured, and the two channel functions return different shapes; `clean_flatlines` removes nothing when every channel has a flat portion and says so only in a log, with no mask | masks only; the table has no per-channel score, no per-window z-score and no per-criterion reason; the floor listens to the `clean_flatlines` log warning and fails a recording with every channel flat (`all_channels_flat`) |
| not filed yet (nemarOrg/nemar-process#221) | `clean_flatlines` cannot tell a flat stretch channels share, such as a dropout, from flat channels: one that every channel shares makes it remove nothing, and one that all but a few share makes it remove all but those few, for the whole recording; `clean_windows` fits its thresholds with the stretch's windows among the rest, and with a stretch of a fifth of the recording finds no window good; `clean_channels` and `clean_channels_nolocs` count its windows against a channel, or against the share a bad one failed | the floor finds the stretches every channel or at least six tenths of them share and the dead channels itself (`pipeline.flat_stretches`, `pipeline.shared_flat`), and calls `clean_flatlines` on each side of the stretches and the other three on a copy without them ([recipes.md](recipes.md), "The flat-line rule") |
| [sccn/eegprep#536](https://github.com/sccn/eegprep/issues/536) | no public spectrum or line-noise helper and no robust-amplitude helper | `common/qc.py` calls `compute_spectra` and does NumPy arithmetic on its output |
| [sccn/eegprep#537](https://github.com/sccn/eegprep/issues/537) | `pop_eegfiltnew` does not expose the filter design it applied | nothing since `1.0.0-b3`: the floor applies no band-stop, and `common/plan.py` no longer reads the design function |
| [sccn/eegprep#538](https://github.com/sccn/eegprep/issues/538) | `pop_load_frombids` leaves `None` in channel fields that `pop_saveset` cannot write | none needed (a recipe never saves a set); test code avoids saving what the loader returns |
| [sccn/eegprep#539](https://github.com/sccn/eegprep/issues/539) | `clean_channels` accepts degenerate channel locations and silently removes a large part of the channels | a rank test of the position vectors in `common/qc.py` before the call, with NumPy's default tolerance (see below) |
| [sccn/eegprep#540](https://github.com/sccn/eegprep/issues/540) | the RANSAC seed (5489) is hardcoded in `clean_channels` | fixed by sccn/eegprep#605 (a `seed` argument whose default is 5489); the floor passes none, so the record states the default as an engine seed and a test compares it with `clean_channels`'s default |
| [sccn/eegprep#541](https://github.com/sccn/eegprep/issues/541) | the cleaning steps differ in whether they mutate their input or return a copy | every step rebinds its working copy and never relies on the answer |
| [sccn/eegprep#561](https://github.com/sccn/eegprep/issues/561) | `pop_loadbv` and `pop_loadset` read the file a header names wherever it is: an absolute path, a `..` or a sub-directory for a BrainVision `DataFile` or `MarkerFile`, an absolute `data` or `datfile` for a set | `common/headers.py` reads the header first and refuses any recording that names a file other than its own companions, or whose files lead outside the dataset directory through a link (`load_failed`, detail `external_reference`); `tests/recipes/test_headers.py` pins what eegprep alone does, so a fix upstream shows |

### Gaps found by the `nemar-ica` recipe (phase PZ, 2026-11-23)

| Issue | Gap | What the recipe does meanwhile |
|---|---|---|
| [sccn/eegprep#669](https://github.com/sccn/eegprep/issues/669) | eegprep-lean's `to_eeg` set no channel type, though the store states one per row | closed at the pin since 2026-12-26: `to_eeg` types each row, but in its own text (`n/a` is no type, a type is stripped) and with fewer words for no type than the recipe (`none` is a type to it), and the record and its digest keep the store's text, so `common/zarr_input.py` still reads the group's metadata again, hands the reader a blank for every word for no type (`reader_types`) and records the store's text (`apply_types`) |
| [sccn/eegprep#671](https://github.com/sccn/eegprep/issues/671) | `pop_runica(icatype='pamica')` does not return pAMICA's good-sample set, so a fit with sample rejection on cannot say how many samples it dropped | closed by sccn/eegprep#674, at the pin since 2026-11-26: `etc.pamica`, which the `pamica` block copies whole, holds `rejection_passes`, `n_good_samples` and `n_rejected_samples`, and leaves out `best_ll` and `best_iter` when the rejection is on; AMICA's rejection stays off (the owner's choice), so nothing is dropped, and turning it on needs the record's top-level copy of `best_ll` and `best_iter` changed |
| [sccn/eegprep#680](https://github.com/sccn/eegprep/issues/680) | `runamica._write_param_file` writes a float outside its scientific-format list with `%f`, so `min_dll=1e-9` and `min_grad_norm=1e-7` reach the `amica15` binary as `0.000000` and its convergence stops are inert | fixed at the pin since 2026-11-26 (`develop` commit `d0dea04e`, the issue still open): the binary reads the values as passed, which `test_the_binary_reads_amicas_convergence_thresholds_as_passed` now holds; the end-to-end run still caps the binary's leg, as a bound on its time |
| [sccn/eegprep#684](https://github.com/sccn/eegprep/issues/684) | `clean_asr` returns the repaired data and its state, not which samples its repair changed | `common/qc.py` (`asr_repaired`) applies eegprep's own rule from `clean_artifacts` to the data before and after: a sample whose summed change across the channels is at least 1e-8 µV; `asrBurstFraction` is the share of those samples |
| [sccn/eegprep#689](https://github.com/sccn/eegprep/issues/689) | `compute_spectra` calls `welch` with `detrend=False` (EEGLAB's `spectopo` does) and takes no argument to change it, and it lives in `spectopo.py`, which imports matplotlib | `plugins/nemar_spectrum` (`mean_power`) cuts Welch's windows itself, takes out each window's mean, and hands each window to `compute_spectra` as one epoch; the tests hold every cell to scipy's `welch(detrend="constant")`, and `test_compute_spectra_detrends_each_window_by_its_mean_when_asked`, a strict xfail until the pin reached `detrend` (#690, with the move to #1061), holds `compute_spectra(detrend="constant")` to the same reference, so the plugin's own cutting can go in its next version |
| [sccn/eegprep#692](https://github.com/sccn/eegprep/issues/692) (found in phase P5) | `pop_load_frombids` reads every coordinate system but EEGLAB's as RAS unless the coordsystem's description is `EEGLAB`, so electrode positions in `CTF`, `4DBti` and `KitYokogawa`, which BIDS defines as ALS, come out turned by 90 degrees | fixed by sccn/eegprep#693, at the pin since 2026-11-26: the frames are read as stated, nemar-ica's withholding (`frame_rotated`, nemarOrg/nemar-process#94) is removed, and a test holds the three frames to their stated positions |
| [sccn/eegprep#1137](https://github.com/sccn/eegprep/issues/1137) | `eeg_pamica` drops the log-likelihood history it reads, so the record cannot say whether a fit that ended at `max_iter` was still improving | closed by sccn/eegprep#1139, at the pin since 2026-12-07: `pamica.ll_history`, copied whole into `_ica.json` and the record ("The move to #1139" above); the recipe computes nothing from it |
| [sccn/eegprep#1140](https://github.com/sccn/eegprep/issues/1140) | `eeg_amica` and `eeg_pamica` return components without the RMS scaling of `eeg_runica` and `eeg_picard`, and ICLabel's labels change with it | closed by sccn/eegprep#1141 (`1ec5e86f`), at the pin since 2026-12-14 ("The move to `develop` at 67ee52f" above): eegprep scales every fit itself, and the recipe, which scaled each mixing column with eegprep's own `scale_ica_to_rms_microvolt` right after the fit until then, only checks the scale (docs/recipes.md, "The components' scale") |

### What `nemar-floor` 1.0.0-b5 holds until eegprep offers it (2026-12-06)

Two pieces of method logic are held in the floor, by the owner's decision, each an exception to the rule that a recipe holds none (`tests/recipes/test_upstream_first.py` names both), and one measurement imports SciPy.
No issue was filed with them; each is a request to make of sccn/eegprep, and goes from the recipe when the pin moves to a commit that answers it.

| What the recipe holds | What eegprep would offer | Where |
|---|---|---|
| The selection of chunks: a chunk of a Zapline-plus stage in which no peak was detected (`foundNoise` false) has its removal set to nothing before the stage is applied | an option of `zapline_plus` that removes components only in chunks with a detected peak (with the adaptive loop off, the result is the same) | `nemar_floor/linenoise.py`, `one_round` |
| The flat-line selection: the stretches in which every channel is constant at once are found, and `clean_flatlines` judges the channels on a copy without their samples | a `clean_flatlines` that tells a stretch every channel shares from a flat channel, and returns the stretches | `nemar_floor/pipeline.py`, `flat_stretches` and `flatline` |
| The collateral measure's spectrum: SciPy's `welch` (Hann, 4 s windows, 2 s overlap, no detrending) on the average-referenced copy | a public spectrum with a chosen window (sccn/eegprep#536) | `common/qc.py`, `reference_spectrum` |

### What `nemar-floor` 1.0.0-b5 holds until eegprep offers it (2026-12-06)

Two pieces of method logic are held in the floor, by the owner's decision, each an exception to the rule that a recipe holds none (`tests/recipes/test_upstream_first.py` names both), and one measurement imports SciPy.
No issue was filed with them; each is a request to make of sccn/eegprep, and goes from the recipe when the pin moves to a commit that answers it.

| What the recipe holds | What eegprep would offer | Where |
|---|---|---|
| The selection of chunks: a chunk of a Zapline-plus stage in which no peak was detected (`foundNoise` false) has its removal set to nothing before the stage is applied | an option of `zapline_plus` that removes components only in chunks with a detected peak (with the adaptive loop off, the result is the same) | `nemar_floor/linenoise.py`, `one_round` |
| The flat-line selection: the stretches in which every channel is constant at once are found, and `clean_flatlines` judges the channels on a copy without their samples | a `clean_flatlines` that tells a stretch every channel shares from a flat channel, and returns the stretches | `nemar_floor/pipeline.py`, `flat_stretches` and `flatline` |
| The collateral measure's spectrum: SciPy's `welch` (Hann, 4 s windows, 2 s overlap, no detrending) on the average-referenced copy | a public spectrum with a chosen window (sccn/eegprep#536) | `common/qc.py`, `reference_spectrum` |

### The move of eegprep-lean to sccn/eegprep#1714 (units row by row, 2026-12-26)

The engine does not move: `eegprep-lean` is pinned at `7c6ade29961c82cdee1933da23ec1df77ae85f05`, the head of sccn/eegprep#1714 (its own version `0.6.0`), and eegprep, the engine the records name, stays at `67ee52f3`.
#1714 merges with a merge commit, so the pinned commit stays reachable.
`to_eeg` at the old pin, `2736f992`, refused every store whose rows do not all state one voltage unit, so every recording of such a dataset ended `convert_failed` at `load` (nemarOrg/nemar-process#209).
The new pin converts each row by its own unit, estimates a unit for EEG rows that state none, and carries the types of #669 (nemarOrg/nemar-process#147); [recipes.md](recipes.md) ("Units") says what the recipes make of it.
It also reads positions in one more frame, `MNI152NLin6Asym` (the spelling of BIDS 1.11.0; `MNI152NLin6ASym` was read before), so a store in it gains positions and its bad channels can be judged by RANSAC in place of the no-locations criterion.
On 2026-12-26 no dataset stated either spelling: one EEG store was read of each of the 931 public datasets whose serving copy has one, and the frame of any other store of those datasets was not.
On three synthetic stores of one unit each (microvolts, millivolts, and one with an electrocardiogram and an untyped row), `nemar-floor` and `nemar-ica` wrote the same files at both pins before the recipes moved to `1.0.0-b8`, except the reader's text and the clocks, run identifiers and digests that follow them.

### The Zarr reader (`nemar-floor --input zarr`, 2026-11-13)

The recipe reads the serving copy with eegprep-lean from the `develop` merge commit of sccn/eegprep#627, which holds #626 and #616, installed from a pinned commit (see [recipes.md](recipes.md)).
The first pinned commit refused the unit the live index uses for microvolts, the micro sign (`µV`), so every real store failed; the recipe renamed the label to `uV` until the commit 14ba46e8 of sccn/eegprep#616 accepted the micro sign and the Greek mu.
The pin was the merge commit of #627 until 2026-12-26 (`2736f99265f278ea9b9184a8b639a2e384f7859b`; the merge commits of #626 and #616 were `e53d3aa748a8ebd9816110463485b1d8edf624e5` and `af9145121ed8a69eab86bc2f5c425a6bdcced5cc`), which contains that commit, the recipe passes the unit through unchanged, and a test reads one store per spelling and compares the values.

Patch note for the reader that sccn/eegprep#616 merged (still true at the merge commit of #627, the pin): `load_recording` checks the size the index declares against `max_bytes` before it reads, and the shape of what it read afterwards (a store shorter than its index is refused), but it should also check each array's `zarr.json` (shape, chunk and shard grid, data type) against the index's declared channels and samples before it decodes anything, so that a store whose metadata disagrees with its index is refused by the reader and not left to the caller's size bound.

The reader of a store's electrode positions that sccn/eegprep#626 merged had three edge cases, found by reading it against the platform's locations digest and fixed by sccn/eegprep#627, the pin; none was worked around here, and no recipe code depends on the old behavior.
What the pinned reader does now:

- An integer coordinate too large for a binary64 (any of at least 2^1024 minus 2^970, or an integer literal of more than 4300 digits, which made Python's own parse raise before any entry existed) is a channel without a position, as the definition says, because the store root's integers are parsed as binary64; the store is read in full and digested.
- Every zero coordinate is read as positive zero, whatever its sign or spelling (`-0`, `-0.0`, `0`), as the digest hashes it, so two stores that differ only in the sign of a zero hand eegprep the same values, the sign of `Y` and of `theta` included.
  The BIDS import still keeps a negative zero that a float column of an `electrodes.tsv` spells with a minus sign, so for such a file `Y` and `theta` can differ in sign between the two routes; the locations digest is not affected.
- A position map that is not an object is refused, as the definition refuses it, as `ElectrodePositionsNotAnObject` (a subclass of `IndexError_`), so a run records the reason by the class name, and an `attributes` that is empty or null is no attributes.

The rank test of the location guard (sccn/eegprep#539) uses NumPy's default tolerance, which is of the order of machine precision times the number of channels.
A montage that is flat to a picometer therefore has numerical rank 3 and passes, and `clean_channels` still returns a degraded answer for it: with the 19 positions of the reproduction in that issue flattened onto a plane (thickness 1e-9 mm to 0.1 mm), it removed 2 of 19 channels from data that lose none with the true positions.
Where the line between a montage and a nearly flat one lies is a question for the upstream check, which should define its tolerance, so it is the point to add to that discussion; the recipe does not invent a threshold of its own.

Imports of the recipes and the plugins reach into eegprep modules that are not documented API: `eegprep.functions.sigprocfunc.spectopo.compute_spectra` (in `common/qc.py` and `plugins/nemar_spectrum`), `eegprep.plugins.EEG_BIDS.coords.chanloc_has_coords` (in `common/qc.py`), `run_zapline_plus` from `eegprep.plugins.zapline_plus.clean_data_with_zapline_plus` (in `nemar_floor/steps.py`, which reads Zapline-plus's option defaults from its signature; `zapline_plus` passes its options to it, and the plugin's package does not export it), `pwelch` from `eegprep.plugins.zapline_plus._zapline` (in `common/qc.py`: the engine's own estimator, with a window that is not floored to whole seconds, which the floor's mains statistics are read from, and, on a coarse grid, the frequency the floor gives the engine, with one window as long as the copy; `tests/recipes/test_qc.py` holds `qc.mains_spectrum` to it), `eeg_icalabelstat` with `DEFAULT_ICLABEL_CLASSES` from `eegprep.plugins.ICLabel.eeg_icalabelstat` (in `plugins/nemar_quality`), and `update_clean_channel_mask` from the private module `eegprep.plugins.clean_rawdata.private.channel_removal` (in `nemar_floor/pipeline.py`, the mask update `clean_flatlines`, `clean_channels` and `clean_channels_nolocs` call after a removal, which the replay calls itself).
A new eegprep can move them.
The lock pins the version, and each import is asserted by a test of its call and its answer (`tests/recipes/test_qc.py`, which also pins `run_zapline_plus`'s module path and every default it gives, `tests/recipes/test_plan.py`, and for the plugins `tests/recipes/test_quality_plugins.py`, which holds the spectrum to scipy's Welch and the class counts to `eeg_icalabelstat` on the classified data), so a move fails by name.
`update_clean_channel_mask` has no test of its own and no test names its module path: a move fails when `nemar_floor/pipeline.py` is imported.
A change in its signature, or in how `clean_channels` and `clean_channels_nolocs` update the mask, fails gate I1 (`tests/recipes/test_floor_replay_identity.py`, `test_every_header_field_is_the_same`), which replays, among its cases, recordings whose bad-channel step removes a channel and compares every header field with the run's.
A change in what it writes moves the run (through `clean_channels` and `clean_channels_nolocs`, which call it) and the replay alike, which I1 does not see.
Importing `spectopo` also imports matplotlib, a dependency of eegprep that no file here imports itself (sccn/eegprep#689 asks for a home for `compute_spectra` without it).
