# The recipes and `nemar-recipe`

A recipe is a short, fixed sequence of eegprep calls that annotates every electroencephalography (EEG) recording of a dataset and writes what it decided as state files and a signalJourney record.
The first recipe is `nemar-floor`, which reads a dataset directory (`--input bids`, the default) or NEMAR's Zarr serving copy (`--input zarr`): one recipe, one name, one version and one set of steps, with the input an argument.
The second is `nemar-ica`, the decomposition of the floor's cleaned data into independent components (below); it takes its input the same way.
The command that runs recipes is `nemar-recipe` (`python -m nemar_process` outside the image).
How each recipe's steps map to checkpoints, and how progress is reported live, is in [progress.md](progress.md); quality metrics and views as plugins are described in [plugins.md](plugins.md).

Abbreviations used here: ICLabel (EEGLAB's classifier of independent components; a name, not an abbreviation), pAMICA (the Python implementation of AMICA, whose package is `pamica`), independent component analysis (ICA), adaptive mixture ICA (AMICA), artifact subspace reconstruction (ASR), central processing unit (CPU), graphics processing unit (GPU), Compute Unified Device Architecture (CUDA), Brain Imaging Data Structure (BIDS), European Data Format (EDF), BioSemi Data Format (BDF), EEGLAB (the electroencephalography toolbox for MATLAB) dataset file (SET), tab-separated values (TSV), JavaScript Object Notation (JSON), Secure Hash Algorithm 256 (SHA-256), quality control (QC), random sample consensus (RANSAC), median absolute deviation (MAD), Singularity Image Format (SIF), Hypertext Transfer Protocol Secure (HTTPS), hertz (Hz), decibel (dB), microvolt (uV), continuous integration (CI), termination signal (SIGTERM), kill signal (SIGKILL), kilobyte (KB, 1,024 bytes), mebibyte (MiB, 1,048,576 bytes), megabyte (MB, 10^6 bytes), gigabyte (GB, 10^9 bytes), Unicode Transformation Format with 8-bit units (UTF-8), American Standard Code for Information Interchange (ASCII).

Two rules bind every recipe (see [`AGENTS.md`](../AGENTS.md)).
A recipe holds no numerics: every signal-processing call is an eegprep function, and a step eegprep lacks is added to eegprep upstream, never written here.
`tests/recipes/test_upstream_first.py` scans the package and fails on a filter, a window, a decomposition or an import of a signal-processing library.
A recipe annotates, and the raw source is never rewritten: a product holds nothing that carries samples, except the one file nemar-cli's ADR 0176 decides, each recording's cleaned EEG that `nemar-floor` writes on the Zarr input as one packed biosig-zarr file, `<entities>_desc-nemarfloor_eeg.bzx` ("The cleaned EEG" below).
`tests/recipes/test_product_formats.py` lists the floor's product, written by the command on the fixture and on the Zarr stand-in, and nemar-ica's committed product (`tests/fixtures/ica-views/product`), and fails on any file that is not TSV or JSON or is a symbolic link, allowing that one name in the floor's product and nowhere else; `tests/e2e/test_nemar_ica_views_e2e.py` checks the same of a fresh nemar-ica run's product (`views_support.product_files`).
The two are separate checks of different products, and neither replaces the other.

## The command

```text
nemar-recipe run <recipe> --dataset-dir DIR [--out DIR] [--recording PATH ...]
                          [--dataset-id ID] [--dataset-version TAG] [--source-commit SHA]
                          [--image-digest sha256:HEX] [--run-id ID]
                          [the options the recipe declares, such as --time-budget-s N]
nemar-recipe run <recipe> --input zarr --zarr-base https://HOST --dataset-id ID
                          --dataset-version TAG --source-commit SHA [--out DIR]
                          [--recording STORE ...] [--image-digest sha256:HEX] [--run-id ID]
                          [the attestation options]
nemar-recipe aggregate <recipe> --in DIR [--in DIR ...] --out DIR [--resume] [identity options]
nemar-recipe version
nemar-recipe manifest
```

`nemar-recipe manifest` prints one deterministic JSON line for the current image.
It reports the build's release, source commit and flavor, then lists the registered pipelines with their engine, inputs, checkpoints, pre-checks, plugins, terminal exits and any declared outputs or resource rules.
The command checks the document against the vendored nemar-cli contract and exits 1 with empty standard output if the build or flavor file is missing or the manifest is invalid.
Both image flavors bake this output at `/opt/nemar/pipeline-manifest.json`.
The image workflow [attests the manifest on the image digest](images.md#the-pipeline-manifest-and-its-attestation).

- `--dataset-dir` is the directory the launcher mounts read-only (`/data/<id>`).
  The command never writes there; a test makes the tree read-only and runs it.
  It is required, except with `--input zarr` (below), which refuses it (exit 2).
  `--input bids|zarr` says what a recipe that reads more than one input reads (default `bids`); a recipe that reads one input does not declare it, and the command refuses it for that recipe (exit 2).
  `nemar-recipe version` prints, besides the versions, `inputs`: the inputs each recipe reads (`{"nemar-floor": ["bids", "zarr"]}`).
- The command opens no network connection, with one exception: a recipe run with `--input zarr` may open HTTPS connections only to the hosts of a fixed list of host pairs, one per NEMAR environment, written in code (`recipes/nemar_process/common/zarr_hosts.py`: `ZARR_HOST_PAIRS`, each Zarr host with the public data bucket its reads redirect to, with the serving contract of nemar-cli as their source).
  Every other run opens none (the floor on a dataset directory included), and it is fenced to enforce that.
  The rule and its tests are described with the recipe below.
- `--recording` selects recordings by path relative to the dataset directory and is repeatable.
  A path that is not a file is one `failed` row with the code `file_not_found`, and the run goes on.
  A file that is not an EEG recording the command discovers is skipped as `unsupported_format`.
- Identity is never guessed.
  `--dataset-id` is the directory's base name only when that is `nm`, `on` or `xx` and six digits.
  `--dataset-version` is the data-plane tag (`latest` or `vN.N.N`).
  `--image-digest` falls back to the environment variable `NEMAR_IMAGE_DIGEST`; the launch specification's `env` allowlist has no name for a digest, so the argument is the way a job passes it.
  The image digest is the caller's claim: the command records what it is told and cannot check it against the image it runs in, so a record's `image.digest` says what the launch specification named and not what ran.
  The build is the other way round: `extensions.nemar.process` and `image.tag` are read from the image's own build file, never from an argument ([images.md](images.md)).
- `run` refuses an `--out` that already holds product files (exit 5), writes one recording at a time into a private directory under `--out`, and moves its files into place only when every file and the record exist.
  A failed recording leaves no partial file.
  A SIGTERM ends the run through a normal exit (143), so what was finished stays and the private directory goes.
  If a callback discards the handler's exit, the run raises it again before the next recipe step, before building the dataset record, immediately before writing it, or right after the dataQuality document that follows it.
  The dataset record and the dataQuality document are written both or neither: a run ended before that last check, by a signal or by an error in either write, leaves no dataset record, and `aggregate` refuses its directory; a run signaled after it is complete.
  The signal can arrive anywhere in the move of one recording's files, between a rename and the line that notes it too, so each file is noted before it is renamed and each directory before it is made.
  The move then removes the files it had placed and the directories it had made, the last file included, so a recording is whole or absent.
  Every file is written under a temporary name beside its target and renamed over it, so a reader never sees half of the dataset record, and an interrupted write leaves the old file and no temporary one.
- `aggregate` rebuilds the recordings table and the dataset record from product directories.
  It reads every input first and refuses the whole merge, writing nothing, when an input is missing, holds no recordings table or no dataset record (a run that did not end), holds a table or record it cannot read, or disagrees with another about the dataset id, the dataset version, the source commit, the image digest, the nemar-process build or the image tag (exit 6).
  Having no value is a value like another: a chunk that knows its source commit and one that does not disagree, because the merged record would state a commit for rows that nobody can vouch for.
  An identity argument may confirm what the inputs say, and may neither contradict it nor give what they lack, because the command line is a claim about the inputs' provenance and not a source for it.
  The inputs must also agree about the recipe, the engine stamp and the seeds, and they must have been made by the version of the recipe that is running, because the merged record's steps are that recipe's.
  The merged record states the recipe, the engine and the seeds of its inputs, not those of the process that merges them, which ran none of the steps and may run on another machine.
  Two inputs that name the same recording, or hold the same file, are an error (exit 1, with the path), found before anything is copied; `--resume` is the one exception, for a recording the time budget left out (below).
  It then copies every per-recording file byte for byte (the sample masks among them) into a staging directory under `--out`, merges the tables sorted by path, writes the dataset record as `run` would have, rebuilds the dataQuality document from the merged table and record (an input's own is never copied), and moves everything into place at the end.
  The merged summary equals the summary of one run over the same recordings, apart from `record_sha256`.
  A file that cannot be read is exit 6 and a place that cannot be written is exit 5, and neither leaves a product file.
  It sums each input's `ignored_datatypes`, and runs that split a dataset count each file once (see discovery above); with `--resume` the remainder of a cut run is the one input that is left out of the sum (below).
- A recipe can declare options of its own (`Recipe.options`), such as `--time-budget-s N` or the choice of a decomposition engine.
  The command accepts a flag only for a recipe that declares it (exit 2 for any other), fills in the default of one that is not given, and hands the values to the recipe's hooks and to `run_recording` (`RunContext.options`).
  The floor declares `--input` and `--floor-parallel` ("Recordings at once on the CPU" below), and its Zarr input four more (below); a flag of the Zarr input is refused with `--input bids` (exit 2), as it would be for a recipe that never declared it.
  An option can be repeatable (`Option.repeatable`): its value is the tuple of what was given.
- `--time-budget-s N` (a recipe lists it in `options`) keeps a run inside a number of seconds.
  The clock starts when the command starts.
  A recording that would be run is not started when the time spent plus 1.5 times the slowest recording that has finished (it succeeded or failed) would be more than `N`: it is skipped with the code `time_budget`, and so is every one after it, because the rule only gets stricter as the run goes on.
  A recording that ends at once for another reason (an unsupported format, a path that is not a file, a duplicate) keeps that reason.
  The dataset record is written, with the unstarted recordings in its counts as skipped, and the run exits 9: the dataset is not complete, and nothing stamps it so.
  `aggregate` of product directories that include such rows exits 9 for the same reason.
- `aggregate --resume` completes a product that a time budget cut short.
  The remainder is the list of paths whose row in the cut product's recordings table says `skipped` and `time_budget`; a second `run` over just those paths (`--recording`), merged with the first by `aggregate <recipe> --in FIRST --in SECOND --out DIR --resume`, gives a dataset record with no `time_budget` row, `pending_count` 0 and exit 0 under the usual rule.
  Without `--resume` nothing about `aggregate` changes.
  With it, when exactly two inputs name the same recording and exactly one of the two rows is `skipped` with the code `time_budget`, the other row and its files are taken and the budget row is dropped.
  Every other duplicate is still exit 1 with the path, found before anything is copied: two real rows, two budget rows, a duplicated file, and a recording that three inputs name (so that the outcome never depends on the order the inputs were given in).
  A remainder that covers only some of the budget rows is merged too, and the rest stay: `pending_count` counts the `time_budget` rows left and the exit is 9 while one is left.
  The merged product is an input like another, so a run of the rest completes it with a second `--resume`.
  A remainder that was itself cut short (R1) cannot be merged with the first product, because both hold a budget row for the same recording (two budget rows are an error).
  Merge it in two steps instead: run the recordings R1 left out (R2), merge R1 with R2 by `--resume`, which leaves no budget row, and then merge the first product with that merge by `--resume`.
  The result equals one run of all the recordings, with `resumed` counting what the last merge replaced (`tests/recipes/test_aggregate_resume.py` runs exactly this sequence).
  Every refusal `aggregate` makes about the inputs' agreement (the dataset identity, the recipe and its version, the engine stamp, the seeds, the build and the image tag) applies to every input first, so a remainder made by another build or engine cannot complete a product (exit 6, nothing written).
  A remainder's own `ignored_datatypes` are not added when every row of its table replaced a budget row, because the product it completes already counted them: a run counts the other datatypes of the subjects it owns, and the recordings of a remainder are recordings of that run, so it owns no subject the first run did not.
  An input that has recordings of its own as well as rows that replace budget rows (a run of the cut recording and of a new one) is refused (exit 6, nothing written, named by its position): its count holds the other datatypes of both, and which of them the first product already counted cannot be told from the record (summed, the test's example would count 5 where one run counts 4).
  Keep a remainder to the cut recordings only, and merge a run of other recordings as a separate step.
  An input none of whose rows replace a budget row, and one with no rows at all, is summed as it always was.
  The merged dataset record states `extensions.nemar.report.resumed`, the number of budget rows this merge replaced (0 when `--resume` replaced none), and a merge without `--resume` states none.
  Apart from that field, the clock and the run id, a completed product is what one run of all the recordings writes, file for file, and the order of the `--in` options changes nothing.
- A recipe's `preflight` checks, once, that its engine can run here: it raises `EngineUnavailable` with one fixed word.
  The command calls it before it creates anything, so a run whose engine is missing (no GPU, a binary that is not there) exits 8 with `engine_unavailable: <word>` on standard error, writes nothing, not even `--out`, and never runs another engine in its place.
  A preflight that fails any other way is an internal error (exit 1), still before anything is written.
  So is a recipe whose `seeds` or `engine_extra` the command refuses (a seed the engine fixes, an engine field that replaces one of the stamp's, a value that is not plain JSON): the run exits 1 with `seeds refused: <class name>` or `engine_extra refused: <class name>`, before `--out` is touched.
  `RunContext.options` is a read-only copy made for each recording, so a recording cannot change the options, nor leak a change to the next.
- Standard error carries one line per recording, `recording=<path> status=<status> code=<code>`, with `step=` and `error=` (an exception's class name) when there are any.
  Standard output carries one final JSON line with the counts.
  NEMAR never parses either.

| Exit | Word | When |
|---|---|---|
| 0 | none | the run completed and the dataset record was written, whatever the mix of succeeded, failed and skipped |
| 1 | `internal_error` | an uncaught error in the program itself, a signalJourney validator that cannot be built (it is built once, before anything is written) included; the class name goes to standard error, never a traceback; and a recipe's pinned quality plugin that cannot be loaded as declared (`plugin_unloadable: <plugin> <word>`, found by the preflight, so nothing is written; [plugins.md](plugins.md)) |
| 2 | usage | argument errors, no output directory; a run the recipe's options cannot serve, reported as `run_refused: <word>` (nemar-ica's stored floor that does not match the run: "Starting from the stored floor" below), with nothing written |
| 3 | `no_recordings` | no EEG recording was found (the dataset record is still written, with zero counts) |
| 4 | `no_recording_succeeded` | recordings were found, at least one was not skipped for its format (it failed, or was skipped for another reason), and none succeeded (the record is written); for nemar-ica, unless its data gate ruled out every such recording (17), so a mix of gated and failed recordings is 4 |
| 5 | `output_unusable` | `--out` cannot be created or written, or already holds product files, or the dataset record cannot be written |
| 6 | `dataset_unreadable` | `--dataset-dir`, or an `--in`, is missing, not a directory, or cannot be listed; for a zarr recipe, the serving copy was refused (`--zarr-base` is not exactly the Zarr host of a NEMAR environment, the index's `data_base` is not the data host of that same environment, its index cannot be read, is malformed, or was built from another commit than `--source-commit`), and nothing is written; or the recipe's survey of the dataset before its first recording (`nemar-floor`'s mains, "The dataset's mains" below) met a recording a rerun might read, reported as `prepare_refused: <code>` with that recording's failure code, and no table and no record are written |
| 7 | `no_compatible_recording` | recordings were found, every one was skipped for its format (`unsupported_format`: the recipe does not load it), and none succeeded (the record is written); a requested file that is not an EEG recording (a `scans.tsv`, an `.edf` outside `eeg/`) is skipped that way too, while a requested path that is not a file is `file_not_found` and exits 4 |
| 8 | `engine_unavailable` | the recipe's preflight found that its engine cannot run here; decided before anything is created, so nothing is written (not `--out`, no table, no record) and no other engine is used |
| 9 | `time_budget_exhausted` | `--time-budget-s` left recordings out (skipped, `time_budget`); the dataset record is written and the dataset is not complete. It outranks 0, 4 and 7: a run that was cut short is never reported as finished, however many recordings succeeded or failed |
| 17 | `ica_data_gated` | nemar-ica: none succeeded and its data gate ruled out every recording not skipped for its format (`insufficient_data` or `rank_too_low`); the record and the gate document `desc-nemarica_datagate.json` are written ("A dataset the gate rules out" below). Since nemarOrg/nemar-cli#2586 landed (`5e64cf6a`, with nemarOrg/nemar-cli#2704), nemar-cli does not retry it |

The launcher records any non-zero exit as `runtime_error` with the detail `entry_failed` (exit 8 and exit 9 included); its own numbers 10 to 16 are not used here, so the gate's exit is 17.
After a non-zero exit it still reads back what the entry wrote, uploads it and completes the upload, so a run that exits 9 leaves its finished recordings, its table and its dataset record in the job's outputs (tested with exit 3; whether the Worker keeps and uses the outputs of a job that is recorded as failed is for the Worker to say: `unverified.md`).
Exit 7 tells an input with nothing the recipe could try from a run that tried and found nothing it could use: a recording that failed, or that was skipped for any other reason than its format (such as `no_signal_channels`), makes the run exit 4, and a single success makes it exit 0.
`aggregate` decides its exit code the same way, from the rows it merges.
Whether a run with some failed recordings is a job success is decision O3 below.

### Discovery and what happens to each recording

A recording is a file `sub-*/[ses-*/]eeg/*_eeg.<ext>` at the top of the dataset directory.
`.edf`, `.bdf`, `.vhdr` and `.set` are loaded; the companions `.eeg`, `.vmrk`, `.fdt`, `.json` and `.tsv` are not recordings, and neither is a `.dat` that has a `.vhdr` of its name; any other extension is skipped and never converted by another engine.
A companion is found with its case folded, because eegprep finds a BrainVision data file that way, and the record's inputs name every companion found.
A link that points at nothing is a recording too: it fails to load and has its row, where it would otherwise vanish.
Other datatypes (`meg`, `ieeg`, `emg`, `nirs`, `motion`) are not discovered; the dataset record counts them in `extensions.nemar.ignored_datatypes`.
A run of the whole dataset counts all of them.
A run limited with `--recording` counts them for the subjects whose first recording (in path order) it has, so that runs which split a dataset between them, even inside one subject's sessions, add up in `aggregate` to what a run of the whole dataset counts, and no file is counted twice.
A subject with no EEG recording has no first recording, so the run that has the dataset's first recording (in path order) counts it, and a split dataset counts it once.
Every discovered recording ends in exactly one row of the recordings table:

| Status | Code | Meaning |
|---|---|---|
| `succeeded` | `n/a` | the files and the record were written |
| `skipped` | `unsupported_format` | the extension is not one of the four |
| `skipped` | `no_signal_channels` | no channel is typed EEG or untyped |
| `skipped` | `duplicate_recording` | the product stem collides with an earlier recording (an `.edf` and a `.set` of one recording) |
| `failed` | `file_not_found` | a `--recording` path is not a file |
| `failed` | `load_failed` | eegprep raised while loading (a garbage EDF raises `ValueError`), or a file it was loaded with cannot be read (the detail is the exception's class name), or the dataset it returned is not one the checks that make it safe can read (a set with no sampling rate; the detail is the class name again), or the data are epoched (`epoched_data`), or the sampling rate is not a positive finite number (`invalid_sampling_rate`), or there are no samples (`no_samples`), or the header names a file other than the recording's own companions (`external_reference`, below) |
| `failed` | `too_large` | a BrainVision header or marker file exceeds its text limit (step `load`; below) |
| `failed` | `too_large` | the recording's record (the floor's or nemar-ica's) would be over 4 MiB, the most nemar-cli reads (step `record`, detail `record_too_large`; "The record is canonical; the files and the bundle are projections" below); nothing of the recording is written |
| `failed` | `read_unavailable` | the Zarr input: a store's read failed because a request ran out of its retries or met an open circuit breaker (step `load`; "What was read, by content" below); `read_failed` is a read that failed for any other reason |
| `failed` | `non_finite_samples` | the loaded data contain NaN or infinity |
| `failed` | `all_channels_flat` | every channel has a flat portion longer than 5 s, so eegprep removes nothing and the recording cannot be annotated honestly (step `flatline`) |
| `failed` | `all_channels_flagged` | the no-locations criterion flags every channel, so eegprep removes none and the recording cannot be annotated honestly (step `bad_channels`); on the RANSAC branch eegprep itself raises when more than 75 percent are flagged, which is `step_failed` |
| `failed` | `step_failed` | an eegprep step raised; the `step` column names it; only the exception's class name is kept (`nemar-ica`'s ASR step ends so with the detail `asr_maxmem` when its memory budget would depend on the machine, or `asr_unstable` when its output is not physical, and its `ica` step with `rank_collapsed` when the fit has fewer components than its rank, below) |
| `failed` | `out_of_memory` | the recording exceeds the job's load bound (step `load`, detail `exceeds_job_memory`), or a `MemoryError`, in the step it was raised in, the float64 cast of the load included (a SIGKILL by the kernel ends the job and the launcher records it); a CUDA out-of-memory error from torch is the same code in its step with the detail `cuda`, recognized by its class name, on the error itself or anywhere in its chain of causes and contexts, so that torch is not imported where it is absent |
| `skipped` | `ica_ineligible` | the decomposition recipe (step `ica_eligibility`, before ASR): its rank is too low (detail `rank_too_low`: fewer than two components could be fitted), it has too little data for its size (detail `insufficient_data`: its frames over the square of its rank under 20, `steps.MIN_FRAMES_PER_SQUARED_RANK`); nothing is wrong with the recording, and its row holds its good channels, rank, frames and that ratio |
| `skipped` | `time_budget` | the run's time budget left the recording out (above) |
| `failed` | `ica_degenerate` | the decomposition recipe: the decomposition came out unusable (step `ica`) |
| `failed` | `floor_refused` | the decomposition recipe given a stored floor: the recording's stored decisions are absent, were made on another input, contradict themselves, or cannot be replayed on it (step `floor_decisions`; "Starting from the stored floor" below) |
| `failed` | `disk_error` | writing or moving the recording's files failed (reading an input that cannot be read is `load_failed`) |
| `failed` | `internal_error` | anything else the recipe's own code raised, and a record that fails its own checks |

### What is checked before eegprep reads a recording

`common/headers.py` reads the header of each recording first, and only the header: the fixed block of an EDF or BDF file, the text of a BrainVision header and the size of its data file, and the variables of an EEGLAB set that are not the samples.
Two things are decided from it.

- **Files the header names.**
  A BrainVision header names its data file and its marker file, and an EEGLAB set names its data file, and eegprep 0.5.0 followed what they say: an absolute path, a `..`, or a path into another directory (`pop_loadbv` for `DataFile` and `MarkerFile`; `pop_loadset` for `data`, or for `datfile` when `data` is `in set file`).
  The commit of `develop` the images pin refuses such a name itself, with a `ValueError` that names the reference (and still follows a link), and the check below stays as the second line for both ([upstream.md](upstream.md)).
  The file would be read as samples and summarized in the product, and the record's inputs would list the companions and not the file that was read.
  A recording may name only its own companions as bare file names: `<stem>.eeg` (or `<stem>.dat`) and `<stem>.vmrk` for a header, `<stem>.fdt` for a set.
  Anything else fails as `load_failed` with the detail `external_reference`, including a bare name that is not the recording's own and a name in another case.
  The recording and the files its reader opens (the data file and the marker file of a header, the `.fdt` of a set) must also lead, every link followed, to a place within the dataset directory, or the recording fails the same way, before anything is read: a link out of the dataset makes a file elsewhere the recording's data, with nothing in the record that says so.
  A link into the dataset's own annex is inside, and is followed.
  The sidecars that eegprep reports having read (channels, electrodes, coordinate system) are held to the same rule after the load and before anything is written, and so are the companions the record lists as inputs.
  A recording read through BIDS metadata (every format but a set) is also refused before anything is read when a link at the top of the dataset, or anywhere in the directory of its subject, leads out of the dataset (`bids_links`): eegprep reads the sidecars of the inheritance chain without naming them in its report, and the pybids layout it builds walks every link to a directory.
  A link to a directory that stays inside the dataset is followed, wherever it leads (a stash at the top, another subject's folder), and the links in that directory are looked at in turn, because the layout reaches the same files by that path; each directory is read once, which ends a link that leads back to one already read.
  Two links to each other cannot be resolved on Python 3.12, the image's interpreter, and the recording fails as `load_failed` with the detail `RuntimeError`; on Python 3.13 `resolve()` returns without raising and the recording is accepted, which is safe because each directory is read once.
  A link in a directory that no link there leads to is not looked at (`docs/unverified.md`).
  A set that holds its samples names no file, so a stale `datfile` beside them is not followed and not checked.
  A set is read as `pop_loadset` reads it: the `EEG` variable counts only when it is a single 1 by 1 structure, and otherwise, when `EEG` is a number, text or a logical array, the variables at the top level of the file are the dataset and the names they hold are followed, so they are checked.
  An `EEG` of any other kind (an array of structures, a cell, a MATLAB object) is refused as `unreadable_header`, because eegprep unwraps some of them to a structure and the check does not model that.
  A file that saves a variable name twice is refused, because eegprep keeps the last of them and a read by name keeps the first.
  A `datfile` that is not text is refused when `data` says `in set file`, because eegprep makes a file name of it with `str`, and `1.0` or `['ab' 'cd']` is a name that this check cannot see; a missing or empty `datfile` names no file.
  A `data` that is text in any form but one row of characters is refused too: eegprep joins a column of characters, or characters on a third axis, into one string and reads it as a path (an absolute one included), and `loadmat` puts the text `Read error: ...` in the place of a variable it could not read, which eegprep also takes for a name.
  Rows of text, which eegprep does not make a name of, are refused with them rather than modeled.
- **How much the recording declares and holds.**
  The header's channel-samples are compared with the job's load bound before the loader reads the signal.
  A recording above it has a failed row with `out_of_memory` at `load` and the channel count when the header states it.
  The row has detail `exceeds_job_memory` and carries the rate and duration when the header supplies them.
  Otherwise its detail is `exceeds_job_memory_channel_samples_<count>`.
  The number is what the reader consumes, which is not always what the header says.
  For EDF and BDF it is signals times records times the highest rate, with the larger of two record counts: the one in the header and the one the size of the file gives, because MNE ignores a header count that disagrees with the file (`_read_edf_header`).
  A value is two bytes in an EDF file and three in a BDF file.
  For BrainVision binary data it is the size of the data file divided by the width of a value, and the data file is the one eegprep opens (`_referenced_file`): the file `DataFile` names, else `<stem>.eeg`, else `<stem>.dat`, each looked for in another case too.
  For BrainVision ASCII data it is the size of the file times ten (`ASCII_VALUES_PER_BYTE`), because eegprep keeps the whole text, every line and a float for each value, which is about 80 bytes of memory to a byte of text when the values are one digit to a line (measured), and ten values of eight bytes is that.
  A file of longer values costs a third of that or less and is counted at the same rate.
  A BrainVision header, and a marker file that the header names, are read whole by eegprep, so one larger than 1 MiB (`MAX_TEXT_BYTES`, a starting value) fails as `too_large` unread.
  Several files that differ only in case are all counted and the largest decides, and a header whose data file is not there fails with the class `FileNotFoundError`, which is what eegprep raises.
  For a set it is the larger of the dimensions or the shape of the samples the set declares and the number of four-byte values in the `.fdt` it names, because eegprep reads the whole `.fdt` with `np.fromfile` before it compares its count with the header.
  A set saved as a MAT-file is counted before anything of it is loaded (`walk` in `common/headers.py`): the dimensions in the header of every variable, and of every member of a cell or a structure, are read, and their product is the number of values the variable holds (twice that for a complex array).
  The unit is values and not stored bytes, because `loadmat` holds a number as its class says, a double in eight bytes, however few bytes the file stores it in: MATLAB stores a double that is a whole number in one byte, so a file of 17 MB can be 134 MB in memory.
  Each element is also charged 24 values (`MAT_ELEMENT_VALUES`), because `loadmat` makes an array object of it and holds about 190 bytes even when it is empty: 500,000 empty cells, a file of 81,687 bytes, made it hold 92 MiB.
  Each element of a structure array is charged 44 more (`MAT_STRUCT_VALUES`), the larger of two measured costs of its object (144 bytes in one process and 336 in another), so that a structure array is charged what it holds: 500,000 elements of no fields are about 22 million values, and are refused once that passes the cap (the tests refuse them at their small limit of 8,000 values, where the 64 MiB of room binds; a larger job grant can admit them).
  The total over every variable is held to the limit plus 8,388,608 values (64 MiB at eight bytes a value) for what else a set holds, such as events and channel locations.
  A set that holds more fails as `out_of_memory`, and the count stops at the header that passes the cap, so the data of a variable are not read to find out.
  A compressed top-level variable is read only as far as its header, and the data of a member of a cell or a structure are inflated a step at a time and dropped, so the count holds a step of memory and not the file; the file size alone bounds nothing for a compressed set.
  A complex array at the top level of a set is refused as `unreadable_header`: the data of a top-level variable are not read, so the tag of its imaginary part would never be met and could declare any size, and a 1 by 1 complex number declaring 256 MiB there made `loadmat` hold 654 MiB under a limit of 8,000 values; inside a structure or a cell a complex array is counted twice, and both of its data tags are checked.
  Samples are sized by their shape whatever their kind, text excepted, so logical samples are not `nbchan` times `pnts`.
  A member of a structure or a cell may be a matrix of no bytes, a tag and nothing after it, which is how MATLAB writes `[]` in a field or a cell; SciPy reads it as an empty array and the count follows it as an empty member.
  A variable cannot be empty so, and a top-level matrix of no bytes is refused.
  The count refuses what it cannot follow, as `unreadable_header`: a sparse matrix, a function handle or an object (eegprep loads every variable, and the size of these is not known), data with more bytes than the dimensions can hold, and matrices nested deeper than 32 levels.
  It follows at most 5,000,000 elements, the bound on its own work, and a set with more fails as `out_of_memory`; the elements count against the cap as well.
  The data of a top-level variable are not inflated, so a damaged stream there is found by eegprep and not by the check; the cap still bounds what it can hold.
  A file that is not a MAT-file of version 5 or later is refused as `unreadable_header`.
  So is a set saved as version 7.3, which is an HDF5 file, and it is refused unread: eegprep's reader for it takes the samples from external raw storage, an external link or a virtual dataset, each of which can lead to a file anywhere, and a walk of the file that finds every one of them has not been written.
  This is a fail-closed judgment, and its cost is that a large version 7.3 set is refused until that walk exists.
  A set under the cap that keeps its variables in an `EEG` structure is then read for its dimensions.
  A header that cannot be read is refused and not passed on: eegprep would follow the files it names on the strength of a parse that this check could not make.
  The recording fails as `load_failed` with the detail `unreadable_header`, or with the class of the error when the file cannot be opened at all (what eegprep would raise), and a recording whose size cannot be worked out fails with `size_unknown`.

### The job's load bound

The command reads the job's cgroup memory limit in whole MiB once before it opens the input.
Each recipe derives the channel-samples one worker can hold beside the command's own process.
Without a cgroup limit, the command uses the machine's physical memory in the same one-worker model and keeps automatic width at one.
When neither the cgroup nor physical memory can be read, it gives the model 2 GiB.
The bound is shared by the width rule, the directory header guard, the serving input and its eegprep-lean read, and is passed to each worker.
The command logs it once as `load bound channel_samples=N memory_mib=M` (or `memory_mib=unknown`).
Zarr load parameters record only `{"group": null}`, so a grant change alone leaves the load parameters and plan hash identical.

## `nemar-floor` 1.0.0-b8: the steps

Every call is eegprep at the commit the lock pins: eegprep 0.6.0 as the owner's `develop` branch says it (no release is 0.6.0), with every record naming the commit too (`0.6.0+<commit>`, below).
The order is the plan's, which differs from the design's in one place (decision O1): flatline runs before the drift filter, on the unfiltered copy.
With the drift filter first, planted flat segments of 6, 8, 12, 20 and 30 s were all missed, because the zero-phase filter spreads a step over about ten seconds and a filtered constant is no longer constant to within 20 machine epsilons; on the unfiltered copy all five were found.
`tests/recipes/test_steps.py` plants a 6 s segment and shows both.

| # | Step id | eegprep function | Parameters (passed, then what eegprep applies) | Notes |
|---|---|---|---|---|
| 1 | `load` | `eegprep.pop_load_frombids` for `.edf`, `.bdf`, `.vhdr`; `eegprep.pop_loadset` for `.set` | BIDS route: `dtype=float64`, `bidsevent=False`, `infer_locations=False`, `return_report=True`, `verbose=False`; applied `bidsmetadata=True`, `bidschanloc=True`, `eventtype=None`, `numeric_null=[]`. SET route: path only; applied `loadmode='all'`, `memmap=None`; cast to float64 | `infer_locations=False` so that no standard montage is inferred from labels and the no-locations branch can occur. A set's `etc` is made a dict and stale `clean_channel_mask`, `clean_sample_mask` and `clean_drifts_kernel` keys are removed |
| 2 | `signal_channels` | `eegprep.pop_select` | `channel=<0-based indices of the channels typed EEG or untyped>`; recorded `channel_types=["EEG","untyped"]` | the type is compared case-insensitively (`eeg` is common); skipped when every channel is a signal channel; zero signal channels skips the recording |
| 3 | `flatline` | `eegprep.clean_flatlines` | `max_flatline_duration=5.0`, `max_allowed_jitter=20.0`; recorded `rules` (`flat_all_min_s=1.0`, `dead_channel_share=0.5`, `flat_shared_share=0.6`, `flat_shared_min_channels=2`, `long_shared_flat_share=0.1`) | on the unfiltered copy; a stretch that is flat in every channel at once, or in at least six tenths of those that are not dead, is flagged and left out of the copy the channels are judged on ("The flat-line rule" below) |
| 4 | `drift` | `eegprep.clean_drifts` | `transition=(0.25, 0.75)`, `attenuation=80.0`, `method='fft'` | eegprep's default transition is (0.5, 1), so it is passed; the record holds the kernel's length and SHA-256 |
| 5 | `line_noise_measure` | `eegprep.functions.sigprocfunc.spectopo.compute_spectra` | defaults read from its signature (`percent=100`, `winsize=None`, `overlap=0`, `nfft=None`, `wintype='hamming'`) plus `frequencies_hz=[50,60]`, `peak='nearest_bin'`, `neighbor_bin_offsets=[-6,-5,-4,-3,-2,2,3,4,5,6]`, `statistic='mean_over_channels_of_db'` | measurement only, before and after step 6; the estimator, called `L`, is described below |
| 6 | `line_noise` | `eegprep.zapline_plus` | `noisefreqs=[f_peak]` (recorded as `noisefreqs='peak_near_mains'`: the peak within 0.5 Hz of the dataset's mains), `fixedNremove=1`, `adaptiveSigma=False`, `extra_pass_db=None`; every other Zapline-plus option at its default, read from eegprep's signature (`minfreq=17.0` and `maxfreq=99.0`, which an explicit frequency leaves unused, `detectionWinsize=6.0`, `coarseFreqDetectPowerDiff=4.0`, `coarseFreqDetectLowerPowerDiff=1.76091259055681`, `searchIndividualNoise=True`, `freqDetectMultFine=2.0`, `maxProportionAboveUpper=0.005`, `maxProportionBelowLower=0.005`, `adaptiveNremove=True`, `noiseCompDetectSigma=3.0`, `minsigma=2.5`, `maxsigma=5.0`, `chunkLength=0.0` (adaptive chunks), `winSizeCompleteSpectrum=300.0`, `detailedFreqBoundsUpper=[-0.05,0.05]`, `detailedFreqBoundsLower=[-0.4,0.1]`, `nkeep=0`, `segmentLength=1.0`, `minChunkLength=30.0`, `prominenceQuantile=0.95`); recorded `apply='eegprep.zapline_plus_apply'`, `projector_encoding='lowrank_factors_float64le_base64'` and the `rules` (`min_duration_s=8.0`, `components_cap_divisor=5`, `line_present_db=4.0`, `source_notched_db=-6.0`, `round_gain_db=1.0`, `second_round_db=3.0`, `max_rounds=2`, `engine_peak_tolerance_hz=0.05`, `chunks='detected_peak_only'`, and the constants of the `statistics`, the `collateral` and the `mains` survey) | only the dataset's mains, only where a line stands there, only in chunks with a detected peak, at most two rounds, a round that does not help undone; the stages kept are stored and applied with `eegprep.zapline_plus_apply` ("The dataset's mains" and "The line-noise step: Zapline-plus" below) |
| 7 | `bad_channels` | `eegprep.clean_channels` (RANSAC) or `eegprep.clean_channels_nolocs` | RANSAC: `corr_threshold=0.8`, `noise_threshold=4.0`, `window_len=5.0`, `max_broken_time=0.4`, `num_samples=50`, `subset_size=0.25`, and the seed 5489 that eegprep fixes inside (`rng_seed`, recorded, not an argument). Nolocs: `min_corr=0.45`, `ignored_quantile=0.1`, `window_len=2.0`, `max_broken_time=0.5`, `linenoise_aware=True`. Both branches also record the `rules` that gated the step | the branch rule is below |
| 8 | `bad_windows` | `eegprep.clean_windows` | `max_bad_channels=0.25`, `zthresholds=(-inf, 7)`, the defaults of eegprep's pipeline function `clean_artifacts` (recorded as `zthresholds=[null, 7.0]`: JSON holds no infinity); applied defaults read from the signature (`window_len`, `window_overlap`, `max_dropout_fraction`, `min_clean_fraction`, `truncate_quant`, `step_sizes`, `shape_range`) and the `rules` that gated the step (`short_recording_s=60`, `min_outside_flat_s=10`) | judged on the samples outside the flat stretches channels share ("The flat-line rule" below); the cleaned copy is discarded and the sample mask kept; a window is flagged for too much power only (until 1.0.0-b4 the call was 0.2 and (-3.5, 5.0)) |
| 9 | `qc` | `nemar_process.qc.floor_metrics` | `spectrum_hz=[1,70]`, `robust_amplitude='1.4826*MAD'`; recorded `rules` (`few_judged_share=0.5`) | measurement only, outside the flat stretches channels share; the rule names a recording in which too few channels were judged |

Steps 2 to 8 act on one working copy; the raw copy is dropped after the signal channels are selected, so a recording of an hour at 1 kHz with 128 channels (3.7 GB per float64 copy) is expected to need about three copies at its peak.
That figure is read from the steps and not measured (see [unverified.md](unverified.md)).
Every step rebinds `work = step(work, ...)` and never relies on whether eegprep copied or mutated its input (they differ: `clean_drifts` mutates in place).

### The rules

A rule is evaluated per recording from what was measured and is named in the record's `rules` and `skipped_steps`.
The thresholds are constants in `nemar_floor/steps.py` and `common/qc.py`, and a change to one is a recipe version bump (decision O4).
They are also recorded in the parameters of the step they govern, under `rules`, so that the plan hash changes with them even when every decision comes out the same: `short_recording_s`, `few_channels`, `min_located_channels`, `min_nolocs_srate_hz` and `min_outside_flat_s` on `bad_channels`, `short_recording_s` and `min_outside_flat_s` on `bad_windows`, `flat_all_min_s`, `dead_channel_share`, `flat_shared_share`, `flat_shared_min_channels` and `long_shared_flat_share` on `flatline`, `few_judged_share` on `qc`, and on `line_noise` Zapline-plus's least duration (`min_duration_s`), the cap's divisor, the two class thresholds, the two thresholds of the rule on rounds, the engine's tolerance for a chunk's peak, and the constants of the statistics, the collateral and the mains survey.
A step that was skipped has no parameters, so a recording that skipped a step records the reason and not the constant.

| Rule | Fires when | Effect |
|---|---|---|
| `signal-channels-typed` | some channel is not EEG or untyped, or, on the Zarr input, is left out for its unit (`excludedByUnit`, "The Zarr input") | those channels are left out of every step and written `n/a` / `not_assessed` |
| `unit-estimated` | on the Zarr input, the reader estimated a unit for an EEG or untyped row that states none | nothing by itself: it marks the recording for a spot check of its amplitudes (`reader_units.estimate`) |
| `most-eeg-rows-without-unit` | on the Zarr input, the rows left out as `no_unit_beside_stated` are more than half of the EEG and untyped rows | nothing by itself: the recording may have lost EEG, and `nemar-ica` warns of it (`most_eeg_rows_without_unit`) |
| `short-recording` | the duration is under 60 s | `bad_channels` and `bad_windows` are skipped (`too_short`) |
| `few-channels` | fewer than 4 channels reach the bad-channel step | `bad_channels` is skipped (`few_channels`); the count is of the channels that remain after flatline, because that is what the step receives |
| `few-channels-judged` | the bad-channel step judged half of the signal channels or fewer, and `short-recording`, which says by itself why no channel was judged, did not fire: a channel rejected as flat, or that no criterion could judge, was not judged, and no channel was when the step was skipped (`few_channels`, `sampling_rate_too_low`, or `too_short` with under 30 s outside the flat stretches) | nothing by itself: the recording succeeds with too few assessed channels, which a person should look at, the table's `pct_judged_channels` is at most 50, and `nemar-ica` warns of it (`few_channels_judged`) |
| `long-shared-flat` | the stretches flat in most channels, less what is flat in every channel, are more than a tenth of the recording ("The flat-line rule" below) | nothing by itself: the channels were judged on the rest, a person should see whether rightly, and `nemar-ica` warns of it (`long_shared_flat`) |
| `locations-usable` | more than half of those channels (eegprep's RANSAC refuses exactly half, sccn/eegprep#650), and at least 4, have finite X, Y and Z, and their unit-length position vectors have numerical rank 3; a channel without finite X, Y and Z reaches RANSAC with no position | the RANSAC branch; otherwise the nolocs branch |

Other recorded skips: `all_channels_are_signal`; on `line_noise`, in this order, `mains_undetermined` (the dataset has no mains), `frequency_not_measurable` (the estimator has no value at the mains: its neighborhood does not fit under the Nyquist bin, below 112 Hz for 50 Hz and below 132 Hz for 60 Hz), `too_short` (under 8 s, the least Zapline-plus accepts: its whole-recording spectrum takes windows of an eighth of the recording, at least 1 s) and `too_few_channels` (one or two channels: the method's cap of `round(C / 5)` components is 0); and `sampling_rate_too_low` (the nolocs branch needs more than 110 Hz).
Whether the line-noise step changes a recording is the floor's rule, not Zapline-plus's detection: the dataset's mains, the class the spectrum shows there and the rule on rounds decide ("The line-noise step: Zapline-plus" below).
The rank test exists because `clean_channels` raises nothing for positions that are one point, a line or a plane through the origin, and removes six to ten of nineteen channels; it is a rank test and not a decomposition of data.

### The flat-line rule

`clean_flatlines` flags a channel that is constant for more than 5 s, and removes nothing when it flags every channel.
Until 1.0.0-b4 a pause every channel shares (an amplifier that stopped, a recording padded at its end) therefore failed the whole recording as `all_channels_flat`.
A stretch that is flat in every channel is a property of the recording, not of a channel.
A channel is constant between two consecutive samples when the absolute difference is under `max_allowed_jitter` times the float64 machine epsilon, the test `clean_flatlines` applies.
A run of at least 1.0 s in which every signal channel is constant at once is an all-channel flat stretch (`pipeline.flat_stretches`); each is a row of `_badsegments.tsv` and `_samplemask.tsv` with the label `flat_segment` and the reason `flat_all_channels`, and the `flatline` step records them (`nFlatAllChannels`, `flatAllChannelsS`, `flatAllChannels` as `[start, stop)` sample indices).
`clean_flatlines` is called, with the unchanged call, on each side of those stretches (`pipeline.flat_outside`), and the channels it finds flat on any side are removed from the full copy; the samples themselves stay, because the floor cuts nothing.

A stretch most channels share is the recording's too (from 1.0.0-b8, nemarOrg/nemar-process#221).
In nm000145 v1.0.3, sub-1, 127 of 128 channels go flat over the last 35 s of 3,117 s, each at its own time, so no second is flat in all of them and `clean_flatlines` rejected the 127 for the whole recording.
Two rules follow the all-channel one (`pipeline.shared_flat`), with the same test of constant and the same least length, `flat_all_min_s`:

1. A channel is dead when its constant runs of at least 1.0 s cover more than half (`dead_channel_share`) of the samples outside the all-channel stretches.
   A dead channel is rejected as flat, whether or not `clean_flatlines` flags it, and takes no part in the second rule, so a cap of dead channels cannot make the whole recording look like a dropout.
2. Among the other channels, a run of at least 1.0 s in which at least six tenths of them (`flat_shared_share`), and at least two channels (`flat_shared_min_channels`), are constant at once is a shared flat stretch.
   It is a row of the segment tables with the label `flat_segment` and the reason `flat_most_channels`, and `clean_flatlines` judges each side of it, like an all-channel stretch's.

An all-channel stretch keeps its reason: a shared stretch that is the same stretch is not written again, and one that is longer, because the channels stop at different times, is a row beside it, so the two overlap.
The `flatline` step records the shared stretches (`nFlatMostChannels`, `flatMostChannelsS`, `flatMostChannels` as `[start, stop, channels]`, the last the most channels constant at once in it, `flatMostChannelsOnlyShare`, the share of the recording they take outside the all-channel ones, and `nChannelsNotDead`, the channels they were counted among) and the dead channels (`deadChannels`), each only when there is one, so a recording without any is recorded as before.
A channel that is flat for more than 5 s on one side of a stretch is still rejected, and that includes one that stopped more than 5 s before six tenths of the channels had.
A run never continues across a stretch, so a channel that stopped 3 s before the others and came back 3 s after them is kept.

The share is 0.6 and not a half so that an amplifier for half of the cap that stops is not a dropout: that half is rejected, as before.
In the constant runs of 248 public recordings (195 datasets) the value 0.6 rejects the same channels as 0.5.
In nm000145 sub-1, the one of them the rule changes, any share up to 0.64 keeps all channels and 0.65 rejects 11: the first channel stopped 4.2 s before six tenths of them had, against the 5 s of `clean_flatlines`.
When the shared stretches take more than a tenth of the recording (`long_shared_flat_share`), the rule `long-shared-flat` says so.

There is a cliff at half of the recording.
A channel that is flat for up to half of the samples outside the all-channel stretches is judged on the rest, and one that is flat for one sample more is dead.
So a dropout in all channels but one that takes 50 percent of a recording costs no channel and is flagged `long-shared-flat`, and one that takes 51 percent rejects them all: the step is then skipped (`few_channels`) and the rule `few-channels-judged` fires.
A pause that every channel shares has no such limit, because it is taken out before the dead channels are looked for.

`all_channels_flat` remains for a recording in which every channel is dead or still flat for `clean_flatlines` on a side, or in which no sample lies outside the stretches; its row's detail states the whole seconds that lie outside them (`seconds_outside_flat_<n>`).
The window step judges the windows outside the stretches too, from 1.0.0-b8 (`pipeline.bad_windows`).
`clean_windows` fits each channel's clean power to the power of all its windows and allows for a tenth of them to be dropouts, so a longer stretch spoiled the fit: on the fixture with its tail held constant in every channel, every other window was good at a tail of 15 percent of the recording and none from 20 percent on.
It is now called, with the unchanged call, on a copy that holds the samples outside the stretches, joined, and its mask is put back in the recording's own samples; at tails of 5 to 60 percent the good share of the rest is then 53 to 68 percent, against 61 for the fixture without one.
A window across a join is judged like any other: `clean_windows` measures nothing but the root mean square of a window's samples, so the step where two sides meet adds no power, and such a window is bad only when the signal of one side is; its samples on both sides are then bad, under a second in all.
The samples of a stretch are never a `bad_window`: they are bad for the stretch's own reason.
With fewer than 10 s outside the stretches (`min_outside_flat_s`) the step is skipped (`too_short`), because `clean_windows` raises under eleven windows, 4.4 s.
A recording without a stretch is judged whole, as before.

The bad-channel step judges the channels outside the stretches too (`pipeline.remove_bad`).
Both of eegprep's functions reject a channel for the share of windows in which it does not correlate with the others, and a stretch gives windows that say nothing of it: with 20 of 32 channels flat for the last 45 percent, RANSAC rejected the 20, and with a tail of 25 percent it kept a channel that was unrelated to the others for half of the rest.
The function is now called, with the unchanged call, on the samples outside the stretches, joined, and only its decision is used: the channels it removes there are removed from the whole copy.
Its windows follow each other without overlap (5 s for RANSAC, 2 s without locations), so a join lies in one window, or in two when the filter eegprep applies first reaches over a boundary.
The step between the two sides is in that window's correlation, which may fail or pass a channel there; it counts as one window of the share a channel is allowed (40 and 50 percent).
A recording of many short stretches therefore has many such windows, and its channels are judged on them.
With fewer than 30 s outside the stretches (`min_outside_flat_s`) the step is skipped (`too_short`): 30 s are five windows of RANSAC, of which two may fail.

The robust amplitude and the spectrum of `_qc.json` are measured outside the stretches as well; in the spectrum, a join lies in one window of 1 s.
Zapline-plus, the drift filter, the line-noise excess and the survey of the mains still read the whole recording.
`nemar-ica`'s ASR and decomposition do too ("Known limits" below).

The samples of a stretch are not good samples: `percentGoodSamples` and `nemar-ica`'s good-sample mask leave them out, whatever the window step, which no longer flags a window for too little power, says of them.
Finding the stretches and the dead channels is method logic held in the recipe, the second exception `tests/recipes/test_upstream_first.py` names (`flat_stretches`, `shared_flat`, `remove_bad` and `bad_windows`); it goes when `clean_flatlines` tells a stretch channels share from a flat channel and `clean_channels`, `clean_channels_nolocs` and `clean_windows` can leave one out.

### The line-noise estimator

It is the legacy `linenoise_magn` of the NEMAR pipeline, kept for continuity: eegprep's `compute_spectra` (Welch estimates, 1 s symmetric Hamming windows, no overlap, all of the data) on the working copy after the drift filter, the mean over channels of the dB at the bin nearest the line frequency minus the mean over channels and over the ten bins `ind-6..ind-2` and `ind+2..ind+6`.
It differs from the legacy value in two ways, on purpose: all of the data is used where the legacy call used 10 percent, and both frequencies are evaluated.
It is called `L` below.
It is measured at 50 and 60 Hz before and after the line-noise step (`beforeDb`, `afterDb`), and the table reports it at the dataset's mains.
It has three uses since 1.0.0-b5: the survey that decides the dataset's mains votes with it, a second round of the line-noise step runs while it stands above 3 dB at the mains, and a recording with a round kept is `cleaned` at or under 3 dB there and `reduced` above.
After a kept round the spectrum is measured again, so `afterDb` is a measurement and not a copy of `beforeDb`; Zapline-plus leaves the line bin about level with its neighbors (an excess near 0 dB), where a band-stop carves a notch (an excess of about -5 dB).

### The dataset's mains

A dataset has one mains, the power-line frequency of its recording site: 50 Hz, 60 Hz, or none.
The line-noise step may clean that frequency and no other.
The recordings decide it, then the dataset's declared value, then nothing (`nemar_floor/mains.py`).

The survey.
Before any recording is processed, the command measures `L` at 50 and at 60 Hz for every recording of the dataset, on the copy the line-noise step receives (the floor's first four steps, then the estimator).
It surveys the whole dataset also in a run restricted to some recordings (`--recording`), so that a rerun of a sample gets the same mains as a run of the dataset.
The number surveyed is the number of recordings for which `L` has a value at 50 or at 60 Hz.
The survey catches only a recording's own declared failure, the word its row would carry (a loader's refusal such as `load_failed`, or a failure of one of the first four steps such as `all_channels_flat`); any other error ends the run, as it would while a recording is processed.
A recording that fails for a permanent reason gives no vote and is counted in the block's `unopened`, by its failure code; it is the same on every run, so no share of such recordings refuses the run, and the rule's least count of 2 votes already guards thin evidence.
A recording that fails for a reason a rerun might not meet (`read_unavailable`, an allocation failure, `internal_error`, `disk_error` or `time_budget`) ends the run before any recording is processed (exit 6, `prepare_refused: <code>`), and nothing is keyed: a mains decided without a recording a rerun would read is not a function of the input.
A recording above the job's load bound gives no vote and gets its own `out_of_memory` row when selected for the run.
The summary reports this retryable platform outcome in `unopened.platform.out_of_memory`, with a sorted `channel_samples` list containing one size per affected recording and `granted_mib` for the job (null when it has no explicit grant).
The declared power-line frequency is metadata: the survey reads it from every recording that loads, whether or not its signal passes the first four steps (a recording whose channels are all flat still states one).
On the Zarr input the survey reads the stores through a source of its own, so the run's account of the stores in its scope holds only what its recordings read; the survey's bytes, requests and hosts are added to the run's counts.

Its cost.
The survey reads every recording once more than a run without it did: on the Zarr input, a run of one recording reads the whole dataset.
It runs in the run's own process, one recording after another, before the first recording is processed: a run of 2 recordings of a dataset of 181 stores on the Zarr input took 12 min 28 s, because it surveyed all 181.
The local progress file is begun before it, with the recordings discovered and none running, so the run is not silent meanwhile, and the survey writes one line to standard error when it ends: `survey recordings=<n> surveyed=<n> unopened=<n> mains=<hz> basis=<word> seconds=<s>`.
Running it in the worker pool, and reusing a mains block an earlier run of the same input and version decided, change no output and are not done yet (nemarOrg/nemar-process#176).

The votes.
For each of the two frequencies a recording gives at most one vote.
A notch vote: `L` there is at most -3.0 dB (the source filtered that frequency out, which a site does to its own mains).
A plain line vote: `L` there is at least 3.0 dB, and no stimulation frequency the recording declares has a whole multiple within 0.5 Hz of the frequency.
A line vote with harmonic: `L` there is at least 3.0 dB, and such a multiple exists (a response to the stimulation would stand there too).
A recording's declared stimulation frequencies are the keys of `trial_types` of its store in the serving index that read as numbers between 3 and 45; a recording of a dataset directory declares none, so every line vote there is plain.

The rule.
A count `a` for one frequency against a count `b` for the other decides for the first when `a` is at least 2 and at least `2 × b`.
The mains is the first of these that applies, and its basis is the word:

| Basis | When |
|---|---|
| `notch` | the notch votes decide for a frequency, and its count is at least a tenth of the surveyed recordings |
| `line` | the plain line votes decide for a frequency |
| `line_with_harmonic` | the plain line votes and the line votes with harmonic, added, decide for a frequency |
| `declared` | none of the three applies (the recordings cannot decide) and the dataset has a declared value: the mains is that value |
| `undetermined` | none of the three applies and the dataset has no declared value: the dataset has no mains |

The dataset's declared value is the `PowerLineFrequency` the recordings' metadata state, when it is 50 or 60 and every recording that states one states the same; otherwise there is none.
A mains decided by `declared` was not confirmed by the recordings: a converter's default is a declared value too, and it was wrong in three of the 19 datasets the rule was checked on, which is why it decides only when the recordings cannot.
The rule gives those 19 datasets the mains their recordings show (`tests/recipes/test_mains.py` holds each row).

The dataset record states the mains block (`extensions.nemar.mains`): `mains_hz` (50, 60 or null), `basis`, `surveyed`, `votes` (`notch`, `line` and `line_with_harmonic`, each with its count at `"50"` and `"60"`), `declared_hz` (or null), `declared_differs` (the declared value is 50 or 60 and differs from a mains the recordings decided), `stimulation_harmonic_at_mains` (some recording declares a stimulation frequency with a whole multiple within 0.5 Hz of the mains) and `unopened` (counts by permanent failure code and `platform` when the job's memory bound prevented a read; `{}` when it opened every recording).
It also states `line_steps`, the count of the recordings that succeeded by the status word of their line-noise step, every word listed.
A merge (`aggregate`) states the block of the input that surveyed the most recordings; inputs in which a recording succeeded must agree on the mains and its basis, or the merge is refused (`mains_disagree`).
A recording processed outside a run (a test, a library call) is its own dataset: one recording's votes never decide, so its mains is its declared value, or none.
The constants are recorded in the `line_noise` step's parameters (`rules.mains`), so the plan hash changes with any of them.

### The line-noise step: Zapline-plus

`line_noise` removes line noise with Zapline-plus (Klug and Kloosterman 2022, on ZapLine, de Cheveigne 2020), the port in sccn/eegprep#1061 (`eegprep.zapline_plus` and `eegprep.zapline_plus_apply`), in place of the two conditional band-stops of `1.0.0-b2` (nemarOrg/nemar-process#142).
The reason is `nemar-ica`, which decomposes the floor's own working copy (floor-then-ica): independent component analysis must decompose ZapLine- or CleanLine-cleaned data, because a notch degrades the decomposition (the owner's ruling of 2026-12-01); a notch stays acceptable only for display and inference once the weights exist.

Why 1.0.0-b5 changed it.
Until 1.0.0-b4 the step let Zapline-plus search 47 to 63 Hz for noise frequencies on its own.
On data that were notch-filtered at acquisition that search finds the shoulder of the notch, and the method then removes spatial components in every chunk, whether or not the chunk shows a peak.
An experiment on 25 recordings of the canary datasets (the datasets a new recipe version is run on first, before it runs on every dataset) and 21 synthetic recordings measured that step and five candidate designs: the shipped step cleaned a frequency that is not the mains in 17 of the 25 recordings and removed components without a detected peak in 5,176 chunks, and the design built here did neither in any of the 46 cases and left untouched all 21 cases that have nothing to clean.
The design, and the 1.0 dB of the rule on rounds, rest on those 25 recordings.

Placement.
It runs after `flatline` and `drift` and before `bad_channels` and `bad_windows`.
Flat channels go first, so the spatial filters span live channels only.
It follows the drift high-pass, the order EEGLAB practice gives line-noise removal (a high-pass, then CleanLine or Zapline-plus, then clean_rawdata's channel and window rejection).
It precedes the bad-channel and window steps because line noise inflates `clean_channels`' noise criterion and its RANSAC correlation and `clean_windows`' amplitude z-scores: PREP removes line noise before it detects bad channels, and the BeMoBIL pipeline, by the Zapline-plus author, runs Zapline-plus before `clean_channels`.
The fixture shows it: with its 7.5 dB line at 60 Hz left in, RANSAC removes O1 and T6; with the line taken out it removes none.

The statistics.
All are computed on one copy of the data, channels by samples (`common/qc.py`).
`S(f)` is the mean over channels of `10 log10` of the Welch spectrum the engine's own `pwelch` returns (a Hann window, half overlap, padded to a power of two) for a window of `round(max(1.0, min(300.0, duration / 8.0)) × rate)` samples, a window that is not floored to whole seconds as the engine floors its own.
`f_peak` is the frequency of the largest `S` within 0.5 Hz of the mains (the first, when several are equal).
`E`, the peak statistic, is `S(f_peak)` minus the mean of `S` over the two bands from 1 to 3 Hz below and above `f_peak`.
`N`, the dip statistic, is the median of `S` within 0.25 Hz of the mains minus the mean of `S` over the two bands from 1.5 to 3 Hz below and above the mains.
`R(a, b)`, a share of power removed, is one minus `10 ** ((mean_after - mean_before) / 10)`, where each mean is over channels and over the bins from `a` to `b` Hz of `10 log10` of the Welch spectrum (SciPy's `welch`: Hann, windows of 4 s, overlap of 2 s, no detrending) of the copy re-referenced to its channel average; a negative value means power rose.

What a recording gets, in this order.
`mains_undetermined` when the dataset has no mains.
`frequency_not_measurable` when `L` has no value at the mains (the rate leaves no neighborhood for it under Nyquist: under 112 Hz for 50 Hz, under 132 Hz for 60 Hz).
`too_short` when the recording is shorter than 8 s, the least Zapline-plus accepts.
`too_few_channels` when `round(C / 5)`, the most components the method lets a chunk remove, is 0 (one or two channels), with `C` the channels the step receives.
Those four are skips: nothing is examined and nothing is stored.
Otherwise `f_peak`, `E` and `N` are computed at the mains on the copy the drift filter left.
When a band that `E` or `N` reads holds no bin of the grid of `S` (the band within 0.25 Hz of the mains, on the coarse grid of a short recording), or a value of `S` that they read is not finite (a bin of no power, such as a channel of exact zeros gives), the recording is not assessed: it is `frequency_not_measurable` with the detail `no_bin_in_band` or `zero_power_bin` in its block (`no_bin_in_band` when both hold), nothing is fitted and nothing is stored.
Otherwise they give the recording's class: `line_present` when `E` is at least 4.0 dB; otherwise `source_notched` when `N` is at most -6.0 dB; otherwise `no_line`.
Only a `line_present` recording is fitted; every other recording keeps its samples as the drift filter left them, the same bytes.

The frequency given to the engine.
Zapline-plus looks for each chunk's peak strictly within 0.05 Hz of the frequency it is given, on a spectrum of the chunk with one window as long as the chunk.
`S` lies on a grid of `rate / nfft` (its window padded to a power of two), so `f_peak` can lie up to half that grid from the line.
When half the grid of `S` is at most 0.05 Hz, the frequency given is `f_peak`.
When it is above 0.05 Hz (a recording under about 66 s, at 250, 500 or 1,000 Hz alike), the line can lie outside the engine's search, and whether it did depended on where the mains fell on the grid: before this rule, a clean line at 50 Hz in recordings of 10 and 14 s was not cleaned and one at 60 Hz was.
The frequency given is then located the same way, the largest value within 0.5 Hz of the mains, on the engine's `pwelch` of the copy before with one window as long as the copy, whose grid is the finest the copy gives.
The class and `E`, before and after each round, stay on `S`.
The rule was tested on synthetic recordings only (16 channels, 10, 14, 30 and 60 s, at 250, 500 and 1,000 Hz, a line at 50 or 60 Hz: the frequency given is within 0.05 Hz of the line and every one ends `cleaned`, and without the line every one is untouched); no recording of the experiment above is that short, and each of its 46 cases has `f_peak` given unchanged.

One round.
A round takes a copy and the frequency given, and returns a copy: `eegprep.zapline_plus` with `noisefreqs=[<the frequency given>]`, `fixedNremove=1`, `adaptiveSigma=False` and `extra_pass_db=None`, every other option at its default (read from eegprep's signature and recorded with the step, so the plan hash changes with any of them).
Its report holds exactly one stage.
Every chunk of that stage in which Zapline-plus detected no peak (`foundNoise` false) has its removal set to nothing, and the stage is applied to the round's input with `eegprep.zapline_plus_apply`.
With the adaptive loop off, each chunk's fit depends on that chunk alone, so setting a chunk's removal to nothing before the stored filters are applied equals never fitting it.
That selection of chunks is method logic held in the recipe, an exception to the rule that recipes hold none (`tests/recipes/test_upstream_first.py` names it); it goes when eegprep offers it as an option.
The fixed count stays 1 because under 9 channels the method's own rule for the number of components cannot choose any.
The step checks that the report holds one stage and that no chunk removes more than `round(C / 5)` components, and fails the recording otherwise (`step_failed` at `line_noise`, `StageUnexpected`).
`tests/recipes/test_line_noise.py` holds a round to a reference written with eegprep's two public functions alone, sample for sample (a largest absolute difference of 0.0).

At most two rounds, and a round that does not help is undone.
With `x0` the copy before and `E0` its `E`: the first round gives `x1`, with `E1`.
When `E0 - E1` is under 1.0 dB, the round is undone: the recording keeps `x0`, no stage is stored, and its status is `not_reduced`.
Otherwise the first round is kept; when `L` at the mains on `x1` has a value above 3.0 dB, a second round runs on `x1` with the same frequency given, giving `x2` with `E2`; it is kept when `E1 - E2` is at least 1.0 dB, and otherwise undone, so the recording keeps `x1`.
`E1` and `E2` are computed as `E` is defined, with the peak located again on the copy they are measured on.
The 1.0 dB was set after the numbers of the 16 recordings with a line (of the 25) were seen: it is a post-hoc choice, to be checked on recordings it was not chosen on.

The status word, one per recording (`line_step` in the table, `lineNoise.status` in `_filters.json`).

| Status | When | Samples |
|---|---|---|
| `cleaned` | a round was kept, and `L` at the mains after the step is at most 3.0 dB | changed |
| `reduced` | a round was kept, and `L` at the mains after the step is above 3.0 dB | changed |
| `not_reduced` | a line stood there and the first round did not lower it by 1.0 dB | unchanged |
| `no_line` | no line and no source notch at the mains | unchanged |
| `source_notched` | no line, and the source filtered the mains out | unchanged |
| `mains_undetermined` | the dataset has no mains (skip) | unchanged |
| `frequency_not_measurable` | `L` has no value at the mains, or a band that `E` or `N` reads holds no bin of `S` (detail `no_bin_in_band`), or `S` has a bin of no power where they read it (detail `zero_power_bin`) (skip) | unchanged |
| `too_short` | under 8 s (skip) | unchanged |
| `too_few_channels` | `round(C / 5)` is 0 (skip) | unchanged |

The four skips are recorded as the step's skip reason (`skipped_steps`); under the other five the step ran and its record states the status, and `no_line`, `source_notched` and `not_reduced` are steps that ran and changed nothing.
A stage is stored if and only if the word is `cleaned` or `reduced`.

The collateral is measured and recorded, and discards nothing.
For a recording with a round kept, the step records `R(mains - 11, mains - 1)` (`below`), `R(8, 13)` (`alpha`) and `R(20, 30)` (`beta`), signed, between the copy before and the copy after the whole step: once over all channels the step received (`allChannels`), and once over the channels the bad-channel step keeps, re-referenced to their own average (`keptChannels`).
When the bad-channel step is skipped or keeps every channel, the second set equals the first.
The measure cannot tell brain signal from noise that travels with the line, so the floor records it and judges nothing on it: a step that raises power is stored with negative values and kept.

What is stored, and what is applied.
Zapline-plus cuts the recording into chunks where the noise's spatial covariance changes (at least 30 s each, about one a minute or two), and fits one spatial filter per chunk, applied as `y = s + r - mixing (unmixing r)` (`s` the chunk smoothed by a boxcar of one line period, `r` the rest with its mean removed): `unmixing` (`k` by channels) gives ZapLine's normalized noise reference and `mixing` (channels by `k`) its regression weights, `k` at most the components the chunk removes.
`nemar_floor/linenoise.py` stores them as they are reported, in the one encoding it reads, `lowrank_factors_float64le_base64` (`projectorEncoding`; any other encoding is refused): per chunk `factorComponents` (`k`) and `unmixing` and `mixing` as float64, little-endian, row-major, base64, null for a chunk that removes nothing.
That is `16 * C * k` bytes a chunk where the whole channels-by-channels matrix would be `8 * C * C` (21,848 bytes of base64 at 256 channels and 4 components, where the matrix would take 699,052).
The floor fits (`pipeline.examine_and_fit`, which calls `linenoise.fit`), and then applies the stored stages to the post-drift copy with `eegprep.zapline_plus_apply` (`pipeline.apply_stored`); `replay` calls `apply_stored` with the stages the floor stored, and never examines or fits.
The two are therefore one function of the data and the stored stages (gate I1), and because `zapline_plus_apply` applies the factors as the fit does, on one host and one CPU the samples the floor hands on are, byte for byte, the ones the rounds computed (`tests/recipes/test_line_noise.py`).

`_filters.json` holds, under `lineNoise`, beside the measurement (`candidatesHz`, `powerLineHzDeclared`, `beforeDb`, `afterDb`, `remeasured`):

| Key | What |
|---|---|
| `mainsHz`, `mainsBasis` | the dataset's mains (50, 60 or null) and its basis word |
| `class` | `line_present`, `source_notched` or `no_line`; null under a skip |
| `status` | the status word |
| `peakHz` | `f_peak` on the copy before; null under a skip |
| `peakDbBefore`, `peakDbAfter` | `E` before and after the step (six decimals; equal when nothing changed; null under a skip) |
| `dipDbBefore`, `dipDbAfter` | `N` before and after the step, likewise |
| `excessDbBefore`, `excessDbAfter` | `L` at the mains before and after the step (three decimals; null when the dataset has no mains or `L` has no value there) |
| `roundsFitted`, `roundsKept` | 0 to 2 each |
| `rounds` | one entry per fitted round, kept or undone, in order: `round` (1 or 2), `kept`, `frequencyHz` (the frequency given to the engine), `gridHz` (the grid it was located on: that of `S`, or of the one-window spectrum on a coarse grid), `nChunks` and `nChunksWithPeak` (the chunks of the round and those in which Zapline-plus detected a peak); so an undone round says whether no chunk had a peak or the fit did not help; `[]` when nothing was fitted |
| `detail` | for a recording `frequency_not_measurable` because of its spectrum, `no_bin_in_band` (a band the statistics read holds no bin) or `zero_power_bin` (a bin of no power); null otherwise |
| `collateral` | `{"allChannels": {"below", "alpha", "beta"}, "keptChannels": {...}}`, six decimals, signed; null when no round was kept |
| `zapline` | the kept stages; null when no round was kept |

`zapline` holds `function`, `apply`, `projectorEncoding`, `nChannels`, `nSamples`, `frequencyHz` (the frequency given to the engine: `f_peak` unless the grid of `S` was coarse) and `stages`, one entry per kept round in order, each with its `round` (1 or 2), its `frequencyHz` and its `chunks`, each with `start` and `stop` (sample indices, stop exclusive), `noisePeakHz`, `smoothingPeriod` (samples), `componentsRemoved`, `foundNoise`, `factorComponents`, `unmixing` and `mixing` (null when it removes nothing).
A stored object in which a chunk without a detected peak removes a component, or a chunk removes more than `round(C / 5)`, is refused when it is read.
The step's record carries the same values without the factors (its `qualityMetrics`: the keys above but `collateral` and `zapline`, and per kept stage `nChunks`, `nChunksWithPeak` and `componentsRemoved`), read from the stored block alone, so a replay states them without fitting.
The dataset's decisions file carries each recording's whole block, factors included: a replay from that file applies them.
`_qc.json` keeps `lineNoise.mainsHz`, `mainsBasis`, `status`, `peakDbBefore`, `peakDbAfter` and `roundsKept` beside `beforeDb`, `afterDb` and `removedHz`, and the recipe metric `lineNoiseResidualDb` is `E` after the step, for a recording with a round kept (null otherwise).

Determinism.
Zapline-plus draws no random number; eegprep limits BLAS to one thread inside the call and the floor pins every pool to one around the run, so two runs on one host, one CPU and one image store the same bytes (`tests/recipes/test_line_noise.py`, `tests/recipes/test_determinism_runs.py`).
Across hosts or CPU kinds nothing is promised beyond what was observed (the "Determinism" section below): ZapLine's eigendecompositions and products run in the BLAS and LAPACK kernels the CPU selects, which may round differently, and the line-noise step sits before RANSAC and the windows, so a last-bit difference there reaches the decisions only if one sits on a threshold.

Cost.
A round costs what one Zapline-plus fit costs: on one thread, a 64-channel, 30-minute synthetic recording at 250 Hz took 8.6 s to fit and a 256-channel, 10-minute one 22.3 s (measured at 1.0.0-b3; a recording with two rounds fits twice).
For a recording with a round kept, the step holds the copy before beside the copy after until the bad-channel step has run, for the collateral: one float64 copy (8 bytes per channel-sample) more than 1.0.0-b4 held there.
A second round holds the first round's copy beside the copy before while Zapline-plus fits it, one copy more than a first round.
The engine's own cleaned copy is dropped as soon as a round has its report, the opened copy is not kept once the flat-line step has handed on its own, and the collateral's spectrum is taken eight channels at a time.
The survey's memory is released before the first recording and again at the start of every recording (the garbage collector, then the C library's `malloc_trim`), so the width rule's figure (88 bytes per channel-sample, 110 under its margin) is a recording's own share and not the survey's high-water mark.
The release returns memory to the system only under glibc, as in the image; on another C library (macOS, musl) only the garbage collector runs and the process keeps what its allocator retains.
`malloc_trim` shrinks only the main heap, and the survey reads on threads, whose heaps glibc shrinks only when a free passes its trim threshold, a threshold that one large free raises; so before the survey, and in each worker before its first recording, the floor fixes glibc's trim and mmap thresholds at 128 KiB (`mallopt`, `fix_malloc_thresholds`), and the thread heaps return what they free.
The setting applies under glibc only; on another C library nothing changes.
Zapline-plus recommends a rate of 250 to 500 Hz and logs a warning above 500 Hz; the floor does not resample, so a long recording at a high archive rate costs more (the Zarr serving copy is at most 250 Hz).

What it leaves.
Only the mains: a line at any other frequency is left as it stands, and so are the harmonics of the mains whose spatial pattern is not the fundamental's.
A recording whose source filtered the mains out (`source_notched`) is left as it is; `nemar-ica` decomposes it, labeled with a warning.
A line no single spatial component carries is left (`not_reduced`): one component a round at fewer than 9 channels, and at most `round(C / 5)` above.
Harmonics as strong as the fundamental, each with a spatial pattern of its own, can take the components a round removes: the peak at the mains then stays, the round is undone, the samples are left as they were and the word is `not_reduced`; this is a known limit, which a synthetic case of 16 channels at 500 Hz pins (`line_with_harmonics` of `tests/floor_replay_support.py`, run by `tests/recipes/test_floor_replay_identity.py`), and none of the experiment's 16 recordings with a line behaved so (every kept first round lowered `E` by at least 3.1 dB).
A recording can end `cleaned` with `line_db_before` under 3 dB: the class reads `E`, a narrow peak on `S` (bins of a few hundredths of a hertz or less), while `L` reads bins of 1 Hz, which a narrow line barely raises, so a line that stands well above its neighbors in `E` (15.9 dB in one recording whose `L` was 0.9 dB) is fitted and cleaned while `L` stays under the 3 dB of the vote and of `cleaned`.
What a cleaned line leaves is the boxcar's: the smoothed part `s` is never touched by a component, and the boxcar of `T` samples (taps `[1, ..., 1, T - floor(T)] / T`) has zeros at the line and its harmonics only when `T` is a whole number.
A 50 Hz line at 200, 250, 500 or 1,000 Hz has a whole period (4, 5, 10, 20 samples) and leaves nothing in `s`; a 60 Hz line at 200 Hz has 3.33 samples, and the boxcar passes it at -23.4 dB (at 128 Hz -20.4 dB, at 256 Hz -29.1, at 250 Hz -31.6, at 500 Hz -39.9, at 1,000 Hz -52.0).
The second round takes most of that out when it runs: on the 200 Hz fixture with a 60 Hz line of the same gain on every channel added, two rounds are kept and the excess falls from 26.4 dB to 3.7 dB, which is still above 3 dB (`reduced`; gate I1's case `fixture_line_60`).
A recording that ends `reduced`, `not_reduced`, `too_short`, `too_few_channels` or `mains_undetermined` may hold line noise beyond what the floor cleaned, and `nemar-ica` warns of it (`line_noise_beyond_floor`).

## What is written

```text
product/
  desc-nemarfloor_signalJourney.json              dataset record (at most 256 KB)
  desc-nemarfloor_recordings.tsv                  every recording, one row each
  desc-nemarfloor_dataquality.json                the dataset's QC in one small file (at most 65,536 bytes)
  desc-nemarfloor_decisions.json                  every recording's decisions, for a recipe that starts from the floor
  desc-nemarfloor_runner.json                     the job's runner facts: private, named by no other file ("Runner facts")
  sub-<id>/[ses-<id>/]eeg/
    <entities>_desc-nemarfloor_signalJourney.json  the canonical record: carries the decisions the next four files project
    <entities>_desc-nemarfloor_channels.tsv
    <entities>_desc-nemarfloor_badsegments.tsv    absent when bad_windows was skipped and no flat stretch is shared
    <entities>_desc-nemarfloor_samplemask.tsv     the same segments as sample indices; absent likewise
    <entities>_desc-nemarfloor_filters.json
    <entities>_desc-nemarfloor_qc.json
    <entities>_desc-nemarfloor_eeg.bzx            the cleaned EEG: on the Zarr input only, absent when skipped ("The cleaned EEG")
```

`desc` is the last entity of a BIDS name and the label is the recipe id without its hyphen; a source that already has `desc-<x>` gets `desc-<x>nemarfloor`.
The names come from one module, `common/naming.py`, which the next recipe reuses with its own label.
All text is UTF-8 with `\n` line ends and a final newline; a missing value is `n/a`.
Floats are rounded with `round(float(x), n)` (percentages 4 decimals, dB 3, uV 4, seconds and rates 6) and written in TSV with fixed decimals so the text is stable.

`_channels.tsv` has the columns `name`, `type`, `status`, `status_description`, `nemar_reason`, and every channel of the file in source order.
A channel is `good` only when a criterion judged it.
A channel that nothing judged is `n/a` with the reason `not_assessed`, never `good`: a non-signal channel, any signal channel when `bad_channels` was skipped, and a signal channel without coordinates on the RANSAC branch at a sampling rate of 100 Hz or below.
The reasons are `flatline`, `ransac_correlation_or_noise`, `no_locs_correlation`, `noise_only` and `not_assessed`.
`clean_channels` correlates only the channels that have coordinates with their RANSAC reconstruction, and its noise criterion runs only above 100 Hz.
Above 100 Hz a signal channel without coordinates is therefore judged on noise alone: it is `good` or `bad` with the reason `noise_only`, and its description says there were no coordinates.
The `bad_channels` step names these channels in its metrics (`noiseOnlyChannels` and `notAssessedChannels`).
`_badsegments.tsv` has `onset`, `duration`, `label`, `nemar_reason`: one row per maximal run of False in the window step's sample mask (`bad_window`, `clean_windows`) and one per flat stretch channels share (`flat_segment`, with the reason `flat_all_channels` or `flat_most_channels`; "The flat-line rule" above), in time order.
It is absent when the window step was skipped and no such stretch was found, because an empty file would claim there are no bad segments.
`_samplemask.tsv` is the same decision in samples, so that a consumer applies the bad windows to the samples the QC read without converting seconds:
its columns are `start_sample` (the 0-based index of the first bad sample, in the samples the floor read), `stop_sample` (exclusive, so a row is the half-open range `[start_sample, stop_sample)`), `label` (`bad_window` or `flat_segment`) and `nemar_reason`, one row per maximal run of False in the window step's sample mask and one per flat stretch channels share, in order.
Each row is the matching `_badsegments.tsv` row multiplied out by the rate: `onset` is `start_sample / rate` and `duration` is `(stop_sample - start_sample) / rate`, each to six decimals.
It holds indices of samples and never the samples, and it is absent whenever `_badsegments.tsv` is.
The grid the indices count is in the recording's record: `extensions.nemar.mask_grid` is `{"n_samples", "rate", "profile"}`, the number of samples the floor read, their rate in hertz (for the Zarr input, the serving copy's rate) and the `profile`, `archive` (the floor read the archived recording itself) or `serving` (it read NEMAR's Zarr serving copy).
Every recording that succeeded has a `mask_grid`, whether or not a mask file was written.
`_filters.json` states the drift filter (with the kernel's SHA-256) and, under `lineNoise`, the line-noise measurements, the dataset's mains and its basis, what the line-noise step decided (its class, its status word, the statistics before and after, the rounds, the collateral) and the Zapline-plus stages it kept (`zapline`, null when no round was kept; the keys are listed under "The line-noise step: Zapline-plus" above).
`_qc.json` is described below.

### Where the product goes, for a recipe author

A recipe writes its product under `product/` as above wherever it runs; where the files are uploaded is the Worker's decision, made once per job, and the launcher follows the addresses it is given ([launcher.md](launcher.md#where-a-pipeline-product-goes)).
A recipe version goes straight into NEMAR's public S3 bucket, under `{dataset}/nemar-derivatives/{folder}/`, only when nemar-cli's public-view contract (`shared/contract/derivative-public-view.ts`) lists that exact version.
`nemar-floor` `1.0.0-b5` is listed to be published as written.
A version listed as separated must keep every runner fact (the runner's hardware identity or capacity, and the thread counts or pins the run used) out of every product file except the job's runner file, `desc-<label>_runner.json`, which goes only to a private records bucket and whose digest no other file names; every other product file of such a version is checked for runner facts before it is published.
Any product file whose name ends in `_runner.json` is treated as a runner file and is never published.
A recipe version that is not listed, a new version included, is never uploaded to the public bucket: its product goes to the results bucket as before.
A listed version can still go to the results bucket for one job: the dataset is not eligible, its license allows no public derivative and the bucket keeps none of its derivatives private, a product file is over 1 GiB while its address signs no checksum, or, for a separated version, its public `.json` and `.tsv` files pass 64 MiB together.
A product file name of a listed version must not hold `..`, `#` or `?`, or a `%` sequence that does not decode: the Worker refuses the whole upload for such a name, and the job fails.
So a recipe author who wants a new version published directly writes its runner facts to the runner file, keeps those characters out of its file names, and asks for the version to be added to nemar-cli's list.

### The per-recording record

`pipelineInfo.name` is `nemar-floor` and `pipelineInfo.version` is `1.0.0-b8`.
`processingSteps` has one entry per executed step in order, each with `stepId`, `name` (the function's dotted path; a test imports every one), `software`, `parameters` (what is hashed), `inputSources`, `outputTargets` (an in-memory target and, on the step that produced it, a file target), `dependsOn`, `executionDateTime` and `qualityMetrics`.
`extensions.nemar` holds what the schema has no field for: the `recipe`, the `dataset` identity, the `recording`, the `inputs` and `outputs` with their size and SHA-256 (the schema's output targets have no checksum field), the `engine` (versions, the thread pin, the pools threadpoolctl found, the thread variables seen, the common layer's version, and `torch` and `pamica` when they are installed), the `process` block, the `image` (`digest` and `tag`), the `seeds`, the `rules` that fired, the `skipped_steps` with reasons, the `plan_hash`, the `mask_grid` (above) and the `run_id`.
A recording whose recipe writes quality views (nemar-cli ADR 0137) adds `views`, its view declarations as neuroschema 0.6.0 defines them, and, when the run skipped a view it declares for other recordings, `views_skipped` (`{key, kind, reason}`); each view file is an output target of the step that wrote it and an `outputs` entry, and `records.views_problems` holds every declaration to the files written ([plugins.md](plugins.md#as-built-loading-running-rendering)). The floor writes no view, so its record has neither key. No plugin's view file may take a name of a recipe's own files, the record's included, compared case-folded (`views.RESERVED_SUFFIXES`), and `write_product` refuses two files of one case-folded name (`duplicate_file`).

Records validate against the signalJourney schema packaged with the validator release (pinned by its tree digest, [upstream.md](upstream.md)).
That validator checks neither timestamps nor non-finite numbers nor references, so `records.check` does: timestamps match `YYYY-MM-DDTHH:MM:SSZ`, the writer refuses NaN and infinity, every `dependsOn` and `previousStepOutput` names an earlier step and one of its outputs, every file the record carries inline is its file's bytes (below), and the plan hash matches the steps.
A record that fails its own checks is never written (the recording ends `failed`, `internal_error`).

### The record is canonical; the files and the bundle are projections

The floor's per-recording record is the canonical, self-sufficient carrier of the floor's decisions.
It holds the exact text of `_channels.tsv`, `_samplemask.tsv`, `_filters.json` and `_qc.json` as output targets of the steps that wrote them: `{"targetType": "inlineData", "description", "location", "data", "encoding": "utf-8", "formatDescription"}`, placed after the step's file targets, on `bad_channels` (or `flatline` when `bad_channels` was skipped), `bad_windows`, `line_noise_measure` and `qc`.
`data` is the file's whole text and `location` names the file target it is the text of; `_samplemask.tsv` is carried only when the window step ran, and `_badsegments.tsv` is not carried, because it is `_samplemask.tsv` divided by `mask_grid.rate`.
The files are projections: `outputs.floor_decisions` renders the five texts once, from the one in-memory result, and `write_product` writes each file and the record's block from the same text.
The dataset's decisions file (below) is a projection too: `decisions.from_product` reads each recording's decisions from its record's blocks and holds the files to them.
`records.inline_problems` (in `records.check`) holds every block to its file: it is UTF-8 text, it names a file target of its own step, it is the only block naming that file, and its bytes have the size and SHA-256 of that file's `outputs` entry, so the block and the file are one byte string under one digest and neither can change alone; a record that fails is never written (`internal_error` at `record`, category `inline`).

The carrier is the schema's own `inlineData` output target, chosen over a block of `extensions.nemar`: signalJourney 0.2.0 (the validator release this repository pins by its schema's tree digest) defines `inlineData` with `data`, `encoding` and `formatDescription`, every one of the four files has a producing step to sit on, and the pinned schema then validates the carrier itself, where `extensions.nemar` is open and checked by nothing but this repository.
It is used for all four files alike: no file of the four needed `extensions.nemar.decisions`.
`data` is the file's exact text, not its parsed content, so the block's bytes are the file's bytes and one generic check in the common layer holds them together, with no second serializer whose byte stability would have to be pinned as well.

The record grows with the recording: on the fixture (22 channels, 40 bad windows, and since Zapline-plus four chunks of factors at 60 Hz over 21 channels, one stage, no extra pass) it is 42,472 bytes; at 256 channels and 1,000 bad windows on a four-hour grid at 1,000 Hz (every channel judged bad on the noise criterion, the longest row there is, and the bad-channel step naming every channel twice) it is 120,320 bytes, within the 256 KB that `tests/recipes/test_record_size.py` holds it to.
Each bad window adds about 46 bytes (its row in the `_samplemask.tsv` block) and each channel about 100.
Zapline-plus's filters add, per chunk and noise frequency, the chunk's two factors as base64, `16 * C * k * 4/3` bytes for `C` channels and `k` components (21,848 at 256 channels and 4 components, where the whole matrix would take 699,052), and a few hundred bytes of fields.
Measured on synthetic 250 Hz recordings with two drifting line sources and harmonics, Zapline-plus made about one chunk a minute or two (6 or 7 chunks in 10 minutes at 32 to 256 channels, 15 in 30 minutes at 64) and removed 2 to 5 components a chunk (at most 8, its cap being a fifth of the channels).
An hour at 256 channels and 4 components (about 30 chunks) adds about 0.66 MB, under a sixth of the limit below; four hours (about 120 chunks) take the record to about 2.7 MB, within the limit and past the 256 KB above, which therefore holds for the channel table, the windows and the rest of the record, not for a long high-density recording's filters.

A recording's record is at most 4 MiB, `records.RECORDING_RECORD_BYTES_LIMIT`: nemar-cli reads a recording's record at most that far (`QUALITY_RECORD_MAX_BYTES` in its `shared/contract/quality-route.ts`, the same 4 MiB as one view file) and refuses a longer one as `record_too_large`, and `tests/contract/test_progress_drift.py` holds the two equal at the progress pin.
The limit is about nemar-cli reading the record, so it holds for every recording's record nemar-cli reads, not the floor's alone: `nemar_floor.outputs.write_product` writes nemar-ica's record too and applies it there.
nemar-ica's record carries no block, but it holds every span ASR repaired (`extensions.nemar.ica.asr_bursts.spans`, about 62 bytes a span as written), so about 66,000 repaired spans take it past the limit; the same spans are rows of `_badsegments.tsv`, whose renderer reads at most 87,381 rows (262,144 cells over three columns), so a recording with that many spans of ASR's own fails, while one whose crowded table is mostly the floor's bad windows (which nemar-ica's record does not hold) is kept with its two table views skipped as `cap_exceeded` (`tests/recipes/test_nemar_ica_views.py`).
The writer refuses a record over the limit, after the record's own checks and before it is written: the recording fails with the code `too_large` at the step `record` and the detail `record_too_large`, the files that call wrote are removed (and the command discards the recording's private directory, as for any failure), and no block is ever dropped to make a record fit.
The final line's `too_large` count includes this failure.

The envelope, held by `tests/recipes/test_record_size.py` with the floor's own writer:
`clean_windows` runs 1 s windows that start every 0.34 s (`window_len` 1 and `window_overlap` 0.66, eegprep's defaults, which the floor keeps), and a bad run is the union of the removed windows, so two removed windows two starts apart overlap and merge, and the most runs a recording can have is one every third start, a run every 1.02 s.
The longest store the Zarr input reads in a job of 16,384 MiB is `parallel.largest(16384)`, 150,689,903 channel-samples, the most whose one-worker peak fits beside the command's own process; at that length the run count is 150,689,903 / (channels times 1.02 times the rate), and the record is largest for few channels at a low rate.
At that pattern and length the record fits with 7 channels at 250 Hz (85,425 bad windows, 3,969,765 bytes) and with 13 at 128 Hz (89,856 bad windows, 4,095,051 bytes).
At 6 channels at 250 Hz and 12 channels at 128 Hz it exceeds 4 MiB.
Zapline-plus's filters share the same limit (`tests/recipes/test_record_size.py`, beside a four-hour record's 1,000 windows; one more chunk is refused, `too_large` at `record`, with no file left, and where the next chunk sits within a few hundred bytes of the limit, which the record's length on another host can cross, the test refuses the chunk after it):

| Channels | Chunks that fit at 4 components | Chunks that fit at the cap of `round(C/5)` |
|---|---|---|
| 19 | 2,031 | 2,031 (cap 4) |
| 32 | 1,310 | 913 (cap 6) |
| 64 | 699 | 225 (cap 13) |
| 128 | 361 | 57 (cap 26) |
| 256 | 182 | 14 (cap 51) |

A chunk here is a chunk of a stage: a frequency the extra pass cleaned again holds its chunks twice, so at worst the extra pass halves the time a record holds (`test_an_extra_pass_counts_its_chunks_like_the_first`).
At about one chunk a minute or two and 4 components that is about 3 to 6 hours at 256 channels and 6 to 12 at 128 (half that for a recording whose every frequency was cleaned twice); a recording whose every chunk removed the cap would hold 14 to 28 minutes at 256 channels.
The same record limit applies to a dataset directory.
The blocks change no rule of `records.content_sha256`: they are content, so they are in the digest, and only the clock, the run id and the width facts are left out.
A recipe that embeds the floor writes the floor's files under its own label and carries none of them (`outputs.INLINE_RECIPES` is the floor alone), so `nemar-ica`'s record has no block.

### The build a record names

Both records state the nemar-process build that made them, in `extensions.nemar` because `pipelineInfo` is closed to new keys:

- `process`: `{"version", "commit", "build"}`, where `build` is `release` (a plain `X.Y.Z`), `dev` (an `X.Y.Z-devN`) or `source` (a run from a working tree, with the `pyproject.toml` version and `commit: null`);
- `image`: `{"digest", "tag"}`, the tag being `<version>-<flavor>` for a release image (the flavor is the word in the image's `/opt/nemar/flavor`, `cpu` or `cuda`) and null otherwise;
- the recipe's id and version (also `pipelineInfo.name` and `pipelineInfo.version`) and the engine versions, now including `torch`, `pamica` and `onnxruntime` (ICLabel's runtime) when installed.

The image carries `/opt/nemar/build.json`; `nemar_process.common.build.build_info()` reads it with no network call, refuses a file that contradicts itself (a `release` with a `-devN` version, a `dev` without one), and never takes an unreadable file for a source run.
A refusal ends the run before anything is written (exit 1, with the message `the build file was refused: ` and the part that is wrong, never a path or a value; the engine stamp is where the file is first read).
A symbolic link at the build path, or a file that is not UTF-8 text, is refused the same way; a project file that is not nemar-process's is not read for the source version.
Beside the build file every image carries `/opt/nemar/flavor`, one word, and `nemar_process.common.build.image_flavor()` is the one reader of it (`nemar-recipe version` prints the same word as `flavor`).
Whenever a build file exists, release or dev, the flavor file must exist and hold `cpu` or `cuda`, and a build file without a valid flavor file (no file, a symbolic link, text that is not ASCII, an empty file, any other word) ends the run before anything is written, in the same way and with a message that names the flavor file and never a path or a value; a defaulted flavor would name a CUDA image as a CPU one.
A dev build reads the file too (its tag stays null), so every pull request's image build exercises the read; outside an image there is no build file, the flavor file is not read, and the tag is null.
`aggregate` runs no step, so it states the build of its inputs, which must agree, and not the build that merges them; a record that predates the block merges as a null `process`.
Every input's `process` block and `image.tag` are checked by the rules the writer and the reader apply (a release is `X.Y.Z`, a dev build `X.Y.Z-devN`, the tag of a release is `<version>-cpu` or `<version>-cuda` and any other build has none, a source block has no commit and no tag), and an input that fails is refused by its position (`input 2 states a build that is not one`, exit 6) before anything is merged.
`tests/recipes/test_provenance_contract.py` runs every registered recipe on the repository's fixtures and checks both documents.

### eegprep's version text

Every record, the engine stamp and `nemar-recipe version` give eegprep's version through one helper, `nemar_process.common.versions.distribution_version`: `<version>+<commit>` when the installed distribution was taken from a git commit (the 40 hexadecimal digits that `direct_url.json` of the distribution names under `vcs_info.commit_id`), and the bare version for an index install (no such file) or a file that is not what pip and uv write.
The images pin eegprep to one commit of `develop`, `67ee52f33b7566f96b15b3549a1a0949cf9f1e51` (the merge of sccn/eegprep#1171; `develop` there also holds sccn/eegprep#1141 (pAMICA's and AMICA's components scaled by eegprep), #1139 (pAMICA's log-likelihood history), #1061 (Zapline-plus), #832, #698, #617, #616 and #621), whose version reads `0.6.0`, which no release is (PyPI's latest is `0.5.0`, which has none of it), so the bare text would give two builds one engine string, one stamp tuple and one derivative key: the engine reads `eegprep@0.6.0+67ee52f33b7566f96b15b3549a1a0949cf9f1e51`, 54 characters, within the stamp's 64.
The eegprep-lean reader's text follows the same rule (`reader`), and a later move to a release drops the suffix, which is a new engine string and so a new stamp tuple, as it should be.

### The resolved plan and `plan_hash`

The plan is built while the recording runs, because the line-noise and bad-channel decisions depend on measurements.
`resolved_plan(record)` recomputes it from the record alone: the recipe name and version, each executed step's id, function and exact parameters, and the skipped steps with their reasons.
The hash is the SHA-256 of that plan's canonical JSON (sorted keys, no spaces, ASCII, no NaN).
It leaves out measurements, the engine, the image digest, the clock and every path, so two recordings with the same decisions share a hash and the dataset record counts the variants.
Each parameter is cast to the type its row in `PARAMETER_TYPES` gives (`5.0` and `5` are different text), and a parameter that is not in the table is refused, so adding a step means adding a row.
`plan.verify`, which `records.check` calls, reports a record whose steps no longer match its hash (a parameter removed after the run) and a record with no hash.

### QC (`_qc.json` and `summaryMetrics`)

Everything is over the signal channels, never the whole file.

| Quantity | Definition |
|---|---|
| `channels.nInput`, `nSignal` | channels in the file; channels typed EEG or untyped |
| `channels.nFlatline`, `nBad`, `nNotAssessed`, `nGood` | removed by flatline; removed by the bad-channel step; passed flatline and not judged by the bad-channel step; judged and kept. The four add up to `nSignal`, and the masks they are read from are `etc.clean_channel_mask` and the keep vector the flatline step returned |
| `channels.nNoiseOnly` | channels without coordinates that only the noise criterion judged, whether they passed or not (they are also in `nBad` or `nGood`) |
| `channels.percentGood` | `100 * nGood / nSignal`, so a channel nothing judged counts against it |
| `channels.assessed` | `["flatline"]` when the bad-channel step was skipped, else `["flatline","bad_channels"]` |
| `samples.*` | counts from the sample mask `clean_windows` returned, without the samples of the flat stretches channels share; the whole key is null when the window step was skipped, never 100 |
| `lineNoise.beforeDb`, `afterDb`, `removedHz` | the excess `L` above, per frequency, null when not measurable; the frequency a kept round cleaned |
| `lineNoise.mainsHz`, `mainsBasis`, `status`, `peakDbBefore`, `peakDbAfter`, `roundsKept` | the dataset's mains and its basis, the status word of the line-noise step, the peak statistic `E` at the mains before and after it (null under a skip) and the rounds kept |
| `robustAmplitude` | per signal channel that passed flatline: `1.4826 * median(abs(x - median(x)))` over all samples outside the flat stretches channels share, after the drift filter and the line-noise step; `unit` is always `uV`: the loaders of both inputs convert to microvolts, so it is never the unit a store states its own values in (before 1.0.0-b8 the Zarr input named the store's, `V` or `mV` on values in microvolts) |
| `spectrum` | for each integer hertz from 1 to 70 (or Nyquist) that has a bin, the median over the remaining channels of the dB at that bin, after the bad channels were removed, outside the same stretches; `unit` is `dB of power spectral density, <unit>^2/Hz` with the same unit |

When the bad-channel step was skipped, nothing was judged beyond flatline, so `nBad`, `nGood` and `percentGood` are null in `_qc.json`, in the record's `summaryMetrics` and in the recordings table.
Null is not zero: zero bad channels would read as an assessment that found none.

The channel mask comes from the working copy; the sample mask is the second return value of `clean_windows`, because the working copy's `etc` never receives it.

## The recordings table and the dataset record

`desc-nemarfloor_recordings.tsv` has one row per discovered recording in path order, written as each recording ends so a killed job leaves a readable table.
Its columns are `path`, `datatype`, `status`, `code`, `step`, `detail`, `n_channels`, `n_signal_channels`, `duration_s`, `srate_hz`, `plan_hash`, `pct_good_channels`, `pct_good_samples`, `line_hz`, `line_basis`, `line_db_before`, `line_db_after`, `line_step`, `n_bad_channels`, `n_not_assessed`, `n_bad_segments`, `skipped_steps`, `record_content_sha256`, `signal_size` and `pct_judged_channels`.
`signal_size` is the size of the recording's cleaned EEG file on the Zarr input, and `n/a` on the archive input, for a recording that did not succeed, and for one whose file was skipped (its `skipped_steps` says `signal:signal_nonfinite` or `signal:signal_too_large`).
`line_hz` is the dataset's mains (`n/a` when it is undetermined) and `line_basis` its basis word, the same in every row of a run that succeeded; `line_db_before` and `line_db_after` are the excess `L` at the mains before and after the line-noise step (`n/a` in a dataset with no mains), and `line_step` is the status word of that step ("The line-noise step: Zapline-plus" above).
`n_bad_channels` counts the flatline and bad-channel removals together; it and `pct_good_channels` are `n/a` for a recording whose bad-channel step was skipped, and `n_not_assessed` counts the signal channels that passed flatline and that step did not judge.
`pct_judged_channels` is the share of the signal channels that step judged, 0 when it was skipped: a succeeded recording at 50 or under is one the rule `few-channels-judged` names, or one under 60 s (`short-recording`).
A recording without a percentage is left out of the percent-good-channels histogram, whose `n` counts the recordings that have a value.
`detail` is what failed, as a fixed word or the exception's class name and never its message (`ValueError`, `external_reference`, `invalid_sampling_rate`), and `n/a` for a recording that succeeded or was skipped.
`skipped_steps` is `step:reason` joined by commas.

`desc-nemarfloor_signalJourney.json` is a valid signalJourney record whose `processingSteps` are a constant list of the recipe's steps with the recipe-level parameters (never read from a recording), and whose `qualityMetrics` count the recordings that succeeded and the recordings that skipped each step for each reason.
`summaryMetrics` has the counts and, for percent good channels, percent good samples and the line-noise excess before and after, `n`, `unit`, `description`, `min`, `median`, `max` and a histogram with fixed edges (percentages every 10; dB at -10, -5, 0, 5, 10, 15, 20, 30, 40) where a value belongs to the bin `[edge_i, edge_i+1)`, the last bin is closed, values outside are counted as underflow and overflow, and a recording with no value (the step that measures it was skipped) is counted as missing, never as a zero.
`extensions.nemar` holds the identity, `counts`, `plan_hashes` (hash to count: the 200 most frequent plan variants, ties by hash, `records.PLAN_HASHES_CAP`), `plan_hashes_truncated` (how many variants more there were), `ignored_datatypes`, the process-report envelope (`process`, `engine_version` as `nemar-floor@1.0.0-b8/eegprep==0.6.0+<commit>/<digest or unknown>`, `source_commit`, `started_utc`, `finished_utc`, the counts, `pending_count` (the number of recordings the time budget left unstarted, 0 for every run that was not cut short, the floor's always, and for a merged product the `time_budget` rows left in it), `resumed` (only in the record of an `aggregate --resume`: how many budget rows that merge replaced), and `records` for the failed and skipped only: each has `path`, `status`, `code`, `step`, `reason` (the table's `detail`) and `attempts`), the table's `location`, `sha256`, `size` and `columns`, the rows themselves, and for the floor `mains` (the dataset's mains block) and `line_steps` (the count of the recordings that succeeded by the status word of their line-noise step; "The dataset's mains" above) and `dataset_files`, the dataset decisions file's `role` (`decisions.json`), `location`, `sha256` and `size` ("The floor's decisions and replaying the floor"; a recipe that writes no dataset document has no such key).
The record is at most 256 KB (262,144 bytes): rows are added in path order while the serialized record stays at or under 200,000 bytes, and the rest are counted in `rows_truncated` and live only in the table file; the report's `records` is capped at 200 entries with `records_truncated`.
Both caps are deterministic.
At about 420 bytes a row as indented JSON, roughly 300 rows fit; a larger dataset reads the remaining rows from the table file, and the counts, the distributions and the plan variants cover every recording.
What a recipe adds to `extensions.nemar` (`Recipe.dataset_extras`) is never cut: the Zarr input's `input.stores`, `input.stores_content` and `reader_locations` take about 700 bytes a store as written, so a serving copy of more than about 350 stores is over the limit with no row in the record at all (nm000130 v1.0.4, 700 stores, is about 500,000 bytes; nemarOrg/nemar-process#163).
Such a run processes every store and then ends with exit 1 and the line `internal_error: DatasetRecordTooLarge <bytes> <limit>` (the record's bytes with no row, and 262,144), and writes no dataset record; how the record should name a large input (nemar-cli reads `stores`, `stores_content` and `stores_unread` from it for the input digest, at most 512 KiB) is a change on both sides that is not made here.

### Recipe metrics

Each recording's record holds the recipe's own metrics in `extensions.nemar.metrics` (ADR 0137 C6), declared once as literals (`RECIPE_METRICS` in `nemar_floor/outputs.py`, and in `nemar_ica/outputs.py` for the ones nemar-ica adds).
Each is a neuroschema `qualityMetric` under a bare name: `value` (a finite number, or null when it could not be computed), `unit`, a one-sentence `description`, `bounds` when the metric has a valid range (never a quality threshold), and `recipe` (`name` and `version`) as its one producer.
The floor's are `nChannelsInput`, `nSignalChannels`, `nGoodChannels`, `nNoiseOnlyChannels`, `nNotAssessedChannels` (count), `percentGoodChannels`, `percentGoodSamples` (%, 0 to 100), `durationS` (s), `samplingRateHz` (Hz), `lineNoiseBeforeDb` and `lineNoiseAfterDb` (dB, the excess `L` at the dataset's mains before and after the line-noise step, the table's `line_db_before` and `line_db_after`, null in a dataset with no mains; `summaryMetrics` keeps the excess at each frequency), and `lineNoiseResidualDb` (dB, the peak statistic `E` at the mains after the step, for a recording with a round kept, null otherwise; no column), and `percentJudgedChannels` (%, 0 to 100, the share of the EEG channels the bad-channel step judged, never null; `pct_judged_channels`).
The two distributions' sentences are "Line-noise excess at the dataset's mains frequency, before the line-noise step." and the same with "after"; in a dataset with no mains neither has a value (`n` is 0).
A recipe that embeds the floor writes the floor's metrics as its own, with itself as the producer.
A value that is not a finite number, or is outside its bounds, is a fault of the recipe and the record is never written; `records.metrics_problems` (in `records.check`) holds each entry to the bundle's `qualityMetric`, a bare name, and the record's recipe and version as the producer (the record checks' `metric_producer_mismatch`).
A plugin's metric is never here: it is `<plugin>:<name>` in its step's `qualityMetrics`.

### The dataQuality document

`desc-<label>_dataquality.json` (for the floor, `desc-nemarfloor_dataquality.json`) is the dataset's quality control in one small file, so that NEMAR's backend shows it without parsing the dataset record.
Every recipe writes one (`common/dataquality.py`); it replaced the floor's `qc-summary.v1`, whose schema is retired.
It is neuroschema 0.6.0's `dataQuality` at `level: dataset`, valid against the vendored bundle (`nsc:/extensions/dataQuality.schema.json`, closed at every level), and at most 65,536 bytes.
`run` writes it after the dataset record, and `aggregate` rebuilds it from the merged table and record.
It is `{"level": "dataset", "recipes": {<recipe>: entry}}`, one entry, the run's recipe, which holds:

- `recipe_version`, `dataset_version` (null when not given: identity is never guessed), `input_kind` (`bids` or `zarr`) and `profile` (`archive` for a dataset directory, `serving` for the Zarr input; the schema binds the two);
- `record_sha256`: the SHA-256 of the dataset record file's bytes;
- `counts`: `passed`, `failed`, `skipped` and `total`, the record's `succeeded`, `failed`, `skipped` and `discovered`;
- `distributions`: the dataset record's, by metric name, each with `n`, `unit`, `description`, `min`, `median`, `max` and the histogram (`edges`, `counts`, `underflow`, `overflow`, `missing`) over the recordings that passed.
  The floor's five are `percentGoodChannels`, `percentGoodSamples`, `lineNoiseBeforeDb`, `lineNoiseAfterDb` and `percentJudgedChannels`, whose bins under 50 count the recordings left with too few assessed channels (`few-channels-judged`, which also fires at exactly 50, in the next bin) and those under 60 s, where none is; nemar-ica's are `icaRank`, `icaIterations`, `asrBurstFraction`, the floor's `percentGoodChannels`, `percentGoodSamples` and `lineNoiseBeforeDb`, and nemar-quality's `nemar-quality:percentBrainComponents` and `nemar-quality:mutualInformationReduction` (the table's `pct_brain_components` and `mir_nats`, the plugin's values in the recording's record; missing when the plugin was skipped or, for the MIR, when it has none);
- `observed_range`: each distribution's `min` and `max`, null and null when it has no value;
- `not_processed`: the `path`, `status` and `code` of the recordings that failed or were skipped, in table order, at most 200 of them (fewer when long paths would pass the byte limit, cut where the next entry would not fit), and `not_processed_truncated` counting every one left out.
  A path that is not a neuroschema `relativeLocation` (a `%`, `?` or `#`, an empty or `.` segment, a space at either end, a control or bidirectional character) or a code that is not a `failureCode` is never listed, only counted.
  A failed entry with `out_of_memory` means the job lacked enough memory to process the recording. This is a retryable platform limit, and the recording will be tried again when a job with enough memory is available.
  The recordings table gives the specific cause, including `exceeds_job_memory` at `load` when the job's memory bound prevented a read.

`common/dataquality.py` refuses to write a document that breaks the schema or a rule the schema cannot state: counts that add up (`passed + failed + skipped = total`), the listed and the left out exactly the failed and the skipped, for each distribution one count fewer than the edges, strictly ascending finite edges, `n` the sum of the bins, `underflow` and `overflow` (a value that is missing or not finite is in none of them: it is counted under `missing`), `min`, `median` and `max` null exactly when `n` is 0 and ordered otherwise, `observed_range` exactly the distributions' minimums and maximums, every integer within 2^53 - 1, and the byte limit.
The document holds no sampling rate at all, because a dataset's recordings can have been acquired at several rates: a rate lives only in each recording's `mask_grid`.
It holds neither the dataset's mains block nor the count of the recordings by `line_step`: neuroschema's `dataQuality` is closed at every level and has no field for them, so they are in the dataset record (`extensions.nemar.mains` and `line_steps`), which the document names by `record_sha256`.
It holds no clock either, but `record_sha256` is the digest of a file that does (the record's `executionDate`, `started_utc`, `finished_utc` and `run_id`), so it is the one value that differs between two runs of the same recordings, and between a merged product and one run over the same recordings.

### Determinism

Two runs on one machine and one image are byte-identical in every TSV (the sample masks included), `_filters.json`, `_qc.json`, the recordings table, the floor's dataset decisions file, the dataQuality document apart from its `record_sha256` (the digest of a record file that holds the clock), and each JSON record after the clock and the run id are removed: `pipelineInfo.executionDate`, every `executionDateTime`, `extensions.nemar.run_id`, and in the dataset record `started_utc` and `finished_utc`.
Nothing else in any file varies.
`tests/recipes/test_determinism_runs.py` runs the command in separate processes, once more with different thread variables in the environment, and compares.

- Threads are pinned to one for the whole run (`threadpoolctl` around the run, and the thread variables set before any library that loads later reads them); the job's runner file holds `threads: 1`, the pool inventory as found and the thread variables ("Runner facts" below), and no record does.
  One pool is outside the pin: ICLabel's network runs in an onnxruntime session eegprep builds with no thread count (sccn/eegprep#386), so it runs on onnxruntime's default pools whatever the pin, and nemar-ica's runner file says so (`iclabel.onnxruntime_threads`, `default` for both pools); its output was bit-identical at 1, 2, 4 and 8 threads on one machine (arm64), which is a reading, not a promise, and sccn/eegprep#763 asks for a thread count ([upstream.md](upstream.md)).
  On a machine where `threadpoolctl` detects no pool (NumPy on Apple's Accelerate) the inventory is empty and the pin can only be observed in the test through torch's OpenMP pool; Linux CI has the real pools.
- The RANSAC seed is `clean_channels`'s default, 5489 (sccn/eegprep#605), which the floor does not pass; it is recorded, and a test compares the recorded value with that default.
- eegprep is float64 end to end.
- `record_content_sha256` in the table is the SHA-256 of the record's canonical JSON with the clock and run id removed, so two runs of the same data on the same device give the same table whatever their width.
  It also leaves out `parallel_width` and `gpu_allocator_limit_mb` under `extensions.nemar.ica` (`records.WIDTH_FACTS`) only so that records written before the runner file keep their digests: a record written now holds neither ("Runner facts" below).
  It is not the hash of the file's bytes, because the file holds the clock and a byte hash would make the table differ between runs; the launcher's manifest holds each file's own SHA-256.

Equality across hosts is claimed only as far as it was observed.
The fixture's decisions (masks, channel statuses, segment rows, applied filters, the plan hash) were generated on macOS arm64 and reproduced by continuous integration on a hosted Linux x86-64 runner (`tests/recipes/test_golden_decisions.py`, in the recipe shard matrix).
Since Zapline-plus (1.0.0-b3) the line-noise step's eigendecompositions sit before RANSAC and the windows, so that reproduction is a fresh observation each time the job runs, and a difference there is a finding to record (O6), not a reason to loosen the comparison.
Floats were not compared across hosts, and no other architecture was run.

### Runner facts

A runner fact is the runner's hardware identity or capacity (a GPU's name, a memory cap or limit, a width chosen from the runner's memory, a reading of the GPU's memory) or a thread count or pin the run used; the list of member names that state one is nemar-cli's (`shared/contract/derivative-public-view.ts`), vendored as `common/contract/runner-facts.json` ([contracts.md](contracts.md#the-runner-fact-lists)).
The device facts are not runner facts and stay in the records: which kind of device ran (`device`, `device_requested`, `devices`), why (`device_reason`), whether it fell back (`fallback`, each event's `event`), and the `use_gpu` parameter.
A device is stated by its kind, `cuda` or `cpu`, never with a GPU's index (`cuda:1`): the index is a runner fact.
`bit_reproducible` stays public too, an accepted disclosure: it is a reproducibility statement, and it reveals at most that the thread pin was one.
Both recipes write every runner fact the run measured or set to one file per job, `desc-<label>_runner.json` at the product root (`common/runner_facts.py`), and nowhere else: no record, table, decisions file or `_ica.json` holds one, and no other file names that file's size or digest.
The facts are taken out of each block before anything hashes it (`runner_facts.split`), so nothing is redacted after the run: the public copy of a product is the product without the runner file, and every plan hash, output digest, content digest and decisions digest holds on it.
A thread count that is an argument of a step (pAMICA's `threads`, the binary's `max_threads`) is passed to the step and stated in the runner file, not in the step's recorded parameters, so the plan hash does not cover it; the plan's parameter table refuses it.
The file, `nemar.runner-facts.v1`, holds the recipe and its version, `jobs` (each job's run id and its facts: the engine's `threads`, `threadpools` and thread variables under `extensions.nemar.engine`, and the facts of the dataset record's extras at their path, nemar-ica's `ica_run.threads`, `ica_run.parallel.width` and `allocator_limit_mb` and each listed device event's widths and readings by its position in `fallbacks`), and `recordings` (by the recording's path as the table states it, for each recording that succeeded, its facts at their record path: nemar-ica's `extensions.nemar.ica` GPU name, cap, limit, threads, width, `pamica.threads` and `iclabel.onnxruntime_threads`, and `processingSteps.ica.parameters.threads`).
A run is one job; `aggregate` lists its inputs' jobs and their recordings' facts, and refuses an input without a runner file of the running recipe version, or whose engine stamp holds a runner fact (the merged record states the inputs' stamp as it is).
`tests/recipes/test_runner_facts.py` walks the floor's product, nemar-ica's committed product and the floor's golden files: it fails on a listed member outside the runner file, on a member shaped like a runner fact that the lists do not name, on a host fact (an address literal, a user path, a host or user member, this machine's names) and on a file that names the runner file's digest, and it checks every hash on the public copy.
nemar-floor `1.0.0-b5` products, written before this rule, are published as they are.

### Recordings at once on the CPU

The floor runs several recordings at once on the CPU, each in a worker process of its own, by the same machinery as `nemar-ica` ("Recordings at once" under `nemar-ica`): the workers, the order of the table, the progress file and a worker that ends are as described there.
The floor is bound by its reads on the Zarr input: a production job of 72 recordings, one at a time, took 311 s of wall time and 97 s of CPU time on a CPU runner that granted it 4 cores, so one recording kept about 0.31 of a core busy.
Running several at once overlaps one recording's reads with another's arithmetic.

- **The rule** (`nemar_floor/parallel.py`). `--floor-parallel auto` gives the smallest of: 8, the job's read budget (a worker of a run of W reads with `max(1, 8 // W)` requests in flight, so the job keeps the 8 of a run of one recording at a time); `floor(C / F)`, with C the job's whole CPUs and F the share of a core one recording keeps busy (0.31 on the Zarr input, the measurement above, and 1 on a dataset directory, whose reads are local: one recording took 33.4 s of CPU over 33.6 s); the memory fit, the largest w with `256 + w * R <= M` MiB; and the number of recordings the run will run, at least one.
  `R = 1.25 * (256 + 88 * channels * samples / 2^20)` MiB, rounded up, for the largest recording the run will read (the index's sizes on the serving copy, the headers' on a dataset directory; a recording above the job's load bound sizes nothing); the floor's peak was measured at 370 MiB for 32 channels by 75,000 samples and 2,510 MiB for 64 by 450,000.
  A recording whose size is not known gives one, and the recordings are sized (their headers read, on a dataset directory) only when the other bounds leave more than one; a header is read only from a regular file inside the dataset directory that passes the loader's header check, so a link out of it, a pipe or a device is never opened and sizes nothing (this holds for `nemar-ica`'s width rule too, which reads sizes through the same helper).
  A job that was given no limit runs one recording at a time: when no control group sets a CPU quota and the CPU set is every CPU of the machine, or no control group sets a memory limit (a runner that did not enforce limits, a manual run), the rule never sizes itself against the whole machine; a runner that enforces limits gives the container both, so its jobs widen.
  The load bound `largest(M)` is the largest channel-sample count whose rounded worker peak plus 256 MiB fits M.
  At 2 GiB it is 14,031,853 channel-samples, at 16 GiB it is 150,689,903, and at 96 GiB it is 931,593,048.
  At 4 cores and 16 GiB the production job above runs at 8; an hour of 64 channels at 250 Hz needs 6,363 MiB a worker, so the same job runs two at once.
- **The job's cores and memory** (`common/width.py`) are read from the kernel, because the launcher keeps `NEMAR_CPUS` and `NEMAR_MEMORY_MB` outside the container and hands them to the runtime as `--cpus` and `--memory`: C is the process's CPU set (`os.sched_getaffinity`) at most the tightest CPU quota of its control group and the groups above it (`cpu.max`, or cgroup v1's `cpu.cfs_quota_us` over `cpu.cfs_period_us`), and M the tightest memory limit of the same groups (`memory.max`, or `memory.limit_in_bytes`) at most the machine's memory; where the group's path is not under the mount (a namespace that hides it), the mount's own root is the group.
- **Threads.** Each worker pins its threads to the recipe's one, as a run of one recording at a time does, so W is also the number of busy threads.
- **The same product.** A run at any width writes the bytes of a run at width one, the clock aside: the table's rows, the dataset record's rows and the decisions file are in discovery order, the record's input block on the serving copy is merged from the workers' reads, and the floor's records state nothing about the width.
  The width is the one line `parallel width=W requested=auto cores=C memory_mib=M worker_mib=R` on standard error.
- `--floor-parallel N` (1 to 8) takes N as asked, at most 8 (the read budget, whatever the option admits) and the recordings the run will run, for manual and test runs; the registry never passes it.
  The tests (`tests/recipes/test_floor_parallel.py`) hold the rule at its boundaries, read the cores and memory from real files laid out as the control groups are, and run the command at width three and one on a dataset directory and on the serving copy's stand-in, the first recording held until the others are placed, and compare every file.

### The local progress file

A recipe that declares checkpoints (ADR 0134; `CHECKPOINTS` beside `STEP_ORDER` in its `steps.py`, printed by `nemar-recipe version`) writes one small file while it runs, when `NEMAR_OUT` is set and `--out` is inside it but is not `NEMAR_OUT` itself (the file is never written into the product tree): `$NEMAR_OUT/.nemar-progress/progress.json` (`common/progress.py`).
It is outside the product tree, so it never reaches a derivative, and it is removed when the run ends, after the dataset record is written.
It holds the format word `nemar.recipe-progress.v1`, the recipe's id and version, its checkpoint map, the recordings table's path relative to `NEMAR_OUT`, the number of recordings the run found (each of them gets exactly one row), and the running recording with the step it is in (`errors.guarded` notes each step as it starts).
A run of several recordings at once ("Recordings at once") keeps the format and names at most one: the earliest started of those still running, with its step, which its worker sends to the command's process.
It is written to a temporary file and moved into place, so a reader never sees half of one; a write that fails turns it off for the rest of the run with one line on standard error (`progress_file_disabled`), and no recording ever fails because of it.
The recipe opens no connection for it: the launcher reads it from outside the container and reports from it ([progress.md](progress.md)).
A run killed before its end leaves the directory in the outputs, where it is uploaded like any other output file and never stored as a derivative.

### The floor's decisions and replaying the floor

Two library modules prepare a recipe that starts from a stored floor product instead of running the floor again (nemarOrg/nemar-process#137), and from `nemar-floor` 1.0.0-b3 the floor writes every recording's decisions into one file of its product.
`nemar_floor/decisions.py` reads one recording's decisions into one document, format word `nemar.floor-decisions.v1`.
For a recording the floor succeeded on (`from_product`, given the product, the record's place and the recording's row of the recordings table) it holds the recording, its row (`status`, `code`, `step`, `detail`, `line_hz`), the recipe, the plan hash, the dataset, the inputs, the record's `content_sha256`, the files it read with their size and SHA-256, `mask_grid`, the rules, the skipped steps, the executed steps (function, description, parameters, measurements), the channel table, the window step's bad windows as `[start, stop)` sample indices (null when the step was skipped), and the content of `_filters.json` and `_qc.json` without their recipe stamp.
The flat stretches channels share are in it once, where the floor recorded them (the `flatline` step's `flatAllChannels` and `flatMostChannels`), and `_samplemask.tsv` is rendered from them and the bad windows.
For a recording the floor failed or skipped (`from_row`) it holds the recording and its row, and every other field is null.
The decisions are read from the record, the canonical carrier: from the text its blocks carry ("The record is canonical; the files and the bundle are projections" above), never from the files.
The record's blocks must pass `records.inline_problems` (`inline_mismatch`) and carry each file the document is made from (`inline_missing`), and each such file must exist (`file_missing`) and be the same bytes, the size and SHA-256 its record states (`file_digest`); the record's plan hash must match its steps, and the row must name the record (its `record_content_sha256` and `plan_hash`).
`verify` holds a document to itself: each file is rendered again from the document's content as the floor's writer renders it and must have the listed size and SHA-256, so content changed after it was read (a shifted window, a changed metric, a changed reason) is refused; `loads` and `replay` call it.
It also holds what no digest covers: the recording (a mapping with a non-empty `path` and a `datatype` that is text or null, `recording_format`), every value of the row by its type, the bad windows on `mask_grid`'s `n_samples` by the rules the floor's reader applies (`bad_windows`), and the mask grid, steps, skipped steps, rules, inputs, channel table (exactly its columns, each text or null), the filters' `drift` and `lineNoise` blocks (each excess null or a finite number; a mains of 50, 60 or null with a basis that agrees with it and with the row's `line_hz`; one of the nine status words; the rounds kept at most the rounds fitted; stored stages if and only if a round was kept) and the metrics' good channels and samples in the shapes replay reads (`format`).
A file the record lists outside the product directory, or through a link that leads out of it, is refused (`file_location`), and one that cannot be read as a file (absent, a directory, unreadable) is `file_missing`.
Every refusal is a `DecisionsError` with one fixed word (`record_missing`, `record_format`, `inline_missing`, `inline_mismatch`, `file_missing`, `file_location`, `file_digest`, `file_format`, `table_format`, `bad_windows`, `stamp`, `plan_hash`, `row_format`, `row_status`, `row_mismatch`, `recording_format`, `format`, `content_digest`, and for the dataset's file `recipe`, `dataset`, `table_digest` and `recording_absent`).
The document is canonical JSON (keys sorted, no spaces, ASCII) and one newline, so two runs on the same recording give the same bytes; it holds no clock, run id or byte digest of the record.

`desc-nemarfloor_decisions.json` is that file, written by `nemar-floor` on both inputs at the root of its product (`decisions.for_dataset`, format word `nemar.floor-decisions-dataset.v1`).
It holds the run's `recipe` (`id`, `version`), `dataset` (`id`, `version`, `source_commit`, null where the run was not given one), `engine` (`package` and `version`, the eegprep text with its commit), `image_digest` (the image the run stated it ran in, `--image-digest`, or null), `input` (`bids` or `zarr`; the profile follows, and each succeeded recording's `mask_grid` states it), `recordings_table` (the table's `location`, `sha256` and `size`) and `recordings`: one document per row of the recordings table, in the table's order (path order on a dataset directory, the index's order on the Zarr input).
A recording that succeeded is `from_product` of the files the run wrote; one that failed or was skipped is `from_row` of its row, so it is in the file with its status, code, step and detail and every other field null.
A row read back from the table has `n/a` in its text columns where the run's row held None (`decisions.untexted`).
The command builds the file after the last recording and before the dataset record, which lists it under `extensions.nemar.dataset_files` with its SHA-256 and size.
A product whose files disagree with its rows or records is refused (`DecisionsError`): the run exits 1 with the one line `internal_error: DatasetDocumentRefused desc-nemarfloor_decisions.json <word>` on standard error (the refusal's fixed word, such as `file_digest`), and neither the dataset record nor the dataQuality document is written.
One recording's row cannot make the file unreadable: the command writes a row's `step` only when it is a step word (the progress contract's, `recipe.STEP_RE`) and its `detail` only when it is a word (`recipe.DETAIL_RE`, a fixed word or a class name), and `invalid_step` or `invalid_detail` in place of anything else (`cli.row_for`).
`aggregate` rebuilds it from the merged product, never copying an input's, and the merged file is the bytes one run of all the recordings writes.
`verify_dataset` (called by `dataset_text` and `loads_dataset`) holds the file to itself: its keys and format word, the shapes of `recipe`, `engine`, `dataset`, `image_digest` and `recordings_table` (its `location` a file name beside the file, `sha256` 64 lowercase hex digits, `size` a whole number), each document by `verify`, each succeeded recording made by the file's recipe on the file's dataset, and each recording once.
`read_product` reads the file from a product directory and also holds `recordings_table` to the table beside it (`table_digest`); `recording_of` returns one recording's document, or refuses with `recording_absent`.
It is canonical JSON with no clock, so two runs give the same bytes (`tests/recipes/test_determinism_runs.py`); its size is the sum of its recordings' documents: a failed or skipped recording's is about 300 bytes, and a succeeded one's is about 6 KB that do not depend on the recording (the plan's steps and parameters, the files listed, the filters) plus what scales with it: about 100 bytes a channel in the channel table, about 14 bytes a bad window, and the channel names the step measurements list (flat, removed, noise-only and not assessed channels).
The fixture recording (22 channels, 282 s, 36 bad windows) was about 10 KB before Zapline-plus and is about 20 KB with its four chunks of factors and the line-noise block, and a 128-channel recording of an hour is roughly 25 to 45 KB without its filters (12 to 13 KB of channel table, up to about 20 KB of bad windows when a large share of the hour is cut into short windows, a few KB of channel lists), so a dataset of a thousand such recordings writes a file of about 25 to 45 MB.
Since Zapline-plus, each recording's document also carries its filters (above): about 55 KB for 20 minutes at 64 channels (10 chunks of 4 components), so a thousand such recordings add about 55 MB.

The file is the input nemar-ica's stored floor reads (`--floor-decisions`), staged by the Worker as a derivative input, and one staged file is at most 256 MiB (268,435,456 bytes): nemar-cli's `COMPUTE_DERIVATIVE_INPUT_MAX_BYTES`, which the launch specification states as `derivative_inputs[].size` `maximum` (`launcher/schema/launch-spec.v3.json`) and the launcher holds as `DERIVATIVE_INPUT_MAX_BYTES`.
A succeeded recording's document, measured with Zapline-plus's factors, is at most `S(C, chunks) = 10,920 + 212 × C + Σ over chunks (180 + 8 × ⌈8 × C × k / 3⌉)` bytes, with `C` the recording's channels, a sum over Zapline-plus's chunks (about 30 an hour), and `k` the components a chunk removed (2 to 5 on the recordings measured, at most a fifth of the channels); the last term is the chunk's two factors as base64, `16 × C × k` bytes of float64.
It is an envelope with every channel judged bad (the longest row a channel can have) and the fixture's 36 bad windows in the constant; each further bad window adds its two sample indices, about `2 × d + 4` bytes at `d` digits, and a failed or skipped recording adds about 300 bytes.
On the fixture (22 channels; Zapline-plus on 21 in 4 chunks removing 4, 2, 4 and 4 components) the document is 20,294 bytes against an envelope of 22,888, and its dataset file 20,857, the header being under 600 bytes.
The file reaches the cap at `(268,435,456 − 600) / (S + 1)` recordings: about 13,226 recordings like the fixture (11,727 at its envelope), 1,385 of an hour at 64 channels, 722 at 128 and 369 at 256 (`k` = 4).
`tests/recipes/test_decisions_size.py` measures the document through the floor's own writer at 21 to 256 channels and 1 to 30 chunks, holds it under the envelope and within 3 percent of it, and pins these counts, so a change to the document's size moves that test and this paragraph together.
No run refuses a file over the cap here yet; what nemar-ica or the Worker does with one is the owner's decision, still open.

`nemar_floor/replay.py` rebuilds the floor's `FloorResult` from a loaded recording and its decisions, with the floor's own values only.
A recording the floor failed or skipped is not replayed: it ends with the floor's status, code and step.
Replay runs again only what changes the samples, by the same eegprep calls in the same order: `pop_select` of the signal channels, `clean_flatlines` (its removed channels must be the table's flat ones, and the flat stretches it finds the ones the floor recorded, else `ReplayMismatch` at `flatline` with `flat_channels`, `flat_stretches` or `shared_stretches`; a floor stored before `1.0.0-b8` is run by the rules it was decided by, the all-channel one alone, the two sides of such a stretch joined for `clean_flatlines`, and its windows and channels judged and its amplitudes measured on every sample, `steps.shares_flat`), `clean_drifts` (its kernel's SHA-256 must be the stored one), and the Zapline-plus stages `_filters.json` stores, applied by `zapline_plus_apply`: nothing is examined or fitted again.
The dataset's mains, the class, the status and the statistics are read from the stored block; whether the step ran must agree with the floor's rule on the stored mains, the stored excess, the duration and the channels, and the stages must decode and cover the copy's channels and samples, else `ReplayMismatch` at `line_noise` with `skip` or `filters`.
The location guard is evaluated again and must give the stored branch; the channels the table calls bad are removed as `clean_channels` and `clean_channels_nolocs` remove what they flag (samples to float64, `pop_select(nochannel=...)`, eegprep's `update_clean_channel_mask`), without running RANSAC or the no-locations criterion.
The bad windows, the line-noise excess and the metrics are read, not measured; the stored `mask_grid` must be the replayed copy's on every recording (its length and rate; its profile is the input's), the window step run or skipped (`ReplayMismatch` at `bad_windows` with `mask_grid`).
The table's `line_hz` is the dataset's mains, which the filters state: a document whose row names another is refused when it is read (`format`), and every writer that reads the replayed result (`outputs.line_frequency`, the metrics and the summary, and nemar-ica's quality plugins) says what the floor said.
Every step, skip, rule and the plan hash (named as the decisions' recipe) are then held to the decisions.
A difference raises `ReplayMismatch`, a plain exception with the step and one word; the recipe that starts from the floor (card P2) maps it to `floor_refused` at step `floor_decisions` with the detail `replay_mismatch`, and a `DecisionsError` to the detail `record_mismatch`.
The run and the replay are one function of the data: `replay` calls `pipeline.process`'s own step functions (`open_recording`, `flatline`, `drift`, `measure_step`, `line_noise_skip`, `line_noise_skipped`, `apply_stored`, `line_noise_step`, `measured`, `bad_channels`, `judged`, `windows_skip`, `windows_skipped`, `windows_step`, `qc_step`, `filters_of`), handing them what the floor decided in place of what it measured.
`tests/recipes/test_floor_replay_identity.py` holds the replay to the run on nineteen recordings: the fixture as published (alone, its declared 60 Hz is its mains, and one round cleans its line), with a flat channel, with a 50 Hz line added (left as it stands: only 60 Hz is cleaned), the same in a dataset whose mains is 50 Hz (only 50 Hz is cleaned), and with a 60 Hz line added (two rounds kept, `reduced`); a 500 Hz set with positions and a 60 Hz line with its 120 and 180 Hz harmonics (`not_reduced`), and the same set with no line (`no_line`); a 128 Hz set with a 60 Hz line (`frequency_not_measurable`); a set with positions at 250 Hz (RANSAC with its noise criterion and a removal) and one at 100 Hz with two unlocated channels (RANSAC without it, those two not assessed; `frequency_not_measurable`); three no-locations sets (a removal, a flat channel, both), which declare no mains (`mains_undetermined`); a set of three channels; a 100 Hz set without positions (no criterion can run); the short smoke set (window step skipped); a 30 s set with a 50 Hz line (window step skipped, one chunk, `cleaned`); a 6 s set with a 50 Hz line (`too_short`); and a set whose last 8 s are flat in every channel, with one channel flat for 6 s of its own (one all-channel flat stretch, one channel removed).
It compares the samples byte for byte, every header field, the keep vectors, the sample mask, the filters, the metrics, the plan hash, and the product written from the replay.

## The fixture

`tests/fixtures/eeg/` holds one real recording and its sidecars (see its README for the source, the license and the checksums).
Observed on macOS arm64 at `nemar-floor` `1.0.0-b8`, from the golden files in `tests/recipes/golden/nemar-floor-1.0.0-b8/` and the floor's metrics in the checked-in `nemar-ica` product, which embeds the floor (`tests/fixtures/ica-views/product/sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarica_qc.json`).
No flat channel, no all-channel flat stretch and no bad channel (RANSAC removes none once the 60 Hz line is taken out); 36 bad segments (21,956 of 56,400 samples), so 61.0709 percent good samples; 100 percent good channels (21 of 21); a drift kernel of 1,005 samples.
The recording stands alone and declares 60 Hz, so its mains is 60 Hz by `declared`; a line stands there (`E` 17.2 dB), one round is kept (four chunks, each with a detected peak, removing 4, 2, 4 and 4 components) and the status is `cleaned`: `E` falls to 3.6 dB.
Line noise is 0.072 dB at 50 Hz and 7.480 dB at 60 Hz before the step, and 0.128 dB and 0.835 dB after it.
The window step removes more than a third of the samples on this recording (more than half before 1.0.0-b5, when it also flagged a window for too little power); the floor annotates only, so nothing is lost.

## `nemar-floor --input zarr`: the floor on the Zarr serving copy

`nemar-recipe run nemar-floor --input zarr --out DIR --dataset-id ID --dataset-version TAG --source-commit SHA --image-digest sha256:HEX --zarr-base https://zarr.nemar.org` runs the floor's steps, unchanged, on every EEG store of a dataset's Zarr serving copy, read whole over HTTPS, with nothing downloaded to disk.
The input is the serving copy (EEG resampled to 250 Hz at most, 16-bit), not the archived recordings, and every record says so (`extensions.nemar.input.profile` is `serving`).
It is the same recipe as the floor on a dataset directory: `pipelineInfo.name` is `nemar-floor`, the version is `1.0.0-b8` for both inputs (one recipe, one version; the version rule is under 'For the next recipe'), and the product label is `nemarfloor`.
`nemar-floor-zarr` was this input's name until the two converged: `nemar-recipe run nemar-floor-zarr ...` (and `aggregate`) now prints the one line `nemar-floor-zarr is now: nemar-floor --input zarr` and exits 2, and runs nothing.
A published image that predates the change (`0.1.0-cpu`) still has the old name and not the argument.

- **Input kind.** A recipe value has an `input`, `"bids"` (the default) or `"zarr"`, and a recipe that reads more than one lists the others as `variants` (`Recipe.reading`): the floor is one registry entry, `nemar-floor`, whose Zarr variant has its own options, load step and hooks and the floor's name, version and label (the command refuses a variant that does not).
  `--input zarr` chooses it.
  For `zarr`, `--dataset-dir` is refused and `--zarr-base` (an `https://` origin that is exactly the Zarr host of one NEMAR environment) and `--dataset-id`, `--dataset-version` and `--source-commit` are required (exit 2); `aggregate` is not offered (`aggregate nemar-floor --input zarr` is exit 2), because a merged record would have no input of its own to state.
- **The chain is the floor's.** Per store the recipe reads the level-0 recording in physical units with eegprep-lean (`load_recording`, then `to_eeg`), runs `eegprep.eeg_checkset` and the floor's `process` and `write_product` with the floor's parameters.
  The files are the floor's, under its label `nemarfloor`, keyed by the store's source path in the index (`sub-01/eeg/sub-01_task-rest_desc-nemarfloor_channels.tsv`): `_channels.tsv`, `_badsegments.tsv` and `_samplemask.tsv` (when the window step ran), `_filters.json`, `_qc.json` and `_signalJourney.json` per store, and `desc-nemarfloor_recordings.tsv`, `desc-nemarfloor_signalJourney.json`, `desc-nemarfloor_dataquality.json` and `desc-nemarfloor_decisions.json` for the dataset.
  A store's `mask_grid` names the serving rate and the profile `serving`, so a mask index counts the serving copy's level-0 samples.
  Nothing is written outside `--out`, and there is no cache directory.
  **Locations.** A store whose dataset has an applicable electrodes file carries that file's positions, with the coordinate system and units of its coordsystem file, in its root attributes (`electrode_positions`, `electrode_coordinate_system`, `electrode_coordinate_units`, and the converter's provenance `electrode_positions_source`, `electrode_positions_file`, `electrode_coordsystem_file` when it writes them).
  eegprep-lean reads them (`load_recording` puts them in the window, `to_eeg` fills the EEG dictionary's `chanlocs`): each channel with an entry under exactly its label gets `X`, `Y`, `Z` in millimeters in EEGLAB's frame (+X toward the nose, +Y left, +Z up), `sph_theta`, `sph_phi`, `sph_radius`, `theta` and `radius`, converted as the BIDS route converts them (the unit to millimeters, the declared frame turned to EEGLAB's), and `chaninfo["nosedir"]` is `+X`.
  A unit or coordinate system outside the BIDS coordinate-systems appendix, or no entry that names a channel, fills nothing, and the reason (`units_unknown`, `coordinate_system_unknown` or `no_matching_labels`) is in the records as `reader_locations` (below); a store that declares no positions keeps labels alone.
  No template is applied and none is inferred from the labels, as on the BIDS route (`infer_locations=False`); declared positions only.
  The load step's `nChannelsWithLocations` is the count of channels of the loaded dictionary that have coordinates, counted as the BIDS route counts them (eegprep's `chanloc_has_coords`, which rejects a missing coordinate, an empty array and a NaN, and tests nothing else), and `locationSource` is `electrodes.tsv` when that count is above zero and `none` otherwise (the BIDS route's words; `embedded` cannot occur on Zarr, because the serving copy keeps no position from inside a data file).
  The floor's own guard then decides the bad-channel branch from what the load gave (`locations-usable`: more than half of the channels and at least four located, with rank 3): RANSAC when it passes, the no-locations branch when it does not or when the store declares no positions.
  The channel types are the store's, row by row (below); a store that declares `power_line_frequency` has it recorded as the declared line frequency.
  **Units.** eegprep-lean's `to_eeg` converts each row to microvolts by the unit the store states for that row (`V`, `mV`, `uV`, and `uV` spelled with the micro sign or the Greek mu), and keeps the values of a row that states another quantity (`DegC`, `Boolean`).
  The rows typed EEG or untyped that state no unit (nothing, `n/a` and the like) share one estimate among `V`, `mV` and `uV`, from the spread of their signal within one second (`estimate_units=True`, sccn/eegprep#1714).
  A true spread outside about 0.6 to 600 microvolts can be read as the next unit, wrong by 1000, or refused; the rule `unit-estimated` names every recording with an estimate, so that a spot check can find them.
  Not every row typed EEG is then a signal channel.
  One that states a quantity that is not a voltage is left out (`not_a_voltage`), and so is one whose unit was estimated while another EEG or untyped row states a voltage (`no_unit_beside_stated`): such a file knew the unit of its EEG, and in nm000185 the rows it left without one are the respiration and the event marker.
  When no EEG or untyped row states a voltage, the estimated rows are the signal.
  The `signal_channels` step names the rows left out this way, with the reason, in `excludedByUnit` (`[{"name", "reason"}]`, there only when there is one); they are in `excludedChannels` too, and their recorded type stays the store's.
  When the rows left out for a missing unit are more than half of the EEG and untyped rows, the rule `most-eeg-rows-without-unit` says so and `nemar-ica` adds the warning `most_eeg_rows_without_unit`.
  A recording whose units `to_eeg` refuses is `convert_failed` with the detail `units_unusable`: an EEG row in a voltage it does not read (`nV`, `kV`), no row in a voltage, or rows without a unit whose estimate is not plausible (a spread outside 0.6 to 600 microvolts, under one second of samples, or nothing but flat rows).
  Each channel takes the `channel_type` its store's group states for its row, row by row, and a row that states none stays untyped (`n/a`, `nan`, `none` and a blank state none, in any letter case, `io.UNTYPED`; the reader's own words leave out `none`, so it is handed a blank for each of them, and the record keeps the store's own text, read from the group's metadata), so the floor's signal channels are chosen as on the dataset directory: a channel typed other than `EEG`, such as an electrocardiogram, is not one; a row whose label is not the window's is `convert_failed` (`channel_types_mismatch`).
- **Which stores.** Every store whose group is EEG, in index order, or exactly the stores `--recording` names (by source path or by store path; a name that is not an EEG store of the index is exit 2, before anything is created).
  Stores with no EEG group are counted in `ignored_datatypes` by modality.
  The command passes the load bound times 24 bytes as eegprep-lean's `max_bytes`.
  A store above the bound gets a failed row with `out_of_memory`, step `load` and detail `exceeds_job_memory`, with its channel count, rate and duration from the index.
  It fails before any request for the store.
  A read that fails is `read_failed` with its exception class, and a read that cannot be converted is `convert_failed` with its exception class, `units_unusable` or the loader's word.
  Allocation failures in either are `out_of_memory`.
  Every store is a row of the recordings table, and the final JSON line counts them so that nothing is left out: `processed`, `too_large`, `read_failed`, `convert_failed` and `other` (the floor's own failures and skips, `out_of_memory` and `read_unavailable`) add up to the stores found.
  A store path is refused (the whole index, exit 6) when any of its segments is empty or starts with a dot (`.partial`, `..`) or when it holds `?`, `#`, `%` or a backslash, and so is a `zarr` path; the first would let a product land in the work directory the run later deletes.
  An EEG store whose path cannot be given product names (no directory, or a file name that is not `<stem>_eeg.<ext>`, such as an EEG group in a `meg` store or a stem that would collide with the dataset's own files) is a skipped row with `unsupported_format`, counted in `other`, with nothing read and nothing written for it.
  The index is checked before anything is read (`validate_document`): it must be an object whose stores have relative `path` and `zarr` and lists of groups with a name, a modality, a positive finite rate and whole, plausible `n_channels` and `n_samples` (text, booleans, fractions, negatives and more than 100,000 channels or 10^11 samples are refused), and a path, a `zarr`, a name or a modality with a lone surrogate (JSON can spell one, and it has no UTF-8, so it would end the run in an encoding error where it is written or hashed) is refused too, and it is read at most to 64 MiB; a malformed index is refused like any other (exit 6, `dataset_unreadable`, nothing written), never an internal error.
  The run fails (exit 4) only when nothing was processed.
- **The commit attestation.** The serving index is often built a few metadata-only commits after the version tag, and its `source_commit` is the commit it was built from.
  `--source-commit` is the commit the caller attests the index was built from.
  The recipe reads `index.json` once, records the SHA-256 of its bytes, and refuses the run (exit 6, naming both commits, nothing written) when the index's `source_commit` is another.
  The caller's check that this commit has the data of the version tag is carried in three more options and only recorded: `--tag-commit` (40 hexadecimal digits), `--commit-equivalence` (`exact` or `metadata_only`) and the repeatable `--commit-delta-path` (at most 32, each admitted by the shared delta rule under [The attested commit of the serving index](#the-attested-commit-of-the-serving-index)).
  For `metadata_only`, the caller uses GitHub's compare call to check that the source commit is ahead of the tag, has no commit behind, and changes only admitted paths.
  When they are absent the run is `exact` with the tag commit equal to `--source-commit`.
  A contradictory attestation stays a usage error, exit 2, found before any request (it is the caller's own arguments that disagree, and nothing about the serving copy is refused); only an index that does not match the attestation is exit 6.
  The contradictions are `exact` with a different tag commit or any delta path, and `metadata_only` with equal commits, no delta path, or a path outside the shared rule.
  The run's network reaches the allowlisted hosts only, so it cannot check the ancestry itself, and the records say so: `commit_check` is `attested_by_caller`.
  A run of the archive uses the same path rule and takes the tag's commit as `--source-commit` ([The attested commit of the serving index](#the-attested-commit-of-the-serving-index)).
- **Provenance.** Every per-store record and the dataset record add `extensions.nemar.input` and `extensions.nemar.reader`.
  `input` is `{kind: "zarr", profile: "serving", zarr_base, zarr_pair, dataset_id, version, source_commit, tag_commit, commit_equivalence, commit_delta_paths, commit_check, index_sha256, zarr_engine_version, stores, bytes_read, hosts_contacted}`: `zarr_pair` is `production` or `staging`, the NEMAR environment whose pair of hosts the run was bound to, `zarr_engine_version` is the index's `engine_version`, `stores` is the store's source path in a store's record (the dataset record has no `stores`: its stores are in the input stores file, below), `bytes_read` counts every byte the transport returned (the dataset total includes the index), and `hosts_contacted` is the sorted list of the hosts actually requested (for a store, while its read; for the dataset, the whole run).
  The input also names what was read, by content (below): a store's record adds `group` (the channel group that was read), `content_sha256` and `locations` (the digest of the positions the store handed eegprep), and the dataset record adds `input_digest`, `input_digest_scheme` and `stores_file`.
  The dataset's per-store lists are not in the dataset record, which would outgrow its 256 KiB cap above a few hundred stores (nm000130's 700 stores made a record of about 495 KB; nemarOrg/nemar-process#163): they are one JSON object in `desc-<label>_inputstores.json` beside the record (`zarr_input.STORES_SUFFIX`, written by the command with the record, `cli.finalize`), `{"stores", "stores_content", "stores_unread", "stores_unread_rows", "reader_locations"}`, serialized as RFC 8785 canonical JSON (`determinism.jcs`) with nothing added, so one run writes one set of bytes.
  `stores` there is every store in scope in index order, and the other four are defined below.
  The record's `stores_file` names that file: `{"sha256": <64 lower-case hexadecimal digits of the file's bytes>, "bytes": <its size>}`; nothing else in the dataset record grows with the number of stores (its rows are kept only while it is under its budget, and its report lists at most 200 recordings), and `tests/recipes/test_zarr_record_size.py` builds the record of 700, 5000 and 10000 stores shaped like nm000130 and holds each under the budget, with nemar-ica's record of 4000 device events and 5000 plan variants among them.
  Every other list of a dataset record is bounded: its rows (kept while the record is under its budget, the rest counted in `rows_truncated`), the report's recordings (200, `records_truncated`), `plan_hashes` (200, `plan_hashes_truncated`), nemar-ica's `fallbacks` (200, `fallbacks_truncated`), and the rest are keyed by a fixed set (devices, datatypes, gate words, the recipe's dataset documents).
  A store's record also adds `extensions.nemar.reader_locations`: eegprep-lean's own record of what it did with the store's positions (`etc["nemar"]["locations"]` as `to_eeg` wrote it, copied whole, with its key names and values and nothing renamed or recomputed): `coordinate_system` and `coordinate_units` as the store stated them, `source` and `file` when the converter that wrote the store says where the positions came from, `located` (how many channels got a position) and, when that is none, `reason`.
  It is null when the store declares no positions, and absent when the source did not turn the store into a dictionary: a recording it did not read, a store whose read failed, and a store whose metadata could not be digested (`undigestable_metadata`), and a store that was read but whose conversion or any later step of the load then failed (`to_eeg`, `eeg_checkset`, normalization, the located-channel count or the loader's checks: `convert_failed`, or `out_of_memory`).
  A store's record adds `extensions.nemar.reader_units` too when its rows state different units or none: eegprep-lean's own record of the units (`etc["nemar"]["units"]`, copied whole), with, for each row, its `label`, the unit `stated`, the `factor` to microvolts (null when the values were kept) and its `source` (`stated`, `estimated` or `none`), and, when a unit was estimated, `estimate` (the `unit`, its `spread_uv` and `channels_used`).
  It is absent when every row states one voltage unit, and wherever `reader_locations` is absent; the input stores file does not carry it.
  The input stores file adds `reader_locations` too (the dataset record no longer carries it), as a map from each such store's source path (every store in scope the source turned into a dictionary, in code point order) to exactly the value that store's record carries, null included, and an empty map when there is none.
  It is the one output that keeps the reader's `reason` for a recording that writes no record of its own: nemar-ica's `iclabel_no_locations` fails before anything of the recording is written.
  A Zarr product is never merged (`aggregate` refuses the Zarr input of either recipe, above), so the map is always one run's.
  `reader` is `eegprep-lean@<version>+<commit>`, the commit read from how the package was installed.
  The engine stays `eegprep@<installed version>` (`eegprep@0.6.0+<commit>` for the commit the lock pins), because the reader is a separate distribution recorded separately.
- **What was read, by content.** The index's digest names the index file, which changes whenever any one store of the dataset is converted again, so a derivative cannot be keyed on it.
  Each store read in full is named by the digest of what the recipe read instead (`nemar.store-content.v1`, the platform's definition, computed in `common/zarr_input.py` from the window eegprep-lean returned, never from the index): the SHA-256 of a header and then the physical values.
  The header is these lines, each ending in a line feed, as UTF-8: `nemar.store-content.v1`; `shape C S` (the channel and sample counts); `rate H`, the 16 lower-case hexadecimal digits of the window's rate (the serving rate; the rate the recording was acquired at, `original_rate`, is never read) as an IEEE-754 binary64, big-endian; `unit` and a space and the unit, or `unit` alone; one `label` line per channel, `label` and a space and the channel's label, or `label` alone; `data float64-le`.
  Two rules decide that text, as eegprep-lean's `unit` and `labels` do: the unit is shared or none (`unit` carries text only when every channel states the same non-empty unit, and otherwise is `unit` alone, so an empty unit is no unit and is never `unit` and a space), and labels are all or none (the lines carry labels only when every channel has a non-empty one, and otherwise every line is `label` alone, so one unlabeled channel makes all of them bare).
  Text is hashed as its UTF-8 bytes exactly as given, with no Unicode normalization and no trimming, so the micro sign (U+00B5) and the Greek mu (U+03BC) are two units with two digests.
  The values follow as C times S binary64 numbers, little-endian, channel-major, whatever the array's layout in memory.
  A unit or label that enters the header with a carriage return or a line feed (or a lone surrogate), or a list that is not one entry per channel, has no digest (text the two rules drop is never looked at), and neither has a group with no channel or no sample, a rate that is not finite, or a value that is not finite (a non-finite scale, offset or digital value, or a product that overflows, is a non-finite value, because the values are what eegprep-lean made of them with a multiply and then a separately rounded add, never a fused one): the store is `failed` with `convert_failed` and the detail `undigestable_metadata`, and is never digested from a guess.
  The digest is computed as soon as the read returns, so a store the floor then fails (`all_channels_flat`, a unit that is not a voltage) is still a store that was read in full and has one.
  Each store read in full is also named by the electrode positions it was handed (`nemar.store-locations.v1`, the platform's definition, nemar-cli ADR 0123 as amended on 2026-11-16, computed in `common/zarr_input.py` from what eegprep-lean read: `Window.labels` and `Window.electrodes`): a recipe's output depends on them (ICLabel's scalp maps, and the floor's RANSAC branch), and the content digest holds none.
  The text is these lines, each ending in a line feed: `nemar.store-locations.v1`; `system` and a space and the coordinate system the store states, or `system` alone; `units` and a space and the unit text, or `units` alone; then one line per channel in stored order, `position` and a space and the three coordinates as the store states them (before any unit change, axis change or recentering), each as the 16 lower-case hexadecimal digits of an IEEE-754 binary64, big-endian, or `position` alone.
  The system and units carry text only when the store declares positions and the text is non-empty (anything that is not text is the empty string).
  A channel gets coordinates only when every channel of the group has a non-empty label (the all-or-none rule again), the store holds an entry under exactly that label (no case fold, no trimming, no Unicode normalization), and that entry is three finite numbers that are not booleans (eegprep-lean has already dropped the others, an integer too large for a binary64 among them: the definition gives that channel no position and no refusal).
  The pinned reader reads a store root's numbers as the definition does, in three cases that a store the converter writes (floats in an object) never meets.
  An integer coordinate too large for a binary64 (any of at least 2^1024 minus 2^970, and an integer literal of more than 4300 digits) is a channel without a position, because the reader parses the root's integers as binary64 as `JSON.parse` does: the store is read, digested and has its row, and the other channels keep their positions.
  Every zero coordinate (`-0`, `-0.0`, `0`) is read as positive zero, so two stores that differ only in the sign of a zero have the same channel locations, to the last bit, and the same digest.
  An `electrode_positions` that is not an object is refused, as the definition refuses it, under the reader's own name: the store is `failed` with `read_failed` and the detail `ElectrodePositionsNotAnObject` (the class name, a subclass of `IndexError_`), is not digested, has no row in `stores_content` and is listed in `stores_unread`.
  A store root whose `attributes` is any value Python counts as false (null, an empty list, and also `0`, `0.0`, `false` and an empty string, through the reader's `document.get("attributes") or {}`) is reduced by the reader to no attributes: it declares no positions and has the digest of a store without them.
  Any other `attributes` that is not an object (a non-empty list, a non-zero number, a non-empty string, `true`) is not reduced: the reader raises `AttributeError` on it, and the store is `failed` with `read_failed` and the detail `AttributeError` (the class name), is not digested, has no row in `stores_content` and is listed in `stores_unread`.
  This is a deliberate divergence from the platform's definition: nemar-cli's `storeLocationsText` refuses any `attributes` that is not an object, null and an empty array included, while the recipe gives a store whose `attributes` is null or an empty list the digest of a store without positions, because the digest names what the pinned reader handed eegprep, and that is no positions.
  A zero is written as positive zero whatever its sign.
  The labels are not written (the content digest fixes them and their order), and neither is the converter's provenance: `electrode_positions_source`, `electrode_positions_file` and `electrode_coordsystem_file` do not change what eegprep receives, so they are never hashed and a recipe never branches on them.
  A store that declares no positions has a digest too, of the text with every `position` alone; it is never `none`.
  A system or units text that enters the text with a carriage return, a line feed or a lone surrogate has no digest, and the store is `failed` with `convert_failed` and the detail `undigestable_metadata`, like an undigestable unit.
  The positions of a store whose coordinate system or unit eegprep-lean refuses are still hashed (the store declared them), so a reconversion that fixes a coordsystem file moves the digest.
  `stores_content` in the input stores file lists `{"path", "group", "content_sha256", "locations"}` for every store in scope that has a digest, sorted by path in code point order (the order of the paths' UTF-8 bytes, which Python's `sorted` gives and a UTF-16 comparison does not above U+FFFF).
  `locations` is the store's locations digest or exactly `none`, which means that a recipe by design handed eegprep no positions from the store and never that the store had none: both Zarr recipes hand positions to eegprep through `to_eeg`, so no row written here says `none`.
  `stores_unread` is the list of the stores in scope that have no digest, sorted by path, and empty when everything was read: never read (`out_of_memory`, `read_failed`, a store whose products cannot be named, and, for a recipe that declares `--time-budget-s`, a store the time budget left out), or not digestable (`convert_failed`, `undigestable_metadata`); the floor declares no time budget.
  `stores_unread_rows` gives each of them as `{"path", "group", "code"}`, sorted by path in the same order, its paths exactly those of `stores_unread`: `group` is the channel group the run would have read, from the index (the store's one EEG group; the first in index order when it has several, which the read refuses to choose between), and `code` is the code of the store's row in the recordings table (`read_failed`, `convert_failed`, `out_of_memory`, `time_budget`, `unsupported_format`, whatever the run met), stated as it is: the platform decides which codes it keys and refuses the transient ones itself.
  A store whose load failed keeps the code it failed with; a store the run never loaded (the time budget, a product name that cannot be made) or whose worker ended before it reported takes the code of its row when the dataset record is built (`ZarrSource.settle`), and a store in scope with neither a digest nor a code is refused, because a run gives every store a row.
  `input_digest` (the field keeps its name) is `nemar.input-digest.v3`, and `input_digest_scheme` says so, whether or not anything is unread (nemarOrg/nemar-cli#2861, which amends nemar-cli ADR 0123 decision 7): `sha256:` and the SHA-256 of the UTF-8 text of the line `nemar.input-digest.v3` and then one line per store in scope, every row of both lists sorted together by path in code point order, a store read in full as the version 2 line `path TAB group TAB content_sha256 TAB locations LF` and a store that was not read as `path TAB group TAB unread TAB code LF` (`unread` the literal word, `code` matching `^[a-z0-9_]{1,40}$`), each text as given; no rows at all is the digest of the header line alone.
  So a partial run names its whole input, the stores it could not read included: a run that fails the same stores the same way again has the same digest, and one that reads a store it could not read before has another.
  The header lines mean that a version 1, a version 2 and a version 3 text are never the same bytes.
  The version 1 digest (`input_digest`, the lines of three fields with no header) and the version 2 digest (`input_digest_v2`, the read rows alone under the header `nemar.input-digest.v2`) stay defined, because records written before this change state them, and no record written now does; a record from before is not keyed under version 3.
  The functions that make the input digest refuse a row that is not one (not an object, a list included, or without a path, a group, a content digest or a `locations`; a path repeated; an empty path or group; a tab, line feed, carriage return or lone surrogate in a path or group; a content digest or a `locations` that is not 64 lower-case hexadecimal digits, `locations` being the one that may also be exactly `none`), as the platform's do, and version 3 also refuses an unread row without a path, a group or a code, a code of any other shape, and a path that is both read and unread; unlike the platform's they do not refuse no rows at all, and the key consumer's coverage check comes first.

  A derivative is keyed on the version 3 digest when the read rows and the unread rows together are exactly `stores`, each once, with at least one read row, and the codes of the unread rows are ones the platform keys (it refuses the transient ones: `out_of_memory`, `internal_error`, `disk_error`, `time_budget`); such a derivative is partial, and says how many stores it lacks (nemarOrg/nemar-cli#2861).
  A record of version 2 with a non-empty `stores_unread` stays unkeyable.
  A store read is retried before it is called unread: a request that fails for a reason that can pass (a timeout, a connection refused, reset or closed before an answer, an answer cut short, an answer of 429 or 5xx) is made again after waits of 1, 2 and 4 seconds (`RETRY_DELAYS_S` in `common/zarr_input.py`, a `Retry-After` header is not read), to the same allowlisted host, each attempt counted in the request counts, and only the last failure is the store's; a lookup that failed for now (`EAI_AGAIN`) and a TLS connection closed before its close was agreed (`SSLEOFError`, `SSLZeroReturnError`) can pass too.
  A store whose read failed because a request ran out of those retries is `read_unavailable`, never `read_failed`: the host did not answer, and the store may be read later, so the platform treats the code as transient and does not key it; any other answer (a 404, a refused redirect, a reply past its limit, a certificate or a name that does not exist, the network fence's refusal) is the store's at once, `read_failed`, and the fence's refusal is never retried.
  A transport has a circuit breaker per host: after 3 requests in a row that ran out of their retries (`BREAKER_AFTER`), it opens, and from then on one request at a time is the probe, made once with no retry, at most every 30 seconds (`BREAKER_PROBE_S`), while every other request to that host waits, holding no slot, for the probe's answer or the next probe; a probe that fails waits for its next turn the same way.
  An answer that is not a 429 or a 5xx closes the breaker and every waiting request goes on with its retries; a 429 or 5xx, a failure that can pass, or any other exception on the probe leaves it open.
  So a short outage (a burst of 429s or 5xx, a few seconds of dropped connections) delays the stores after it and loses none of them: only the requests that opened the breaker end `read_unavailable`.
  Only once the breaker has been open for 15 minutes in a row (`BREAKER_OUTAGE_S`) does a request that is not the probe fail at once (`ReadUnavailable`, `read_unavailable`), and a probe that fails then is the request's answer; a host that is down for good therefore costs three requests' full retries (each attempt up to its 60-second timeout), one attempt per probe interval for 15 minutes, and then nothing per store, never four timeouts for every request of every store.
  Each worker of a run of several recordings at once has its own transport, and so its own breaker (`tests/recipes/test_zarr_retries.py`: a host down for a moment, whose later stores are all read, and a host down past the cap, whose later stores fail at once).
  The platform records these and cannot verify them until the converter writes each store's digest at commit.
  `tests/recipes/test_store_content.py` holds version 3 to its definition, written out there, and asserts the definition's vectors (four store digests, a partly labeled group and a separately rounded multiply then add among them, and two input digests, the second pinning code point order, which are the platform's and are never edited here), each also written out from the definition alone, with real eegprep-lean windows, and the locations digest's and the version 2 input digest's vectors, the platform's file at its merge commit (`tests/fixtures/derivatives-vectors.json`, byte for byte), with every locations vector given to eegprep-lean's own parser before the digest, and again as a store root spelled like the file (a 400-digit integer, `-0`) and read by eegprep-lean's `read_electrode_attributes`, so the reader's own parse of the root is what the digest is checked against.
  `test_zarr_locations.py` runs real stores that declare positions through the recipe's own source and floor: the cross-route check (the EEG fixture through the BIDS route, and a store with the same labels and the fixture's `electrodes.tsv` positions through the Zarr route, give equal `X`, `Y`, `Z`, `theta` and `radius`), the floor's branch, nemar-ica's precondition, the rows and `reader_locations`, that a moved coordinate changes the key while the converter's provenance does not, and the reader's three edge cases on real stores (an integer past binary64 and a 4400-digit integer literal are channels without a position in a store that is read and digested, four spellings of a zero give the same values and digest, and a position map that is no object fails the read as `ElectrodePositionsNotAnObject`), that a root whose `attributes` is null or an empty list declares no positions while a non-empty list fails the read as `AttributeError`, and that a nemar-ica run whose stores all end `iclabel_no_locations` keeps each reader's `reason` in the dataset record's `reader_locations`.
  No version moved with this change, nor with the later move of the reader's pin to sccn/eegprep#627: when they were made nothing had been published from a commit where a layer is `1.0.0-b1`, so N stayed 1 (it moved to 2 later, under 'For the next recipe').
- **The network rule.** No host is ever taken from data: the allowlist is a fixed list of host pairs, one per NEMAR environment, written in code (`ZARR_HOST_PAIRS`: each Zarr host with the public bucket host its reads redirect to, named `production` and `staging` in `PAIR_NAMES`), and a change of any host is a reviewed change of that file.
  The security argument is that every host is NEMAR's own and none comes from data: not from the command line, not from the serving index and not from a redirect.
  `--zarr-base` must be `https://` plus the Zarr host of one pair, exactly (lower case, no port, no user name, no path), and the run is then bound to that pair: the index's `data_base` must be `https://` on the data host of that same pair.
  The Zarr host of one environment with the data host of the other is refused like any host outside the list; the run is refused (exit 6, naming the field and never the value) before any chunk is read, and nothing is written.
  The index must also name the Zarr host's own contract base (`<zarr base>/<id>/zarr/`).
  Every request is made by the recipe's own transport, which follows redirects itself and at most once: the answer of the Zarr host to a read is a redirect whose `Location` header names the public bucket, and that one hop is followed only when the target is `https://` on the data host of the run's pair; a redirect to any other host (the data host of the other pair included), to plain http or another scheme, to an address with a user name or a port, to an IP literal, to the Zarr host again, or a second hop, is refused and its target is never requested.
  A first request to the Zarr host of the other pair is refused the same way.
  The standard library's automatic redirects and its proxy handling are not used (the environment's proxy variables have no effect), and a request carries a User-Agent and a `Range` header and nothing else: no credentials, no cookie.
  A response is read at most to a limit: 64 MiB for the index, as many bytes as the range is long for a ranged read (a longer reply is refused), 256 MiB for any other object; each read has a timeout, and at most eight reads are in flight at once (the counters of bytes and requests change under a lock, because reads run on worker threads).
  As a second fence, a `sys.addaudithook` installed by the recipe's run (`zarr_hosts.Fence`) refuses a lookup of any host not on either pair (it is opened before the base is read, so it holds both; the transport's binding to one pair is the narrower line), a connection (and a datagram or fast-open send to an address) to a loopback, private, link-local or otherwise non-public address, so a name that resolves to an internal address cannot be reached; an IPv6 address that carries an IPv4 address (mapped, 6to4, Teredo, NAT64, IPv4-compatible) is judged by the address it carries too.
  The hook cannot tell which public address belongs to which name, so after one allowed lookup it lets a connection to any public address pass (it refuses one with no allowed lookup at all); that is accepted, because the transport's checks on the URLs bind a request to a host and the TLS check of the host name binds the connection to the name.
  An audit hook sees only the interpreter's own calls: a subprocess, `ctypes` or a native extension is out of its reach, and the real boundary against them is the network policy of the container the job runs in (launch specification v2 and the runner's container, R3 and R4 of the plan), not this hook.
  An audit hook cannot be removed from a process: it is installed once, does nothing while no run is open, and the tests that need a stand-in on the loopback address switch the fence off for the run and show the fence itself in a child process.
  A recipe that reads a directory runs inside a fence with an empty allowlist, so it can neither look up nor connect to anything (a test makes its preflight hook try both).
  The tests (`test_floor_input_zarr_hosts.py`) cover each refusal above, a redirect from the Zarr host to the data host that succeeds, and the records' `hosts_contacted`; `test_floor_input_zarr_pairs.py` covers each pair accepted, each crossed combination refused, a base that is not exactly a Zarr host (a port, a path, a user name, upper case), the fence over both pairs, and a run on the staging pair; `test_floor_input_zarr_network.py` builds its allowed set from the code's constants and runs inside the fence against the live hosts.
- **The image.** The `runtime` group holds `zarr==3.4.0` and `eegprep-lean[zarr]` at a commit of sccn/eegprep (the head of sccn/eegprep#1714, 7c6ade29961c82cdee1933da23ec1df77ae85f05, which converts each row by its own unit and holds #669, #627, #626 and #616, so it reads a store's electrode positions as the locations digest defines them).
  The records of an image name that commit in `extensions.nemar.reader`.
  The next move is to the eegprep release that contains the reader, by the card that pins that release.
  `scripts/validate_signaljourney.py FILE` checks a file against the packaged schema (exit 0 when valid, 1 with the validator's messages).

The tests: `tests/recipes/test_floor_input_zarr_args.py` (arguments, the input option, the old name, attestation), `test_floor_input_zarr.py` (a local stand-in for the serving copy: real Zarr stores over real HTTP, redirecting from the Zarr host to the data host the way production does, with the one function that touches the network, `fetch_https`, answered by it, and the records' content digests), `test_floor_input_zarr_metadata.py` (a store that cannot be digested, a channel group with another name, the order of the stores not read, and the two rules for labels and units), `test_store_content.py` (the digests), `test_floor_input_zarr_hosts.py` (the network rule and the index checks), `test_floor_input_zarr_pairs.py` (the host pairs), and `test_floor_input_zarr_network.py`, which reads the public serving copy of the demo dataset and runs only with `-m network`:

```bash
uv run --frozen --group runtime --extra cpu pytest tests/recipes/test_floor_input_zarr_network.py -m network -q
```

### The cleaned EEG: `_desc-nemarfloor_eeg.bzx`

On this input, and only on it, the floor writes one more file per recording that succeeded, `<entities>_desc-nemarfloor_eeg.bzx`, beside the recording's other files: the floor's working copy after the bad-channel step, every sample.
nemar-cli's ADR 0176 decides it (its decisions 1, 3, 4, 5, 6, 7 and 11); this section says how the floor carries it out.
A run on the archive copy writes none and has no `signal` step: its rate is the recording's own, on a grid no serving store shares.

- **What it holds.** The signal channels (typed `EEG` or untyped) left after the flat-line and bad-channel removals, after the drift filter and, where a round was kept, line-noise removal, with every sample kept; bad windows and flat stretches stay flagged in `_badsegments.tsv` and `_samplemask.tsv`, whose sample indices count this file's samples (`mask_grid`).
- **The store.** One biosig-zarr store, written by biosigIO's Zarr exporter (`biosigio[zarr]==1.2.14` in the `runtime` group, the converter version every serving store and index states as `biosigio_version`), so `format` is `biosigio-zarr` and `format_version` is 2, as the serving copy's.
  biosigIO 1.2.14 declares wfdb as a core dependency, which the exporter never imports and which would bring physionet, boto3, botocore and aiohttp and move python-dateutil down: it is left out of the resolution (`[tool.uv] exclude-dependencies`) until card BIO1 removes the exclusion after a biosigIO release moves wfdb into an extra, and `tests/recipes/test_signal.py` writes a store without it.
  One channel group, `eeg_<rate>hz`, of modality `EEG`, at the source group's rate and with its `n_samples`, nothing resampled (`original_rate` and `target_rate` are the serving rate).
  Each channel is `int16` scaled from its own cleaned range by biosigIO's rule, `scale = (max - min) / 65535` and `offset = min + 32768 * scale`, never the serving copy's scale, so no finite sample clips and the error is at most half a `scale`.
  Each channel's label and `channel_type` are the source group's for that row (a row that states no type keeps none), and the unit is `uV`, the floor's working unit.
  Level 0 is in 4-second chunks inside 300-second shards (fewer for a shorter recording), blosc with zstd at level 5 and byte shuffle; `n_view_levels` is 0 and `view` is an empty group.
  The source store's `events` group is copied object by object, unchanged; a store with no `events` group gives the exporter's empty one.
  The root states the exporter's attributes, with `recording_metadata` empty and `subject_info_excluded` true; the source root's `power_line_frequency` and electrode attributes, the positions of the kept channels only; and the source's `nemar` block with `derived` true, `contract_url` null and the member `derivation`.
  The exporter's `created_utc` is left out: it is the clock of the run, and two runs on the same data write the same bytes without it.
- **`nemar.derivation`.** `format` `nemar.derived-signal.v1`, `recipe`, `recipe_version`, `engine` (the record engine's `package@version`, the derivative key's `engine` line), `steps` (the record's steps that changed the samples, in order: the selection of the signal channels when it ran, the flat-line and bad-channel steps when they removed a channel, the drift filter, and the line-noise step when it kept a round), `record` (the recording's signalJourney record, relative to the file: its name, since it is beside it) and `source`, the store's row of the job's input digest (`path`, `group`, `content_sha256`, `locations`).
  No runner fact is written anywhere in the file (nemar-cli's runner-fact lists, "Runner facts"): a store whose attributes held one is refused before it is packed.
- **Packing.** The store is packed by NEMAR's one rule (`common/bzx.py`, a port of nemar-cli's `shared/contract/bzx-pack.ts`): every entry stored, ZIP64 everywhere, fixed fields, the rule's order and the canonical comment `{"biosig-zarr":{"format":"biosigio-zarr","format_version":2}}`.
  `tests/recipes/test_bzx_pack.py` holds the packer to every vector of nemar-cli's `bzx-pack-vectors.json`, copied by digest ([contracts.md](contracts.md)).
  The store is written into a scratch directory beside the file, its layout is computed from each object's size and CRC-32, and the file is written a header and a block at a time, so no whole file is held in memory; the scratch directory is removed with the store.
- **The record.** A last step, `signal` (`nemar_process.common.signal.write_signal`), takes the bad-channel step's working copy (its input source and `dependsOn` name that step, or the last step before it that ran when it was skipped) and writes the file as a `file` output target of format `BZX`.
  Its `extensions.nemar.outputs` entry has the role `signal`, with the file's `size` and `sha256`.
  Its parameters state the writer and its version, the sample type and the quantization rule, the codec and the chunking, the view levels, the packing rule and the SHA-256 of the vectors that pin it, and the upload bound, so the plan hash changes with any of them.
  Its `qualityMetrics` state the channels, the samples, the group, the file's bytes and the store's own `nemar.store-content.v1` digest (`contentSha256`), the digest a reader computes from the file, so a view or a child recipe can name the signal as it names a serving store.
  It is not a step of `STEP_ORDER`, which the archive input and nemar-ica share: it is the one step of `ZARR_STEPS` beside it, and the floor's checkpoint map counts it at `quality`, after `qc`, from `1.0.0-b6` on (nemar-cli's registry holds the same map), so a recording that fails in it passed `import` and `preprocess` and failed `quality`.
- **Skips.** A recording whose cleaned signal holds a non-finite sample (`signal_nonfinite`), or whose file would be longer than one upload's 5,000,000,000 bytes (`signal_too_large`, known from the layout before a byte of the file is written), has no file; the step is a skip with that reason, the table's `signal_size` is `n/a`, and the rest of the product is kept.
- **The reads.** On this input the load also reads the store root's `zarr.json` and its `events` group (`ZarrSource.load(path, signal=True)`, `signal_objects`), in the same count of bytes and hosts as the rest of the store; a failure to read them is the store's read failure like any other.
  nemar-ica on the same input reads neither and writes no signal.

`tests/recipes/test_signal.py` runs the command on the Zarr stand-in with a store that carries a root `nemar` block, positions, the power-line frequency and events, and one with a flat channel and an untyped channel, and reads every file back three ways (Python's `zipfile`, the packer's own layout, and a Zarr store opened from the archive): every sample within half a `scale` of the working copy recomputed through the same source, the source's rate, `n_samples` and events byte for byte, the derivation's source row in the job's input digest, no runner fact, the content digest as eegprep-lean computes it, and a non-finite sample, a file over its bound and the archive input each writing no file.

## `nemar-ica` 1.0.0-b8: the decomposition

`nemar-recipe run nemar-ica` decomposes every recording of a dataset into independent components, on the floor's cleaned data, and writes the decomposition, ASR's state and ICLabel's classification as files with a signalJourney record that names every setting, version, digest and fact that decides what the numbers are.
It is one recipe with two inputs, as the floor is (`--input bids`, the default, or `--input zarr`; the Zarr input block of every record is written by the same common code as the floor's), and the product label is `nemarica`.

**The decomposition is pAMICA's.**
pamica computes it, through eegprep's `pop_runica(icatype='pamica')`: pamica 0.4.0, backend `AMICATorchNG`, pipeline `pamica.AMICA(backend='torch').fit`, float64, a fixed seed of 5489, component order by variance (`reorder` on).
The record names all of that, in the words eegprep writes them, and makes no claim that the result equals EEGLAB's AMICA: the comparison with EEGLAB's binary is informational (below), and no sentence of this page or of a record says the two agree.
Reproducibility is pAMICA's promise as eegprep states and tests it: the same seed, data, settings, pamica and torch versions, in float64 on the CPU with one thread, give identical files on one machine.

### The steps

The floor's chain comes first, and its decisions are the first steps of the record (`load` to `qc`, the bad channels already removed from its working copy, which is what the next steps receive; the record also states the hash of those first steps as a floor plan, `floor_plan_hash`).
It is the floor as it is, with the floor's own values (`clean_drifts` with its 0.25 to 0.75 Hz transition, RANSAC's `corr_threshold` 0.8 and `max_broken_time` 0.4; the owner's option A, 2026-12-01), either replayed from the stored floor's decisions (`--floor-decisions`, "Starting from the stored floor" below) or, without that option, run in the job by the same step functions; so `floor_plan_hash` is the plan hash of the `nemar-floor` product of the same recording at the version the job uses.
`1.0.0-b2` ran the floor with three of legacy NEMAR's values in their place (a 0.5 Hz FIR high-pass, RANSAC's 0.85 and 0.5); "Compared with legacy NEMAR" below keeps the comparison.
Then, each an eegprep call:

| # | Step id | eegprep function | Parameters (passed, then what eegprep applies) | Notes |
|---|---|---|---|---|
| 10 | `asr` | `eegprep.clean_asr` | `cutoff=30`, `return_state=True`, `maxmem=1024`; applied `window_len`, `step_size`, `max_dims=0.66`, `ref_maxbadchannels=0.075`, `ref_tolerances=(-3.5, 5.5)`, `ref_wndlen=1.0`, `use_gpu=False`, `useriemannian=None` | on the working copy with its `chanlocs`, so the state names its channels; the state is written as `_asr.json`; the cutoff is the owner's 30, in place of eegprep's 5 (legacy NEMAR used 20: "Compared with legacy NEMAR" below); the repair is the decomposition's input (nothing is cut), and the share of samples it repaired is measured and recorded (`asrBurstFraction`; below) |
| 11 | `reref` | `eegprep.pop_reref` | `ref=[]` (the average reference) | |
| 12 | `ica` | `eegprep.pop_runica` | pAMICA: `icatype='pamica'`, `reorder='on'`, `n_models=1`, `n_mix=3`, `max_iter`, `block_size=131072`, `seed=5489`, `device`, `threads` (passed, not recorded: a runner fact), `pcakeep`, `do_reject=False`, `rejsig=3.0`, `rejstart=2`, `rejint=3`, `maxrej=3`, `use_min_dll=True`, `min_dll=1e-9`, `maxincs=5`, `use_grad_norm=True`, `min_nd=1e-7`; the binary: `icatype='runamica15'`, `reorder='on'`, `num_models=1`, `num_mix_comps=3`, `max_iter`, `pcakeep`, `max_threads` (passed, not recorded), `amica_binary`, `do_reject=0`, `rejsig=3.0`, `rejstart=2`, `rejint=3`, `numrej=3`, `use_min_dll=1`, `min_dll=1e-9`, `use_grad_norm=1`, `min_grad_norm=1e-7` | ICA fits on the ASR-repaired, re-referenced copy (nothing cut); at most `--ica-max-iter` (4000) iterations, fewer when AMICA's own stops end it; rank `pcakeep = min(N_good - 1, 64)`, where `N_good` is the channel count after the floor's removal (the average reference takes one dimension); each component scaled by eegprep, inside the fit, so that its mixing column has a root mean square of 1, and the scale then checked ("The components' scale" below) |
| 13 | `iclabel` | `eegprep.pop_iclabel` | `icversion='default'` | eegprep's packaged network, `iclabel.onnx` (full precision, through onnxruntime; the record names it and its SHA-256) |

Then, at the checkpoint `quality`, the recipe's two quality plugins, each a step of the record named by the plugin and pinned by its version and source tree (`steps.PLUGINS`): `nemar-quality` 0.2.0 and `nemar-spectrum` 0.1.0, on the inputs [plugins.md](plugins.md#in-nemar-ica) states; a plugin that fails is a skip, `plugin_failed`, and the recording is kept.

ASR's memory budget is fixed and recorded because a smaller or missing one makes `asr_process` replace it with half of the machine's free memory, and the cleaned data then depend on the machine: 1024 MB covers 64 channels up to a lookahead of about 10,000 samples (channels times channels times lookahead samples times 24 bytes).
eegprep warns when the budget is below that, and the recipe listens to the warning for the length of the call (the command silences warnings for the whole run) and fails the recording with the detail `asr_maxmem`, writing nothing for it: a state that cannot reproduce its data is never written.
pAMICA's own settings that eegprep does not pass are eegprep's `runamica15` table (`_AMICA_DEFAULTS`, as sccn/eegprep#617 merged it), and the record states every value:

| Setting | As applied | pAMICA's own default |
|---|---|---|
| `lrate` | 0.05 | 0.1 |
| `minlrate` | 1e-8 | 1e-12 |
| `maxdecs` (eegprep's `max_decs`) | 3 | 5 |
| `use_min_dll`, `min_dll`, `maxincs` | true, 1e-9, 5 (the recipe's; eegprep's table has `use_min_dll` off) | true, 1e-9, 5 |
| `use_grad_norm`, `min_nd` (eegprep's `min_grad_norm`) | true, 1e-7 (the recipe's; eegprep's table has it off) | true, 1e-7 |
| `do_newton` | true | false |
| `newt_start` | 50 | 20 |
| `newtrate` | 1.0 | 0.5 |
| `rholratefact` | 0.5 | 0.1 |
| `invsigmin`, `invsigmax` | 1e-5, 100 | 1e-4, 1000 |
| `rho0`, `do_mean`, `do_sphere` | 1.5, true, true | the same |
| `block_size` | 131072 (the recipe's) | 8192 |
| `seed` | 5489 (the recipe's) | none |
| `do_reject`, `rejsig`, `rejstart`, `rejint`, `maxrej` | false, 3.0, 2, 3, 3 (the recipe's: rejection off, its schedule AMICA's own defaults, `numrej` in `runamica15.m`) | false, 3.0, 2, 3, 1 |

Whether eegprep's table matches EEGLAB's `runamica15.m` or the binary pAMICA ships is the pAMICA parity workstream's question (sccn/eegprep#619), and this recipe sets and tunes no engine default.
AMICA's own convergence stops are on, at the Fortran program's defaults (the owner's "conservative" choice, 2026-11-23): a fit stops when its log-likelihood gains less than `min_dll` for more than `maxincs` consecutive iterations (`stop_reason` `min_dll`), when the norm of its weight update falls to `min_nd` (`grad_norm`), or at `max_iter`, 4000 by default (`max_iter`); the record states the reason and the iteration (`stop_reason`, `iterations`), and the recordings table has both.
The binary has no stop reason eegprep reads (null); eegprep writes `min_dll` and `min_grad_norm` into its parameter file as real numbers at the pin (sccn/eegprep#680, which wrote them as `0.000000` before), so the binary reads the thresholds as passed (`test_the_binary_reads_amicas_convergence_thresholds_as_passed`).
`did_converge` is eegprep's (`stop_reason != 'max_iter'`) and never pAMICA's own `converged_`.

AMICA's sample rejection is off (the owner's decision, 2026-11-23: on the fixture it made the decomposition depend on the seed), and its schedule is passed and hashed at AMICA's own defaults, so turning it on is a change of the plan: were it on, a sample whose log-likelihood falls more than `rejsig` standard deviations below the mean would be dropped from the fit at iteration `rejstart` and then every `rejint` iterations, `numrej` times in all (pAMICA's `maxrej`, whose own default is 1).
The settings reach pAMICA's torch backend through `pop_runica` unchanged (on the CPU and the GPU alike) and the binary through the parameter file eegprep writes; the plan hashes them.
Were it on, the `pamica` block would say how many samples it dropped (`rejection_passes`, `n_good_samples`, `n_rejected_samples`: sccn/eegprep#674, closing #671), and eegprep would leave out `best_ll` and `best_iter`, which the record copies to its top level, so turning the rejection on needs that copy changed too.

The decomposition keeps `min(N_good - 1, 64)` components: the average reference takes one dimension, ASR repairs without lowering the rank, and no channel is interpolated, so `N_good - 1` is the numerical rank of the decomposition's input, and one more component would be fitted to a dimension the data do not hold (`test_the_rank_is_one_less_...` in both test files checks it on the input itself).

#### The components' scale

On both engines and on a fit moved to the CPU alike, each component is scaled so that its mixing column (a column of `icawinv`, of `_mixing.tsv`) has a root mean square (RMS) of 1, by eegprep's own `scale_ica_to_rms_microvolt` (`eegprep.functions.popfunc._ica_utils`), as EEGLAB's `eeg_checkset` does by default (`option_scaleicarms`).
eegprep calls it itself, at the end of every fit `pop_runica` makes: `eeg_pamica` and `eeg_amica` end with it since sccn/eegprep#1141 (commit `1ec5e86f`, at the pin since the move to `develop` at `67ee52f3`, [upstream.md](upstream.md)), as `eeg_runica` and `eeg_picard` already did.
The recipe never scales: `scale_components` checks the fit eegprep returned before anything else reads it (the checks, the components' variance, the browser's matrix, the plugins and ICLabel).
A second scaling would leave the matrices as they are, up to rounding, and overwrite eegprep's copy of the weights before the scaling (`etc["icaweights_beforerms"]`, with `etc["icasphere_beforerms"]`) with the scaled ones, so a fit could no longer be replayed from it; until that move the recipe called the function itself, right after the fit.
The scaling multiplies each activation by a positive gain and divides its mixing column by it.
Unchanged, up to floating-point rounding: the decomposition, the back-projection, `variance_pct` (`eeg_pvaf`), `mir_nats` (`eeg_mir`, which a rescaling does not change) and `_sphere.tsv`.
Changed: the four stored matrices (`_weights.tsv`, `_unmixing.tsv`, `_mixing.tsv` and `_servingunmixing.tsv` are the scaled ones), ICLabel's probabilities (`_components.tsv`), the plan hash and every digest taken over them.
With the probabilities a component's most probable class can change, and so `_icclasses.json` and `pct_brain_components`.

Why: ICLabel's scalp-map and autocorrelation features are normalized, and its power spectral density (PSD) feature is not scale invariant, so a component's class follows the scale it is handed.
Without the scaling that scale is each engine's own convention (pAMICA's mixing columns have unit norm in the sphered space, the `amica15` binary's unit norm over the channels), not the one EEGLAB gives ICLabel.
Measured on 15 recordings of the public dataset nm000132 (25 to 29 components each) on 2026-12-06, with pAMICA 0.4.0 and the `amica15` binary:

- on six recordings fitted by both engines at 2000 iterations, the most probable class differs on 25 of 162 matched components as the engines return them (Brain 67 for pAMICA, 86 for `amica15`), and on 2 of 162 with both scaled to RMS 1 (Brain 68 and 66);
- giving the pAMICA components the `amica15` components' PSD feature moves those 25 to the `amica15` class, all 25; their scalp maps move none, their autocorrelations none;
- the recipe's pAMICA decompositions at 4000 iterations, scaled to RMS 1: 5 of 408 components change class, one on each of 5 of the 15 recordings, each between Brain and Other; the share of Brain components moves by a median of 0.00 and a mean of -0.21 points.

The `ica` step's parameters, and so the plan hash, and `_ica.json` state the scaling: `component_scale`, with the function's qualified name (`function`), the RMS each mixing column is scaled to (`target_rms`, 1.0) and who calls the function (`applied_by`, `"eegprep"`: the recipe only checks).
eegprep's function returns the fit unchanged when its `option_scaleicarms` is off, so the recipe does not assume the scaling, and two failures end the recording at `ica` (`internal_error`) with nothing written (`tests/recipes/test_ica_rms_scale.py`).
`rms_scale_not_applied`: eegprep did not scale the fit, which the recipe reads from eegprep itself, the marks (`etc["icaweights_beforerms"]` and `etc["icasphere_beforerms"]`, both) its function leaves only when it scales (an earlier mark in the recording is left out of what the fit is given, `without_scale_marks`), never from the size of a miss.
`rms_scale_inexact`: eegprep scaled the fit and a mixing column still misses an RMS of 1 by more than 1e-9.

### The decomposition input and the browser weights

The chain is the same on both inputs, and the record says what the fit was given, in `extensions.nemar.ica.decomposition_input`:

```json
{"source": "archive" | "serving_copy",
 "preprocessing": [{"step": "drift", "function": "eegprep.clean_drifts"}, ...,
                   {"step": "asr", "function": "eegprep.clean_asr"}, ...],
 "store": {"path": "...", "group": "...", "content_sha256": "..."},
 "channels": ["Fp1", ...],
 "channel_types": [["Fp1", "EEG"], ..., ["ECG", "ECG"]], "channel_types_sha256": "...",
 "reference": "average", "unit": "uV"}
```

`preprocessing` names, in the order they ran, the steps of the plan whose functions changed the data the fit received (the channel selection, the flatline and bad-channel removals, the drift filter, Zapline-plus when it cleaned a noise frequency, ASR's repair and the average reference); their parameters are those steps'.

ASR repairs its bursts and nothing is cut (the owner's decision, 2026-11-23); what it repaired is measured, so a recording with much noise shows: `asrBurstFraction`, from 0 to 1, the share of the recording's samples that ASR's reconstruction changed.
Three things bound what it says.
It counts at ASR's update resolution: ASR judges windows of `window_len` (0.5 s) and updates its reconstruction every `step_size` samples (50 at 200 Hz), blending between updates (both are in the state, `_asr.json`), so a burst of a few samples marks a whole span of about a window or more (the fixture's spans run from 99 samples, 0.5 s, to 5 s), and the share counts those spans, not the samples a burst itself occupied.
It is relative to the recording's own calibration: ASR measures each window against the cleanest part of the same recording, so the cutoff of 30 is 30 standard deviations of that recording's own clean data, and a recording that is noisy throughout calibrates on noisy data and can show a small share.
So it is comparable across recordings and datasets as the same rule applied to each (the cutoff is fixed at 30, against each recording's own reference), not as an absolute amount of noise: 0.02 means ASR rebuilt 2% of the samples, and a share near 0.3 says nearly a third of the recording held bursts beyond 30 standard deviations of its own clean part.
It is in `extensions.nemar.ica` (`asr_burst_fraction`, and `asr_bursts`: `{"fraction", "n_samples", "n_repaired", "threshold_uv", "spans": [[start, stop], ...]}`), in the record's `summaryMetrics` (`asrBurstFraction`), in the recordings table (`asr_burst_fraction`), in the ASR step's metrics (`burstFraction`, `nBurstSpans`), and in the dataset record as a distribution over the recordings (edges 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1); the spans, as sample indices of the samples the floor read, stop exclusive, are rows of the floor's `_badsegments.tsv` and `_samplemask.tsv`, labeled `burst` with the reason `asr_repaired`: flagged, not removed.
A sample counts as repaired when the sum over the channels of the absolute change ASR made is at least 1e-8 µV: eegprep's own rule for a changed sample, the one its `clean_artifacts` applies when it cuts bursts (`BurstRejection`), here only counted (`qc.asr_repaired`: clean_asr returns no mask of what it repaired); the test checks it against `clean_artifacts` on the same repair.
ASR changes the last few tenths of a second of a recording at its edge, so a span at the very end is common.
`channels` are the decomposition's channels, the columns of `_unmixing.tsv`, in the recording's order, which on the Zarr input is store row order.
`channel_types` is every row of the loaded recording as `[label, type]`, the type as the loader gave it for that row (null for an untyped row), and `channel_types_sha256` its digest, which the `ica` step's parameters carry under `rules`, so a correction of a type changes the plan hash.
The digest is the SHA-256, as 64 lowercase hexadecimal digits, of the UTF-8 bytes of `{"channel_types": [[label, type], ...]}` in the canonical form of RFC 8785, the JSON Canonicalization Scheme (JCS), which is the form of neuroschema's `nemar.view-digest.v1`: no whitespace, member names sorted by their UTF-16 code units, a label written as itself whatever its characters (only `\"`, `\\` and the characters below U+0020 are escaped), and no final newline, so a browser recomputes it from the record with `JSON.stringify` and SHA-256.
`common.determinism.jcs` writes that form for strings, arrays, objects, literals and integers, and three of neuroschema's vectors pin it (`tests/recipes/test_jcs.py`).
The floor's signal channels are chosen row by row: a row typed `EEG` or untyped is a signal channel, a row of any other stated type is not, whatever the other rows state, so a known non-EEG row is never decomposed.
`store` is there on the Zarr input only: the store's source path, the channel group read and its content digest, the dataset record's `stores_content` row.
On the Zarr input the kept channels must be the store's rows they name, in store order, else the recording fails (`internal_error`, `serving_rows_mismatch`).

Both inputs add the browser's matrix, `_servingunmixing.tsv`: components by the kept channels,

    W_serving = (W - mean of each row of W) * f, column j times f[j]

where `W` is `_unmixing.tsv` (`icaweights` times `icasphere`, from microvolts) and `f[j]` the factor to microvolts from the unit column j takes; subtracting each row's mean is `W` times the average reference over the kept channels.
On the Zarr input the columns are the store's rows in store order and `f[j]` is the factor the read applied to column j's row (eegprep-lean's, from `reader_units`), the same for every column when the store states one unit.
On a dataset directory no store was read: the matrix takes microvolts (every `f[j]` is 1), its columns are matched to the serving copy's channels by label, the view converts the store's values to microvolts by the store's unit field and refuses a unit it does not know or a channel it cannot match, and it captions the activations "not checked against the decomposition input".
A viewer multiplies the store's physical values of those channels (`digital * scale + offset`) by it, with no step of its own, and gets `W` times the average-referenced values in microvolts, to rounding (`test_nemar_ica_serving_input.py` holds it to 1e-12 of each component's largest value).
Those activations approximate the decomposition's own: the fit's input was filtered and repaired by ASR, and the store's values are neither.
The view computes them over the whole recording and shades the spans ASR repaired: the `burst` rows of `_badsegments.tsv`, in seconds, never `_samplemask.tsv`, whose sample indices are the grid the floor read (the archive's on a dataset directory), not the serving copy the view draws.
The record says so in `extensions.nemar.ica.browser_transform`: `matrix` (its path), `applies_to`, `note` ("no preprocessing; activations approximate the decomposition input"), `match` (`store_row` or `label`), `rows` (the store row of each column; null on a dataset directory), `columns`, `unit` (the unit the kept channels' store rows state, or `uV` on a dataset directory; null when those rows state different units or none, so that each column takes its own row's values), `caption` (null, or "not checked against the decomposition input") and `shaded` (`{"label": "burst", "files": ["..._badsegments.tsv"]}`, with `files` null exactly when no `_badsegments.tsv` was written: the window step was skipped and ASR repaired nothing).
`browser_transform` is null, and `browser_transform_reason` says why, when there is no browser matrix: on a dataset directory, labels that cannot head columns (two of one name, or text a header may not hold, which the matrices replace with `Ch001` and so on) cannot be matched by label, so no `_servingunmixing.tsv` is written and the reason is `labels_unusable`; otherwise `browser_transform_reason` is null.
`_channels.tsv` is always written.

### Compared with legacy NEMAR

Legacy NEMAR's EEGLAB pipeline (`eeg_nemar_preprocess.m` of sccn/NEMAR-pipeline, the same on its `main`, `hbn`, `airflow` and `custom-dataset` branches) against this recipe:

| Step | Legacy NEMAR | nemar-ica |
|---|---|---|
| Channels | removes the non-EEG types, keeps `EEG` | keeps `EEG` and untyped, row by row; on the Zarr input the type is the store's own text, and a row that holds no voltage is left out ("Units" above) |
| Offset | `pop_rmbase` | none (the drift filter removes it) |
| High-pass | `pop_eegfiltnew(locutoff=0.5)` | the floor's `clean_drifts`, a 0.25 to 0.75 Hz transition (`1.0.0-b2` made legacy's call) |
| Line noise | none removed (`LineNoiseCriterion=4` flags channels) | the floor's Zapline-plus (sccn/eegprep#1061) at the dataset's mains, where a line stands there (until `1.0.0-b4` detected between 47 and 63 Hz); `1.0.0-b2` and the floor before `1.0.0-b3` used a band-stop at 50 or 60 Hz when its excess was at least 10 dB |
| Flat channels | `FlatlineCriterion=4` s | `max_flatline_duration=5` s |
| Bad channels | `ChannelCriterion=0.85`, `LineNoiseCriterion=4`, `ChannelCriterionMaxBadTime` at its default 0.5 | the floor's RANSAC, `corr_threshold=0.8`, `noise_threshold=4`, `max_broken_time=0.4` (or the no-locations criterion, `max_broken_time=0.5`; `1.0.0-b2` used 0.85 and 0.5) |
| ASR | `BurstCriterion=20`, `BurstRejection='on'` (the samples ASR would repair are removed), reference tolerances `[-Inf 5.5]` | `cutoff=30` (the owner's), repair, nothing removed, the share repaired recorded (`asrBurstFraction`), reference tolerances `(-3.5, 5.5)` (`clean_asr`'s default) |
| Bad windows | `WindowCriterion=0.25`, tolerances `[-Inf 7]`, removed | measured (`max_bad_channels=0.2`, `zthresholds=(-3.5, 5)`), not removed |
| Reference | none on `main` (an `avg_ref` step on the `plugin` branch) | average |
| Decomposition | extended `runica`, `lrate=1e-5`, `maxsteps=2000`, its weight-change stop (1e-6; 1e-7 above 32 channels) (the AMICA branch is never reached: `K = 4`) | pAMICA, at most 4000 iterations, AMICA's convergence stops on and its rejection off, rank `N_good - 1` |
| Classification | ICLabel, `pop_icflag` marks muscle and eye at 0.9 or more | ICLabel, nothing flagged |

The drift step and the bad-channel values are the floor's since `1.0.0-b3` (the owner's option A, 2026-12-01: one floor, which nemar-ica adopts as it is); the cutoff of 30 with the repair measured and not cut, AMICA's rejection off and its stops at up to 4000 iterations are the owner's (2026-11-23); the remaining differences (the offset removal, the flatline duration, the windows and bursts legacy cut, ASR's reference tolerances, ICLabel's flags) are proposals for the owner, not defaults this page changes.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--ica-engine pamica\|amica15` | `pamica` | pAMICA's torch engine, or the native binary `/opt/amica/amica15` of the image (the CPU fallback; nothing seeds it, so it starts from the clock) |
| `--ica-device auto\|cuda\|cpu` | `auto` | the device; `amica15` takes only `cpu`, and any other pair is exit 2 |
| `--ica-threads N` | 1 | threads for the whole run, recorded in the job's runner file; one is the reproducible setting |
| `--ica-max-iter N` | 4000 | the most iterations, recorded (AMICA's own stops may end the fit earlier), so that a short test product says so |
| `--ica-parallel auto\|N` | `auto` | recordings decomposed at once, recorded ("Recordings at once" below): `auto` is the width rule on the GPU and one on the CPU; a number from 1 to 8 is taken as asked, on the CPU too, for manual and test runs; either is at most the number of recordings the run will run; both inputs |
| `--time-budget-s N` | none | as for every recipe |
| `--floor-decisions FILE` | none | both inputs: the stored `nemar-floor` product's `desc-nemarfloor_decisions.json` (or that product's directory, whose recordings table is then held to it too): the floor is replayed from it in place of being run, with the same result ("Starting from the stored floor" below); read once while the arguments are parsed and held to the run before anything is created |
| `--serving-index FILE` | none | on a dataset directory only: the serving copy's `index.json`, from which the views of the serving copy take each recording's channel group ("The views" below), used only when it was built from the run's own `--source-commit`, or from the commit `--serving-index-commit` attests; read once while the arguments are parsed; a file it cannot use as a serving index (not strict JSON, not the shape the Zarr input reads, over the cap, or unreadable) never ends the run, and both views of the serving copy are skipped with `serving_index_unusable` (nemar-cli ADR 0141 as amended); `--input zarr` refuses the option (exit 2) |
| `--serving-index-commit SHA` | none | on a dataset directory only, with `--serving-index` and `--source-commit`: the commit the serving index was built from, when it is not `--source-commit`, the commit of the version's tag; the caller attests that every file the serving copy was built from is the same at both ("The attested commit of the serving index" below); 40 lower-case hexadecimal digits, never `--source-commit` itself; recorded, never checked here |
| `--serving-index-delta-path PATH` | none | repeatable, at most 32 values (counted as given, before a path given twice is kept once), with `--serving-index-commit` only: a path changed between `--source-commit` and `--serving-index-commit` and admitted by the same delta rule as `--commit-delta-path` ([below](#the-attested-commit-of-the-serving-index)); none when the commits change no file |

The registry's invocation is `pamica`, up to 4000 iterations, one thread, device `auto`, width `auto`; the options that change values (engine, iterations, threads) are for manual and test runs.
A dispatch that passes one must first make it change the derivative key.
`--serving-index` changes the product too (the views of the serving copy are declared or skipped, and the record names the index), and the index must describe the data the run read: a row is used only when the index's `source_commit` is exactly the run's `--source-commit` (the lead's ruling), or exactly the commit the caller attests with `--serving-index-commit` (below), so a run without `--source-commit`, or given an index built from another commit (a later conversion, or a commit after the tag that nobody attested), declares neither view of the serving copy and lists both with `serving_index_stale`.
The derivative key is nemar-cli's: a recipe that reads the serving index on the archive input is keyed under `nemar.derivative-key.v2` (nemar-cli ADR 0140), whose ninth line, `serving_index`, is `none` for a run given no index and `sha256:` with the digest of the index file for a run given one; an attested run is keyed by the tag's commit, `git:T`, and the digest of the staged index (nemar-cli ADR 0144); a dispatch passes the option with `--source-commit`.
The attestation is not an input of the key, because it adds nothing the key does not already fix: S is in the index's bytes (its `source_commit`), so in the digest, and the delta paths are what GitHub's compare of `T...S` lists, a fixed function of the two commits, so two runs with the same T and the same index digest were handed the same attestation.

### Starting from the stored floor

Given `--floor-decisions`, nemar-ica starts from the stored `nemar-floor` product (card P2 of nemarOrg/nemar-process#137) and does not run the floor's searches: `floor_source.py` reads the file once (`decisions.loads_dataset`, or `read_product` for a product directory) and holds it to the run before anything is created.
A refusal ends the run with exit 2 and one line, `run_refused: <word>`, on standard error, and nothing is written, not even `--out`:

| Word | When |
|---|---|
| `floor_decisions_unusable` | the file is missing, unreadable, not its canonical bytes, or does not hold to itself (a document whose content was changed after it was read included); with a directory, the recordings table beside it is not the one the file names |
| `floor_version_refused` | its recipe is not `nemar-floor` at a version nemar-ica replays (`steps.FLOOR_VERSIONS_ACCEPTED`, exactly `1.0.0-b5`, `1.0.0-b6`, `1.0.0-b7` and `1.0.0-b8`: a floor stored at `1.0.0-b3` or `1.0.0-b4` decided differently and is not replayed) |
| `floor_engine_differs` | its engine (`eegprep` and its version text with the commit) is neither the run's nor one `floor_source.FLOOR_ENGINE_EQUIVALENTS` declares equivalent to the run's (exact strings; today `eegprep@0.5.0+172b4d48...` under `eegprep@0.6.0+67ee52f3...`, the images' pin, and under `eegprep@0.5.0+4e983083...`, the pin before it; a floor made under `4e983083` is not declared under `67ee52f3`), [ADR 0002](decisions/0002-floor-from-an-equivalent-eegprep-engine.md) |
| `floor_dataset_differs` | its dataset id, version or source commit is not the run's (`--dataset-id`, `--dataset-version`, `--source-commit`, compared exactly, null included) |
| `floor_input_differs` | the floor read another input (`bids` or `zarr`) than the run reads |

Each recording then takes its own document from the file (by its path, the floor's row's) and the floor is replayed on it (`nemar_floor/replay.py`, above): the same step functions as the floor's own run, given the floor's decisions.
On the Zarr input, floors stored at `1.0.0-b5` and `1.0.0-b6` recorded the fixed `max_bytes` read limit in their load step.
Replay uses that stored parameter when comparing and hashing the plan, and the current job's load bound governs the read.
Every other load parameter and replayed step must still match.
For a Zarr floor from b6 onward, ICA reads the same ancillary objects as the floor and checks the stored signal export's plan and its inclusion in the floor's full hash.
ICA replays the preprocessing steps without rewriting the signal file.
A floor from a declared-equivalent engine is replayed the same way, under the run's engine: the equivalence lifts the run's refusal only, and the replay stays the guard of every recording ([ADR 0002](decisions/0002-floor-from-an-equivalent-eegprep-engine.md)).
A recording the floor failed or skipped ends as the floor's row says, with the floor's status, code, step and detail, and writes nothing.
Any other refusal ends the recording `failed` with the code `floor_refused` at the step `floor_decisions`, and nothing of it is written:

| Detail | When |
|---|---|
| `recording_absent` | the file has no document for the recording (the floor did not discover it) |
| `input_mismatch` | the files read here are not the ones the floor read (their content digests, the record's `inputs`) |
| `record_mismatch` | the document does not hold to itself (`DecisionsError`); a file read from disk is held to itself whole first (`floor_decisions_unusable`), so this is reached only by a document handed to the recipe directly, and is kept as the mapping of `DecisionsError` |
| `replay_mismatch` | the replay found the recording disagrees with the decisions (`ReplayMismatch`: a flat channel, the drift kernel, the Zapline-plus filters or whether they ran, the branch or a bad channel, the mask grid, a step, the plan hash or the line frequency) |

The step `floor_decisions` is a pre-check of nemar-ica's checkpoint map (`steps.PRE_CHECKS`, first among the `preprocess` steps, and not a step of the record), so nemar-cli's counting rules count such a recording passed at `import` and failed at `preprocess`, with the step kept.
Without the option the floor runs in the job with the same step functions and its own values, and the two give the same product: gate I2, held on the CPU by `tests/recipes/test_ica_from_floor.py` (the fixture cut to 8 channels and 60 seconds: the working copy, ASR's state, the decomposition and every file but the record are the same bytes, and the records differ only in the lineage below and the clock) and by `tests/e2e/test_nemar_ica_views_e2e.py` (the command on the whole fixture, a `nemar-floor` run, then `nemar-ica --floor-decisions`: every file is the same bytes but the four that state the lineage).
The record states where its floor came from, in `extensions.nemar.ica.floor` (not in `_ica.json`, which is the same file either way):

```json
{"source": "stored" | "in_job",
 "recipe": {"id": "nemar-floor", "version": "1.0.0-b8"},
 "file_sha256": "<the decisions file's bytes>" | null,
 "record_content_sha256": "<the floor record's content_sha256>" | null,
 "plan_hash": "sha256:...", "input_digest": "sha256:...", "image_digest": "sha256:..." | null}
```

`plan_hash` is the floor's plan hash for the recording, the record's `floor_plan_hash` either way; `input_digest` is the SHA-256 of the canonical JSON of the inputs the floor read (the record's `inputs`), the same either way; `image_digest` is the image the stored floor ran in (its file's `image_digest`), or the run's own when the floor ran in the job.
For `source: stored`, the recording's `floor` also includes the parent engine as `engine` with `package` and `version` from the decisions file.
The dataset record adds `floor`: for a stored floor its `source`, `recipe`, the file's `file_sha256` and `file_size`, `dataset`, `engine`, `image_digest`, `input`, `recordings_table` and `n_recordings`; for a floor run in the job its `source` and `recipe`.
Both records state the stored floor's engine under `floor` and the run's under `extensions.nemar.engine`.

### The attested commit of the serving index

NEMAR changes its own metadata without a new tag, so the serving copy of a version is often converted at a commit S a few commits after the version's tag commit T.
The owner's rulings of 2026-11-27 (nemar-cli ADR 0144) hold that such a copy is the copy of version T when the data and the events it was made from are the same as the tag's: NEMAR's later commits only make the dataset ready (its records, its workflows, its annex policy).
So the run is handed T as `--source-commit` (one digest per version, the version's own), and the caller adds `--serving-index-commit S` and one `--serving-index-delta-path` for each path changed between the two (a renamed file's old name included), after it checked with GitHub's compare of `T...S` that S is ahead of T, behind by no commit, and changes only paths admitted by the shared delta rule.

- **The invariant.** Every file the serving copy was built from, including the recordings, their events and their sidecars, is the same, byte for byte, at S as at T.
  The record names it (`invariant`: `same_files_as_tag`), and every other field and rule here follows from it.
- **The paths admitted.** The rule admits plain paths under `.nemar/`, `.github/` or `.datalad/` and a `.gitattributes` file at any depth.
  The dataset-root files it admits are `dataset_description.json`, `README`, `README.md`, `README.rst`, `README.txt`, `CHANGES`, `LICENSE` and `.bidsignore`.
  Paths are case-sensitive, UTF-8, at most 512 characters, and have no control character or empty, `.` or `..` segment.
  All other paths are refused, including recordings, sidecars, `participants.tsv`, events and channel tables, and nested copies of the root files.
  Commits that change no file name no path.
- **What the run cannot check, and the dispatcher must.** The run is handed paths, never the changes: a `.gitattributes` edit is admitted only when it cannot change the bytes a checkout gives any file, so the caller, which reads the compare's patch, refuses an edit that adds or changes `eol=crlf`, `working-tree-encoding`, `ident` or a `filter=` that is not git-annex's, and admits the annex attributes and the removal of a `text` or `eol=lf` line (NEMAR's own policy edit).
  The archive run makes no network requests, and the Zarr run reaches the serving pair's hosts and never reaches GitHub, so each checks the attestation's shape and records it as the caller's (`commit_check`: `attested_by_caller`).
- **What the run refuses.** A contradiction is the caller's own and a usage error, exit 2, before anything is created: `--serving-index-delta-path` without `--serving-index-commit`, `--serving-index-commit` without `--serving-index` or without `--source-commit`, a commit that is not 40 lower-case hexadecimal digits, the two commits equal (an index of the tag's own commit needs no attestation), a path outside the rule, or more than 32 values of `--serving-index-delta-path` (counted as given; a path given twice is then kept once).
  `--input zarr` and every other recipe refuse both options (exit 2).
- **The row.** With an attestation, a row is used only when the run's `--source-commit` is the attested tag commit and the index's `source_commit` is exactly S; an index of T itself (which the caller said it was not), of a third commit or of none is `serving_index_stale`, as is an attestation of another tag commit than the run's.
  An index the run cannot use is `serving_index_unusable` as before, and its record keeps the attestation.
- **The record.** The copy is kept as having the tag: it is the copy of version T, so `extensions.nemar.dataset.source_commit`, every identity field and `extensions.nemar.ica.serving_index.source_commit` (in the record and in `_ica.json`) say T, and S appears only as `attestation.index_commit` ("What the record says" below).
  An attested index of another dataset, or that names another commit than S, stands for nothing attested: its `dataset_id` and `source_commit` stay what it names (null for one it cannot use), which says why it gave no row.
- **One rule for the Zarr input and the serving index.** On 2026-12-16 the owner ruled that both attestations admit the signal-neutral paths listed above because the serving copy takes its signal and events from recordings and their sidecars.
  `nemar-ica --input zarr` and `nemar-floor --input zarr` take S as `--source-commit` and T as `--tag-commit`, with `--commit-equivalence metadata_only` and the changed paths as `--commit-delta-path`.
  Both recipe attestations use `zarr_input.delta_path`.
  The nemar-cli dispatcher must apply the same path rule and check the `.gitattributes` patch.

### The device

The CPU is the default path and a GPU a bonus: the lab workstations are shared and their GPU is often busy.
`auto` resolves for each recording, from the option, the runner's two variables and torch's view of the GPU, none of which a run changes, so every recording of a run takes the same device (the preflight resolves it once more, before anything is written, only to refuse an explicit `cuda` with no GPU):

- to the runner's decision when `NEMAR_DEVICE` is set (`cpu` or `cuda`; any other value is exit 2), with `NEMAR_DEVICE_REASON` as the reason (a word of lowercase letters, digits and `_`, such as `gpu_idle`, `gpu_busy`, `gpu_reserved`, `gpu_memory_short`; any other text is exit 2; none is `unspecified`);
- otherwise to `cuda` when torch sees a GPU (reason `gpu_present`), else to `cpu` (reason `no_gpu`);
- a GPU the runner named that the container cannot see becomes `cpu` with the reason `gpu_not_visible`.

`--ica-device cpu` and `--ica-device cuda` are taken as asked (reason `requested`).
A job never fails because a GPU is busy, and `auto` never exits for the lack of one.

A job on the GPU protects the people who share it, after the resolution as well:

- **The cap.** Before the job's first fit on the GPU, the recipe initializes CUDA and, when `NEMAR_GPU_MEMORY_MB` is set (the runner sets it with `cuda`; outside a runner only an operator does), limits torch's allocator in this process to `min(cap, the GPU's memory)` (`torch.cuda.set_per_process_memory_fraction(min(1, cap / total), 0)`): the allocator never reserves more, and an allocation beyond the limit is an out-of-memory error.
  The CUDA context and the memory the CUDA libraries take for themselves are outside the allocator and come on top of the limit, so the job's whole use of the GPU is the limit plus those; a runner that sets the cap should leave headroom above it for them.
  Without the variable the allocator may reserve the whole GPU. A value that is not a whole number of mebibytes (at least 1, at most seven digits) is exit 2, found by the preflight before anything is written.
- **Out of memory.** Under `auto`, a fit on the GPU that raises an exception whose chain of causes and contexts holds torch's `torch.cuda.OutOfMemoryError` (recognized by its class, never by its message) hands back the memory torch cached and fits the same recording again on the CPU with the same call, only `device` replaced (seed, threads, float64, `max_iter`, `block_size`, rank and every other argument as they were), and every later recording of the job runs on the CPU too.
  On the CPU with one thread, one seed gives identical files, so the refit's matrices, ASR state and components table are byte for byte those of a run of the same recording on the CPU in the same image; its record and `_ica.json` differ from that run's only in the device facts each resolution gives (`device_requested`, `device_reason`, `fallback`), the cap and the limit (`gpu_memory_cap_mb`, `gpu_allocator_limit_mb`), and the digests over them.
  With `--ica-threads` above 1 that equality is not stated (`bit_reproducible` is null there, as for every run with more than one thread).
  Any other exception fails the recording as before.
- **Contention.** Right after the job first initializes CUDA it reads how much of the GPU's memory is neither free nor reserved by torch's allocator in this process (`total - free - torch.cuda.memory_reserved(0)` from `torch.cuda.mem_get_info(0)`): what other processes hold, plus what this process holds outside its allocator (its CUDA context, and the CUDA libraries' own memory).
  Before each later fit on the GPU it reads the same quantity again; growth of more than 256 MiB (a constant, which the dataset record states as `gpu_contention_mib`) moves that recording and every later one of the job to the CPU.
  A fit already running is never interrupted.
  The growth is mostly other processes', but it can include the job's own: kernels and library workspaces CUDA loads on first use, after the first fit, count too; how large that part is on a GPU is not yet measured, so each `gpu_contended` move lists both readings, in whole bytes (`baseline_bytes`, `others_bytes`, which check against "more than 256 MiB" exactly) and in mebibytes to three decimals (`baseline_mib`, `others_mib`).

Both moves hand the memory torch cached back to the driver (`torch.cuda.empty_cache`, after a collection); the job's CUDA context stays until the job ends.
A move is for the rest of the job, and nothing returns a job to the GPU.
A recording moved by an earlier one, or moving itself, states the move's event as its `device_reason` (`cuda_oom` or `gpu_contended`) and `fallback` true, and the dataset record lists each move in `fallbacks` (the first 200), at the moment it is made, as its `event` and the recording's `path` (and, for `gpu_contended`, the two readings), so a move made in a recording that then fails is still listed.
The moves apply only under `auto`, by the recipe's device rule (the device changes only under `auto`, by its resolution and by these moves): an explicit `--ica-device cuda` is never answered with another device, so the cap applies, contention is not read, and a fit that runs out of the GPU's memory fails the recording (`out_of_memory`, detail `cuda`, however the error came wrapped).
None of this can be shown on a machine without a GPU; the tests cover the rule, the reading and the record shapes on the CPU, and the real out-of-memory error and the real contention are checked on a GPU by an operator.
`common/device.py` is the only module under `recipes/` that imports torch, and it never computes with it: it asks whether a GPU is usable, its name, its memory and the versions torch states, sets the allocator's limit, recognizes the out-of-memory error by its class and empties torch's cache.
The device never enters the engine stamp (the stamp gains `ica_engine`, `pamica-torch` or `amica15`, and nothing else), so a GPU run and a CPU run carry one engine stamp and match one registry tuple, and a job that ran some recordings on each carries one stamp too.
On the GPU and the CPU each recording is pAMICA's fit with the same seed and settings; whether the two devices agree on the same recording is measured on a GPU against a pre-registered matched correlation of 0.999, and nothing here claims it.

### Recordings at once

A job on the GPU decomposes up to K = 5 recordings at the same time, each in its own worker process, so that a dataset's job takes about `ceil(N / W)` recording times instead of N; one fit leaves most of a large GPU idle.
A width-1 run and a wider run on the same device give equal products.
On the CPU every array, state file, view, `_ica.json` and the recordings table are the same bytes, and only the records differ: in the run facts below, the clock, and the dataQuality document's digests of the records' bytes.
No record states a width (the job's runner file does), so each record's `record_content_sha256`, which leaves out the clock and the run id, and so the table, are the same bytes at every width.
The digest still leaves out `records.WIDTH_FACTS` (`parallel_width` and `gpu_allocator_limit_mb`) only so that records written before the runner file, which held them, keep their digests.
On the GPU the measurement showed equal iterations, stop reasons and log-likelihoods at five fits at once and at one, not equal bytes: arrays fitted on a GPU are not claimed byte-equal across widths.
On the CPU, and whenever the rule gives one, the run is the run of one recording at a time in the command's own process.

- **The rule.** `--ica-parallel auto` gives W = 1 unless the run's device is `cuda` (the resolution of "The device" above). On `cuda`, W is the largest w at most K with `w * (R + C) <= M + C`, where M is `NEMAR_GPU_MEMORY_MB` (or the GPU's memory less 1024 MiB when it is not set), C = 494 MiB is one fit's CUDA context and libraries outside its allocator, and `R = 1.25 * (R_TABLE[r] + 2 * r_b * max(0, n_max - 150000) * 8 bytes)`, rounded up to a whole mebibyte.
  `r_b = min(max_channels - 1, 64)` bounds every recording's rank (the largest channel count among the recordings the bound admits, read from the headers before any fit), `R_TABLE[r]` is one fit's allocator peak at 150,000 samples at the smallest measured rank at least `r_b` (rank 16: 606, 32: 1184, 48: 1762, 64: 2340 MiB), and `n_max` is the largest sample count among the recordings the bound admits: a recording longer than that adds about one copy of its data per extra sample.
  On the serving copy (`--input zarr`) the channels and samples are the ones the index lists for each store's EEG group.
  A recording whose size is not known keeps `auto` at one, and so does a GPU whose memory cannot be read; either way the width is at most the number of recordings the run will run, so a run of fewer recordings gives each fit the larger share and states the width it ran at.
  K, C and the table were measured on one GPU (float64, block 131072): five fits at once took the five recordings of the measurement in 646.1 s against 942.0 s one at a time, with identical results.
  For a dataset of 33 channels whose longest recording has 262,250 samples, R is 1549 MiB, and with the runner's cap of 11264 MiB on a 24 GiB GPU this rule gives 5; the memory of a 13,312 MiB job gives 4 ("The job's memory" below), so that job runs at W = 4.
  `--ica-parallel N` takes N as asked, on the CPU too.
- **The job's memory.** Under `auto` on `cuda` the width is the smallest of the GPU rule above, the number of recordings the run will run, and the fits the job's own memory holds, `floor((M_job - P) / H)`, in mebibytes (`nemar_ica/parallel.py`, `host_width`):

  ```text
  W = min(G, max(1, floor((M_job - P) / H)), N)
  H = ceil(1.25 * (1521 + 88 * c / 2^20)) + S
  P = 256 + S
  S = ceil(420 * b / (100 * 2^20))            0 without --floor-decisions
  ```

  G is the GPU rule's width, which never exceeds K, and N the recordings the run will run, at least one.
  `M_job` is the job's memory limit, read once by the command's own process from the kernel (`common/width.py`, `job_memory_mib`, as the floor reads it: "Recordings at once on the CPU" above), in whole mebibytes rounded down.
  The job reads its limit from its control group under Docker, Podman and Apptainer alike: the launcher hands `NEMAR_MEMORY_MB` to the container runtime as `--memory`, which becomes the `memory.max` of the container's group, so the bound follows the limit the kernel enforces and no variable carries it into the container.
  H is one worker's estimated peak on the host (`host_mib`), rounded up, for c, the most channel-samples (channels times samples) of any recording the input will load: the index's counts on the serving copy, the headers' on a dataset directory.
  The load bound `largest(M_job, b)` is the largest channel-sample count whose one fit satisfies `P + H <= M_job`.
  Above it a recording sizes neither width rule and fails at load with `out_of_memory`.
  88 bytes per channel-sample is the floor's own figure, because a worker reads the whole recording and runs the floor's steps on it (a test holds it at least the floor's); 1.25 is the margin of both rules.
  1521 MiB is the part of one worker that does not grow with the recording (the interpreter, eegprep, torch with its CUDA libraries, the labeling runtime), measured on a 24 GiB GPU workstation, 2026-12-05: the smallest whole value at which H, before rounding up, is at least 1.10 times the peak of every run measured there.
  Six peaks were measured, each the `memory.peak` of the job's control group, and H is above each by at least 10 percent.
  One fit at a time on recordings of 3,852,750, 8,654,250, 17,340,750, 38,092,800 and 77,040,000 channel-samples peaked at 2095, 2336, 2937, 4855 and 8272 MiB, against H of 2306, 2810, 3721, 5898 and 9984.
  A recording of 86,087,500 channel-samples that ended at `iclabel_locations`, before ASR and any fit, peaked at 9747 MiB against H of 10,933, so the peak of a large recording is its load and the floor's steps; the host model was calibrated below 86.1 million channel-samples.
  88 bytes stays the floor's figure, 110 MiB per 2^20 channel-samples under the margin, where the measured peaks ask for about 107.
  The bound counts every worker at one fit's whole peak on purpose: five fits at once on the example's five longest recordings peaked at 8503 MiB where the bound counts 14,306, and one measurement does not show how much of that difference is held once per job, so the bound stays additive.
  P is the command's own process (256 MiB, the floor's figure: it holds the table and the index and never imports torch).
  S is the stored floor each process holds, from the file's b bytes at 4.2 times its size ("For the next recipe" below), in whole-number arithmetic so that no boundary turns on a rounding of 4.2.
  Every rounding is toward fewer fits.
  For the dataset of the example above (33 channels by 262,250 samples, 8,654,250 channel-samples) H is 2810 MiB, so a job of 13,312 MiB holds four fits (`256 + 4 * 2810` = 11,496) and runs at W = 4, and five fits need 14,306 MiB (`256 + 5 * 2810`).
  For 64 channels by 262,250 samples H is 3662 MiB and the same job runs at W = 3.
  A 16 GiB job without a stored floor admits up to 135,616,623 channel-samples, and an 8 GiB job admits up to 57,526,309.
  A recording that just fits reduces auto width to one.
  An unknown memory limit, recording size or stored-floor size also keeps auto width at one.
  Admission treats an unreadable stored-floor size as zero, while the width rule treats it as unknown.
  A run with no admissible recordings stays at width one and writes their failure rows.
  `--ica-parallel N` sets the requested width up to the recording count, and the per-recording load bound still applies.
  On the CPU auto uses width one.
  The plan line remains `parallel width=4 requested=auto device=cuda gpu_width=5 memory_width=4 memory_mib=13312 worker_mib=2810`, with `unknown` for unavailable values.
  The bound does not model a fit moved to the CPU: a CUDA out-of-memory error refits one recording on the CPU while the other fits finish, and a job moved by contention fits on the host one at a time, which puts one fit's working arrays (at most R) on the host; the margin holds that at the example's sizes (the four fits without the margin, plus one R of 1549 MiB, are 10,795 MiB).
  If the estimate is ever wrong at width two or more, the kernel ends a worker, and its recording is `internal_error` with `WorkerExited` ("The workers" below).
- **The limit.** Each worker limits torch's allocator to `L = floor((M - (W - 1) * C) / W)` MiB, so the W fits' allocators and contexts stay within the job's cap (in the example above 2445 MiB at W = 4, the width of a 13,312 MiB job, and 1857 MiB at W = 5).
  The command's own process never initializes CUDA; it reads the GPU's memory, when no cap was passed, in a process of its own.
- **The workers.** Each worker pins its threads as a run does, quiets eegprep, fences the network and runs one recording at a time with its own frozen copy of the options, writing the recording's files into its private directory; the command's process keeps the checks of each recording (support, duplicate, and the time budget, unchanged in form, with each recording's time measured under sharing), hands recordings out in discovery order, and moves each recording's files into place itself, one at a time.
  The table's rows are written in discovery order: a row that ends before an earlier recording's is held until the earlier ones are written, so the dataset record, `aggregate` and `--resume` see what a width-1 run gives them.
  Workers stay in the command's process group, so the launcher's signal reaches them, and the command ends every worker however it ends (on Linux a worker also gets SIGTERM when the command's process ends).
  A worker that ends, or reports a failure, after it rebuilt the run's context fails the recording it was running (`internal_error`, detail `WorkerExited` or the class it reported) and is replaced, and the run goes on to its dataset record; a worker that does so before it was ready ends the run (exit 1, `internal_error: WorkerFailed <class>`).
  After each recording a worker hands back the GPU memory torch cached for the fit, so an idle worker holds only its CUDA context.
- **The events, per width.** A CUDA out-of-memory error in one fit refits that recording on the CPU with the same call, as above, and lowers the width by one for the rest of the run (the fits in flight finish; a worker's allocator limit is then the share at the new width); at width one a further one moves the job to the CPU as above.
  Contention is growth of the GPU memory outside a worker's allocator, since that worker first initialized CUDA, beyond `256 + (W - 1) * (L + C)` MiB, what the job's other fits may hold; growth beyond it is another process's, and moves the rest of the job to the CPU (the fits in flight finish their current fit; nothing preempts), where it continues one recording at a time.
  When an event lowers the width, or moves the job to the CPU, the command stops the idle workers beyond the new width at once (and a busy one when its recording ends), so no surplus worker keeps a context the shares no longer count.
  The dataset record lists the events in `fallbacks`, each with its `event` and `path`: the first 200 made (`tally.FALLBACKS_CAP`), the rest counted in `fallbacks_truncated`; the job's runner file states each listed event's width before and after it (`width_before`, `width_after`) and its readings, at the same position.
- **The run facts.** The dataset record's `ica_run.parallel` is `{requested, k, context_mib, r_bound, r_mib}`: what was asked (`auto` or N), K, C, and `r_b` and R (null when the run did not read the headers: `auto` on the CPU, or a size a header does not give); the width the run started at and L (`width` and `allocator_limit_mb`, null when the run does not split the GPU) are runner facts, which the job's runner file states at the same path.
  Under `auto` on `cuda` a recorded `ica_run.parallel.width` of 2 or more proves the job's memory limit was read, because a limit that is not known keeps the width at one.
  A recorded width of 1 where the GPU rule, the memory bound at the limit the job was granted and the number of recordings all give more means the limit was not read (it was unreadable in the container), so an operator can tell that silent fallback from the finished record.
  The job's runner file states, for each recording, `parallel_width`, the width the job ran at when the recording started; neither the record nor `_ica.json` holds it, so both are the same bytes at every width; `devices` is the sum of the workers' counts.
- **The serving copy's input.** `--input zarr` runs at width W too.
  The command's process opens the serving copy once (reads the index, checks it and the attestation, as a run of one recording at a time does) and hands each worker the verified index's bytes with their SHA-256, the attestation and the base; a worker builds its own source from them without reading the index again (it checks the SHA-256 and every check of the index once more), installs the network fence before its first read, and reads with at most `max(1, 8 // W)` requests in flight, so the run's total stays at 8.
  Each worker returns, for each recording, its store's bytes, hosts, content and locations digests and the reader's record of its positions; the command takes them into its own source, so the dataset record's input block (every byte and host, `input_digest` over the stores in path order) and the input stores file (`stores_content`, `stores_unread`, the codes of the unread stores) are a width-1 run's; a store whose worker ended before it reported takes the code of its row (`internal_error`).

The width on a real GPU is not shown by the tests, which run on the CPU, where `--ica-parallel N` is taken as asked: they show the equality of the products on a dataset directory and on the serving copy (the local stand-in for its hosts), the order of the table, the progress file, the rule and the limit at their boundaries, the memory bound at its boundaries with the job's limit read from real files laid out as the control groups are and the refusal by the command itself (`tests/recipes/test_ica_memory_width.py`, where the run's device is made `cuda` by answering only torch's view of the GPU), the events per width, the surplus workers stopped when the width falls, a worker killed mid-fit failing only its recording, and that a run ended by SIGTERM leaves no worker alive.

### Preflight (exit 8, nothing written)

- `--ica-device cuda` with no GPU visible: `engine_unavailable: no_gpu`;
- pamica or torch not importable: `no_pamica`;
- `--ica-engine amica15` with the binary missing, not executable, or with a SHA-256 other than the one the image wrote beside it (`/opt/amica/amica15.sha256`): `no_amica15`.

The same preflight then loads the recipe's pinned quality plugins ([plugins.md](plugins.md#in-nemar-ica)); a pin that cannot be loaded as declared is exit 1 with `plugin_unloadable: <plugin> <word>` (the loader's word, such as `pin_mismatch`), with nothing written either.
No other engine is ever substituted.
The device changes only under `auto`, by the rules above, and is always recorded.

### What is written

```text
sub-<id>/[ses-<id>/]eeg/<entities>_desc-nemarica_
  channels.tsv  badsegments.tsv  samplemask.tsv  filters.json  qc.json     the floor's files, under this label
  asr.json         ASR's state, canonical JSON
  servingunmixing.tsv  the browser's matrix (above)
  unmixing.tsv     icaweights times icasphere, components by channels
  weights.tsv      icaweights, components by principal components
  sphere.tsv       icasphere, principal components by channels
  mixing.tsv       icawinv, channels by components
  components.tsv   component, variance_pct, the seven ICLabel probabilities
  ica.json         what the run says (the record's `extensions.nemar.ica` block)
  chanlocs.tsv     the positions of the decomposition's channels: the layout of its views (below)
  icclasses.json   nemar-quality's view: components by ICLabel class (plugins.md)
  spectrum.tsv     nemar-spectrum's view: each good channel's spectrum (plugins.md)
  signalJourney.json
```

The floor's files are the decisions that define the good-channel set (`_channels.tsv`) and the floor's measurements, written as the floor writes them, though the record carries none of them inline (only the floor's own record is their canonical carrier); `_badsegments.tsv` and `_samplemask.tsv` are absent when the window step was skipped, and the record's `mask_grid` says what a sample index of the mask counts (the samples the floor read, before ASR and the decomposition).
Every matrix is `format(x, ".17g")` text under a header of labels, so float64 values read back exactly: channel labels (or `Ch001` and so on when the labels cannot head columns) and `IC001` and `PC001` for components and principal components.
The record's `outputs` entry of each matrix carries its `shape`, `dtype`, `rowLabels`, `columnLabels` and encoding, and the SHA-256 of the bytes on disk.
`_asr.json` is `json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)` plus one newline, so its digest is stable.
`variance_pct` is the percent of the data's variance each component accounts for on its own (eegprep's `eeg_pvaf`), and the probabilities are ICLabel's, to six decimals.
`LLt`, the per-frame log-likelihood the binary writes, is never stored.
The recordings table has the columns `path`, `datatype`, `status`, `code`, `step`, `detail`, `n_channels`, `n_good_channels`, `duration_s`, `srate_hz`, `plan_hash`, `engine`, `rank`, `frames`, `frames_per_squared_rank`, `iterations`, `stop_reason`, `did_converge`, `final_ll`, `device`, `device_reason`, `fallback`, `asr_burst_fraction`, `pct_good_channels`, `pct_good_samples`, `line_db_before`, `pct_brain_components`, `mir_nats`, `skipped_steps` and `record_content_sha256`.
The floor's three are its values for the recording (the floor's table has the same columns), and `pct_brain_components` and `mir_nats` are nemar-quality's `nemar-quality:percentBrainComponents` and `nemar-quality:mutualInformationReduction` in the recording's record, `n/a` when the plugin was skipped (and `mir_nats` when the MIR has none, its record entry saying why: `mir_refused` or `mir_bins_changed`, [plugins.md](plugins.md#the-first-two-plugins)): a recipe never reports a plugin's value as its own (ADR 0137 C6).
`skipped_steps` is the floor's column: the plan's skips as `<step>:<reason>` pairs, comma-joined (`n/a` for none), so a quality plugin skipped as `plugin_failed` is counted as skipped at `quality` by nemar-cli's rules while the recording succeeds.
`_icclasses.json` and `_spectrum.tsv` are the plugins' views, absent when the plugin was skipped (or, for the spectrum, when its layout is withheld); `_icclasses.json` belongs to the step `nemar-quality` and `_spectrum.tsv` to `nemar-spectrum`, the plugins' steps, which follow `iclabel` in the record.
The record's recipe metrics are the floor's and `icaRank`, `icaIterations` and `asrBurstFraction` ("Recipe metrics" above), each produced by `nemar-ica`; `icaFinalLogLikelihood` and `icaDidConverge` stay summary metrics only.

### What the record says

`extensions.nemar.ica` (and `_ica.json`, which is the same block under the recipe's name and version, less `floor`) holds the following, less every runner fact ("Runner facts" below: the GPU's name, the cap and the limit, the width and every thread count), which the job's runner file states at the same path:

- `engine` (`pamica-torch` or `amica15`), `start` (`pamica_seed`, or `amica15_clock` for the binary), `reorder`, `reference` (`average`), the versions of eegprep (with its commit, below), pamica, torch and onnxruntime (ICLabel's runtime);
- for pAMICA, a `pamica` block that is `EEG['etc']['pamica']` copied whole, every key under eegprep's name and value (version, torch, device, dtype, seed, `n_models`, `n_mix`, `max_iter`, `block_size`, `pcakeep`, `rank`, `backend`, `pipeline`, the mapped settings of the table above, `iterations`, `stop_reason`, `did_converge`, `final_ll`, `best_ll`, `best_iter`, since sccn/eegprep#674 the rejection's account, `rejection_passes`, `n_good_samples` and `n_rejected_samples`, and since sccn/eegprep#1139 `ll_history`, the log-likelihood of every iteration, 0-based like `best_iter`); `ll_history` is not copied to the top level, to the recordings table or to the dataset record; the top-level `seed`, `n_models`, `n_mix`, `max_iter`, `block_size`, `pcakeep`, `rank`, `iterations`, `stop_reason`, `did_converge` and the log-likelihoods are copies of it;
- for the binary, what eegprep reads of its output (`iterations`, `final_ll`, `best_ll`, `best_iter` from its log-likelihood file; `stop_reason` and `did_converge` are null, because nothing reads a stop reason from the binary) and the binary's SHA-256 under `amica15`;
- `bit_reproducible`: true for pAMICA on the CPU with one thread (pAMICA's promise, above); null for pAMICA on a GPU or with more than one thread (eegprep does not state it, and pAMICA's statement for CUDA float64 is unmeasured); false for the binary, which starts from the clock because the recipe writes it no `seed`. It stays public as a reproducibility statement, an accepted disclosure: it reveals at most that the thread pin was one ("Runner facts");
- `dtype` (`float64`) and `engine_input_dtype`: the binary reads the 32-bit data file eegprep writes for it, so it sees the data rounded to float32 (about 1e-7 relative), which the float32-stored EEGLAB sample of the informational comparison does not show;
- ASR's `maxmem_mb`, the digest of its state (of the `_asr.json` bytes), the cutoff, the window and step it applied and the channels it names;
- `decomposition_input`, `asr_burst_fraction`, `asr_bursts` and `browser_transform` ("The decomposition input and the browser weights" above);
- `data_sufficiency`: what the gate was judged on (`frames`, `rank`, `frames_per_squared_rank`, `min_frames_per_squared_rank`, `line_noise_skipped`; "Failures and skips" below);
- `warnings`: what the reader is warned of, a list of objects, empty when nothing (`line_noise_beyond_floor`, `source_notched`, `most_eeg_rows_without_unit`, `few_channels_judged` or `long_shared_flat`, "Failures and skips" below);
- `floor`: where the floor came from, the stored product or the job ("Starting from the stored floor" above); in the record only, never in `_ica.json`;
- `positions`: where the channels' positions came from, as the loader read them ("The views" below): `source` (`electrodes.tsv`, `embedded` or `none`), and the `coordinate_system` and `coordinate_units` the dataset stated for them, each null when it stated none;
- `serving_index`: on a dataset directory given `--serving-index`, the index it read: its `sha256` (of the file's bytes), the `dataset_id` it names, `source_commit`, the commit of the version the index stands for (the commit it names, except for an index of the run's dataset under an attestation it matches, where it is the tag's commit T and the index's own commit is `attestation.index_commit`), the recording's `row` (`path`, `group`, `rate`, `n_samples`) with `reason` null, or `row` null with the `reason` it gave none (`not_in_serving_index`, `serving_index_stale`, or `serving_index_unusable` for a file it could not use, whose `sha256` is then that of the bytes read, or null when none could be read, and whose `dataset_id` and `source_commit` are null), and `attestation`: null without `--serving-index-commit`, else `{tag_commit, index_commit, equivalence, delta_paths, invariant, commit_check}`, the tag's commit (the run's `--source-commit`), the commit the caller attests the index was built from, `metadata_only`, the paths changed between the two (sorted, each once, possibly none), `same_files_as_tag` and `attested_by_caller` ("The attested commit of the serving index" above); `serving_index` is null on a dataset directory given no index and on the serving copy (whose store is `decomposition_input.store`);
- the good-channel set and its count, ICLabel's version, the packaged network file eegprep says ran (`network`, `iclabel.onnx`), its SHA-256 (the threads its onnxruntime session runs with, `onnxruntime_threads`: `intra_op` and `inter_op`, each the session's count or `default`, outside the run's thread pin, are in the runner file), and the input profile (`archive` for a dataset directory, `serving` for the Zarr serving copy);
- the device facts: `device_requested`, `device` (the one that ran), `device_reason` (the resolution's reason, or `cuda_oom` or `gpu_contended` after a move), `fallback` (true exactly when `device_requested` is `auto` and the CPU ran), and in the runner file `gpu_memory_cap_mb` (the cap passed in `NEMAR_GPU_MEMORY_MB`, as the job read it when it first initialized CUDA; null when none was passed or the job never initialized CUDA), `gpu_allocator_limit_mb` (the most torch's allocator could reserve in the fit's process, `min(cap, the GPU's memory)` in whole mebibytes, the GPU's memory when no cap was passed; null when the job never initialized CUDA; the CUDA context and the libraries' own memory come on top of it), `gpu_name` (CUDA only), `threads` and `parallel_width` (the width the job ran at when the recording started, "Recordings at once" above; in a wider job `gpu_allocator_limit_mb` is the worker's share), then in the record `torch_version`, `torch_cuda` and `image_flavor` (from `/opt/nemar/flavor`, null outside an image); `bit_reproducible` follows the device that ran the recording, so a refit on the CPU with one thread states true.

The dataset record adds `floor` ("Starting from the stored floor" above), `devices` (the recordings that wrote a product, per device: a recording that failed is in no count, whatever device it started on), `fallbacks` (the first 200 device events, in the order made, the rest counted in `fallbacks_truncated` so that a dataset where thousands of recordings ran out of GPU memory keeps its record under its cap, each with its `event` and `path`, and in the runner file, at the same position, for `gpu_contended` the two readings `baseline_bytes` and `others_bytes` and the same in mebibytes, `baseline_mib` and `others_mib`, and the job's width before and after it, `width_before` and `width_after`; empty when none), `gpu_contention_mib` (256) and `ica_run` (engine, device asked for, iterations and `parallel`, the plan of the run's width; the threads in the runner file), because its steps hold only constants.
A merge of product directories (`aggregate`) ran no recording and states none of them; each row of its table still says its recording's device (carrying each input's `fallbacks` and `devices` into a merge is nemarOrg/nemar-process#72).
`devices` is counted when a recording's product is written, before the command checks its row and moves its files, so a recording that fails at either step is still counted (nemarOrg/nemar-process#71).

### The views

The record declares three quality views of its own (ADR 0137; neuroschema 0.6.0's `docs/views/presets.md`), each built by the views writer (`common/views.py`, `recipe_view`) over files of the product and named by their sizes and SHA-256 digests, in `extensions.nemar.views`, in this order, followed by the views of its quality plugins, nemar-quality's `icclasses` and nemar-spectrum's `spectrum` ([plugins.md](plugins.md#in-nemar-ica)):

| Key | Kind | What it names |
|---|---|---|
| `icmaps` | `nemar.ic-maps` | the data `values` (`_mixing.tsv`, one map per component column), `layout` (`_chanlocs.tsv`) and `components` (`_components.tsv`, each component's text row) |
| `icactivity` | `nemar.ic-activity` | the inputs `unmixing` (`_servingunmixing.tsv`), `signal` (the recording's store in the serving copy), `components` and, when the floor wrote it, `badsegments`; the transform `nemar.ic-activity.v1` with the record's `browser_transform` as its parameters; the parameters `display_filter` (`{"highpass_hz": 1, "order": 2}`), `max_window_s` (30) and the record's `decomposition_input` |
| `midsegment` | `nemar.signal-window` | the inputs `signal`, `channels` (`_channels.tsv`) and, when the floor wrote it, `badsegments`; the parameters `start_s`, `duration_s` (2) and `bad_segment_table` |

`_chanlocs.tsv` has the columns `name`, `sensor_type`, `theta_deg`, `radius`, `x`, `y` and `z`, one row per column of `_unmixing.tsv`, in its order and named by its header (so `Ch001` and so on when the labels cannot head columns), every number `.17g` and `n/a` for a channel without a position.
Its type is the channel's as the floor's `_channels.tsv` writes it, and its places are as eegprep holds them after the chain: EEGLAB's theta (degrees) and radius, and x, y and z in millimeters in the frame eegprep takes for EEGLAB's (+x toward the nose, +y left, +z up), converted on loading from the unit and frame the dataset stated.
On a dataset directory eegprep's BIDS import reads a frame by the orientation the BIDS coordinate-systems appendix gives it (sccn/eegprep#693): `CTF`, `4DBti` and `KitYokogawa` are anterior-left-superior like EEGLAB's own, the appendix's other named frames right-anterior-superior, and a frame eegprep's table does not list (`Other`, `ACPC`, a name BIDS does not define, a coordsystem that names none) is not read at all, so the recording has no position from its electrodes file (`source` is then `embedded` or `none`, and with `none` the block keeps the stated frame and nemar-ica ends it `iclabel_frame_unoriented`, "Locations" below); eegprep-lean, the serving copy's reader, already read frames by that appendix at its own pin, and refuses an unknown unit besides.
Before that fix eegprep read every frame but EEGLAB's as right-anterior-superior, turning positions in the three anterior-left-superior frames by 90 degrees (sccn/eegprep#692), and nemar-ica withheld them (nemarOrg/nemar-process#94); no published version wrote that word.
The source release `v0.1.1` published nemar-ica `1.0.0-b1` at eegprep `edf694c8`, before that fix, and every build until the re-pin of nemarOrg/nemar-process#101 classified with ICLabel on those turned scalp maps (the withholding of #94 never kept them from ICLabel).
Any such run of a dataset directory in those three frames, whose positions eegprep's BIDS import read from the electrodes file, is affected; a `.set` recording (read by `pop_loadset`) and a coordsystem whose `EEGCoordinateSystemDescription` is `EEGLAB` were not turned.
A re-run of the affected runs once compute opens is planned ([nemarOrg/nemar-process#103](https://github.com/nemarOrg/nemar-process/issues/103)).
A layout over the caps is withheld from the plugins with `cap_exceeded`, so nemar-spectrum's `spectrum`, drawn on it, is listed in `views_skipped` with that word too, never as `plugin_failed`: the plugin ran, and its spectrum, which passed every check, is not written.
A channel the recording does not type stays untyped (`n/a`), and a scalp map draws only rows typed EEG from measured positions, so a recording whose channels are all untyped shows `no_eeg_sensors` in place of its maps: the view says why, and nothing guesses a type.
The `layout` role reads `name`, `sensor_type`, `theta_deg` and `radius`, states `position_source` `measured` (the dataset's own positions, which NEMAR does not verify; no template is ever applied) and as its `coordinate_system` the BIDS name the dataset stated (its `_coordsystem.json`'s `EEGCoordinateSystem` on a dataset directory, the store's own on the serving copy), or `n/a` when it stated none; a layout carries no `cap_model` or `reference`, which neuroschema refuses on a layout.
The record's `extensions.nemar.ica.positions` says the same: the loader's location source and what the dataset stated.

The two views of the serving copy name its store: on the Zarr input the store the decomposition read, with its group and its `nemar.store-content.v1` digest (the dataset record's `stores_content` row); on a dataset directory the store and channel group the serving copy's own index lists for the recording, with no digest and the profile `archive`, matched by label and captioned "not checked against the decomposition input" (the lead's ruling of 2026-11-24 on open question 1).
A run of a dataset directory reads no store of the serving copy, so it takes that index as a file (`--serving-index`, `common/serving_index.py`): read once, at most 64 MiB, as strict JSON, checked by the Zarr input's own `validate_document`, and named by the SHA-256 of its bytes in the record (`serving_index`).
The recording's row is the store whose source path is the recording's path, in an index whose `dataset_id` is the run's `--dataset-id` and whose `source_commit` is exactly the run's `--source-commit` (or exactly the commit the caller attests, `--serving-index-commit`, for a run of the tag's commit: "The attested commit of the serving index" above), with exactly one EEG group: its name, rate and sample count; the row is used only with the index it was read from, as that index lists it (`ServingIndex.lists`).
The group is never made up from a naming rule (the converter names a group after its resampling, `eeg_250hz`, which nothing here pins): with no index both views are listed in `views_skipped` with `no_serving_index`; with an index of another dataset, or of none, or with no row for the recording (no store at that path or two, no EEG group or two), with `not_in_serving_index`; and with an index of the run's dataset built from another commit than the run's or the attested one, or a run or an index that names none, with `serving_index_stale`, because the serving copy it describes may not be the data the run read; and with a file the run could not use as an index, with `serving_index_unusable`. All four are words of nemar-process's own.
`icactivity` is listed in `views_skipped` with `labels_unusable` when the channel labels cannot head the matrix's columns, or with `no_shared_unit` (a word of nemar-process's own) when `browser_transform.unit` is null, because the view's transform names one unit and converts each store row to it by the row's own unit, which would apply the factors of such a matrix twice, and `midsegment` with `no_good_window` (a word of nemar-process's own, which dataQuality admits and a renderer shows as it is) when no two seconds of the recording lie inside the good-sample mask.

The signal window is the two seconds inside the good-sample mask nearest the recording's middle (`pipeline.midsegment`): the mask is the samples that no row of `_badsegments.tsv` covers (the floor's bad windows, its flat stretches and the spans ASR repaired), a window starting at sample `first` holds the samples `k` with `first / rate <= k / rate < first / rate + 2` (the times rule a renderer uses, never `ceil(2 * rate)`), and of the windows whose samples are all good the one with the least `|2 * first + 2 * rate - n|` is chosen, the earlier on a tie; `start_s` is `first / rate`.
The samples are the serving copy's, which a renderer draws: on the Zarr input those the floor read; on a dataset directory those of the row's grid (its rate and sample count; the converter may have resampled), where a sample is good when its time `k / rate` lies outside every span the floor's mask leaves out (`[start / rate, stop / rate)` on the floor's grid) and outside every row of `_badsegments.tsv` as written (`[onset, onset + duration)`, in its rounded seconds), so the window is good whichever a reader takes (`pipeline.grid_mask`, `outputs.serving_window`).

What the writer makes sure of before it declares each one, and the words it refuses with, are `common/views.py`'s (`check_ic_maps`, `check_ic_activity`, `check_floor_tables`), held to neuroschema's preset-check and activation vectors (`tests/recipes/test_nemar_ica_views.py`).
A view over the registry's caps (more than 1,024 channels, say, whose layout is read inside the maps' builder) is skipped with `cap_exceeded`; any other refusal is a fault of the recipe, and the recording fails (`internal_error`, the step `record`, the writer's word) with nothing written.

### Failures and skips

Enough data to decompose.
A recording is decomposed only when it has enough data for the decomposition's size (the owner's ruling of 2026-12-01, after Onton and Makeig): `K = frames / rank^2` at least 20 (`steps.MIN_FRAMES_PER_SQUARED_RANK`; 30 would be better), where `frames` is every sample of the recording (ASR repairs and cuts nothing, AMICA's rejection is off) and `rank` is the decomposition's, `min(N_good - 1, 64)`.
The check is `pipeline.eligibility` at the pre-check `ica_eligibility`, before ASR, so a refused recording costs nothing more; the constant is a rule of the `ica` step (`rules.min_frames_per_squared_rank`), so the plan hash moves with it.
A refused recording is skipped (`ica_ineligible`, `insufficient_data`), and its row holds `n_good_channels`, `rank`, `frames` and `frames_per_squared_rank`, the numbers the gate read (`errors.RecordingError.facts`, which the command writes into the columns the recipe's table has); a decomposed one states the same in its record (`extensions.nemar.ica.data_sufficiency`, and the `ica` step's `frames` and `framesPerSquaredRank`) and its row.
Recordings under the gate are meant to be pooled across a dataset later, by a design of their own (nemarOrg/nemar-process#145); nothing is pooled now, and the gate document below is what that design reads.
Whether the floor removed line noise is not a gate (the owner's rulings of 2026-12-02 and 2026-12-05): a recording that passes the rank and `K` gates is decomposed on the floor's data as it is, never with a notch filter, and its record says what the floor's line-noise step ended with (`extensions.nemar.ica.warnings`), read from the status word of that step (the floor's `line_step`; `pipeline.line_noise_warning`), on both the floor run in the job and the stored floor's replay.

| Floor status | Warning |
|---|---|
| `reduced`, `not_reduced`, `too_short`, `too_few_channels`, `mains_undetermined` | `line_noise_beyond_floor`: line noise may be left in the recording, beyond what the floor cleaned |
| `source_notched` | `source_notched`: the source filtered the mains out, and the recording is decomposed as it is, labeled |
| `cleaned`, `no_line`, `frequency_not_measurable` | none |

One more warning reads the store's units and not the line: `{"warning": "most_eeg_rows_without_unit", "n_left_out": <rows>, "n_eeg_or_untyped": <rows>}`, when the floor's rule `most-eeg-rows-without-unit` fired ("The Zarr input", Units).
Another counts channels: `{"warning": "few_channels_judged", "n_judged": <channels>, "n_flat": <channels>, "n_signal": <channels>}`, when the floor's bad-channel step judged half of the signal channels or fewer in a recording of at least 60 s ("The rules" above), whether the floor ran in the job or was stored before it had the rule `few-channels-judged`.
A third counts time: `{"warning": "long_shared_flat", "n_stretches": <stretches>, "seconds": <s>, "fraction": <0 to 1>}`, when the floor's rule `long-shared-flat` fired.

A warning is `{"warning": <word>, "floor_status": <the status word>, "line_hz": <50, 60 or null>, "line_basis": <the basis word>, "residual_excess_db": {"50": <dB>, "60": <dB>}, "peak_db": <dB or null>, "dip_db": <dB or null>}`: the dataset's mains and its basis, the excess the floor measured after its step (its `line_noise_measure` step's `afterDb`, which is its `beforeDb` when nothing changed), and the peak and dip statistics at the mains after the step (null when the step was skipped).
Under 8 s the floor skips its line-noise step (`too_short`), and such a recording can still pass the gate when its rank squared is under 0.4 times its rate (rank 9 at 250 Hz, 14 at 500, 19 at 1,000, 28 at 2,048).
`warnings` is an empty list on every other record.
The gate document and the dataset record count the warnings (below).
A recording the floor skipped as `frequency_not_measurable` (the excess has no value at the mains: under 112 Hz for 50 Hz, under 132 Hz for 60 Hz) is decomposed as before (the owner's ruling of 2026-12-01: at those rates the acquisition's anti-aliasing filter normally removes a line near or above Nyquist, and refusing them would drop whole low-rate archives), and its record says so: `data_sufficiency.line_noise_skipped` names the floor's reason (null when the floor removed the line).
On the fixtures: the EEG fixture (21 good channels, rank 20, 56,400 frames) has `K` 141, its cut to 8 channels and 60 s (7 good, rank 6, 12,000 frames) 333, and of the recordings gate I1 replays the 6 s one with a 50 Hz line (rank 7, 1,500 frames, `K` 30.6) passes the gate and is decomposed with the warning `line_noise_beyond_floor` (`too_short`).

#### A dataset the gate rules out: exit 17 and the gate document

A dataset whose every recording the gate ruled out cannot be helped by running it again, so it has an exit of its own, 17 (`ica_data_gated`; `nemar_ica/gate.py`).
Since nemarOrg/nemar-cli#2586 landed (`5e64cf6a`, with nemarOrg/nemar-cli#2704), nemar-cli lists it in nemar-ica's `terminalEntryExits`, so the job is recorded once and never retried.
The rule is `gate.outcome`, over the rows of the recordings table: no recording succeeded, and every recording not skipped for its format (`unsupported_format`) was gated, `ica_ineligible` with `insufficient_data` or `rank_too_low`.
Every other end is unchanged: one success is exit 0; a recording that failed, or was skipped for another reason, beside gated ones keeps exit 4, so a mix of gated and failed recordings stays a counted failure that is retried; a dataset whose recordings are all skipped for their format is exit 7; a time budget that left recordings out is exit 9, which outranks 17.
Recordings skipped for their format do not change a gated end: a dataset of gated recordings and unreadable formats is 17.
Exit 17 is not by itself a request to concatenate: only `insufficient_data` may be helped by concatenating floor-cleaned recordings (more frames raise `K`; they never raise a rank), so the gate document marks which recordings concatenation can help and whether the dataset is a candidate, and the concatenation step of nemarOrg/nemar-process#145 filters on `concatenation_candidate`.

`desc-nemarica_datagate.json` is the contract for that step.
nemar-ica writes it at the root of its product on every run, on both inputs (a dataset document, `Recipe.dataset_documents`, listed in the dataset record's `dataset_files`; `aggregate` rebuilds it from the merged product), canonical JSON with no clock, read from the recordings table's rows, the recordings' records and the stored floor, so the step acts on it without running anything again.
Its members, format word `nemar.ica-data-gate.v1`:

- `outcome`: `ica_data_gated`, or null when the run ended otherwise (the document then still lists any gated recordings);
- `concatenation_candidate`: true when the outcome is `ica_data_gated` and at least one gated recording is `insufficient_data`;
- `min_rank` (2), `min_frames_per_squared_rank` (20, the gate) and `ideal_frames_per_squared_rank` (30);
- `floor`: where the run's floor came from, as the dataset record states it (`extensions.nemar.floor`: `source` `stored` with the decisions file's SHA-256, size, recipe, dataset, engine, image and input, or `in_job` with the floor's recipe); a merge, which ran no recording, states the floor every input's dataset record states, and null when the inputs disagree or one states none;
- `counts`: the gated recordings by detail (`insufficient_data`, `rank_too_low`);
- `recordings`: one entry per gated recording, in the table's order: `path` (the recording's path, the key of its document in the floor's decisions file, `desc-nemarfloor_decisions.json`), `detail`, `concatenation_helps` (true for `insufficient_data` only), `n_good_channels`, `frames` (every sample of the recording after the floor, which annotates and cuts nothing), `rank`, `frames_per_squared_rank` (`K`, null for `rank_too_low`, which the gate refuses before it), `frames_needed` (the frames it lacks to reach `K` 20, `ceil(20 × rank²) − frames`; null where concatenation cannot help) and `floor`, the floor derivative it came from: with a stored floor `file_sha256` (of the decisions file, as the top-level `floor` and the record's `extensions.nemar.ica.floor` name it), `path`, the floor record's `record_content_sha256` and `plan_hash`; null when the floor ran in the job (no derivative was stored, and a plan needs one: a `nemar-floor` run of the dataset); in a merge, each recording's lineage as its input's gate document gave it when every input states the same floor, and null otherwise;
- `pooled`: the recordings concatenation can help taken together, or null when there are none: `recordings`, `frames` (their sum), `rank_min` and `rank_max`, the `K` the whole would reach at each (`frames_per_squared_rank_at_rank_min` and `_at_rank_max`; a concatenation that keeps the channels good in all has a common rank of at most `rank_min`), and whether each clears 20 (`clears_min_at_rank_min`, `clears_min_at_rank_max`);
- `warning_counts` and `warnings`: the warnings of the decomposed recordings' records (`line_noise_beyond_floor`, `source_notched`, `most_eeg_rows_without_unit`, `few_channels_judged` and `long_shared_flat`, above), counted by word, every word listed, and listed with each recording's path.

The dataset record says the same in brief, `extensions.nemar.data_gate`: `outcome`, `concatenation_candidate`, the count of each detail, `warnings` (the count of each warning) and `document`, the file's name, read back from the document once it is written, so the recordings' records are read once; the command's last line of standard output names the outcome as its `result`.
A decomposed recording's record that is missing, or holds no `extensions.nemar.ica.warnings` list, refuses the document (`GateRecordUnreadable`): the run or the merge exits 1 with `internal_error: DatasetDocumentRefused desc-nemarica_datagate.json record_missing` or `record_unreadable`, and writes no dataset record; an input of a merge whose gate document cannot be read when the floor would be carried (it is missing, is not JSON, has a `recordings` that is not a list, an entry without `path` or `floor`, a `path` that is not a string, or a `floor` that is neither null nor an object) is refused as unusable, by its number (exit 6, `input N's dataset documents cannot be merged (gate_document_unreadable)`), before `--out` is touched, like the refusals of an input's table, record or build.
What lasts: the job's results hold the gate document only for the results retention, because a job that exits 17 is a failed job whose outputs never become a derivative; the stored `nemar-floor` decisions file is the lasting source, from which the gate can be computed again (each recording's channel table gives `N_good`, `mask_grid.n_samples` the frames, the floor's skips the line-noise warning; the constants are nemar-ica's).
`tests/recipes/test_ica_gate_exit.py` runs the command on real short recordings, with the floor in the job and from a real `nemar-floor` decisions file, and on the mixes above, the warning included; `tests/recipes/test_ica_eligibility.py` decomposes a real 6 s recording whose line the floor left in, from the floor run here and from the stored floor, with the same warning.
The document, the record's `data_gate` and the exits are a change inside the then unpublished `nemar-ica` `1.0.0-b3` (before image 0.1.6), so no version moves; `Recipe.data_gate`, the hook the command reads the outcome from, changes no byte of a recipe that declares none (the floor's), so `COMMON_VERSION` stays.

| Status | Code | Detail | When |
|---|---|---|---|
| `failed` | `step_failed` | `asr_maxmem` (step `asr`) | ASR's memory budget would depend on the machine (above) |
| `failed` | `step_failed` | `asr_unstable` (step `asr`) | ASR's output holds a value that is not finite, or its largest absolute value exceeds 1000 times its input's (`ASR_GAIN_LIMIT`; below) |
| `failed` | `ica_degenerate` | `PamicaFitError` (step `ica`) | pAMICA stopped on a degenerate reason and set no field |
| `failed` | `step_failed` | `rank_collapsed` (step `ica`) | the fit came back with fewer components (rows of its weights) than the rank the recipe asked for, so the components' variance is never read (below) |
| `failed` | `out_of_memory` | `cuda` (step `ica`) | the fit ran out of the GPU's memory under an explicit `--ica-device cuda` (under `auto` it is fitted again on the CPU instead, above) |
| `skipped` | `ica_ineligible` | `rank_too_low` (step `ica_eligibility`) | fewer than two components could be fitted (`min(N_good - 1, 64) < 2`) |
| `skipped` | `ica_ineligible` | `insufficient_data` (step `ica_eligibility`) | too little data for the decomposition's size: `K = frames / rank^2` under 20 (below) |
| `failed` | `step_failed` | `iclabel_no_locations` (step `iclabel_locations`), found right after the floor and before ASR and the fit | fewer than two distinct channels have a location eegprep can map, so ICLabel could not draw a scalp map (below) |
| `failed` | `step_failed` | `iclabel_frame_unoriented` (step `iclabel_locations`), the same check | as above, because the coordsystem names a frame eegprep gives no orientation, so it applied none of the electrodes file's positions (below) |
| `failed` | `step_failed` | the exception's class (step `iclabel`) | ICLabel raised after the fit |
| `failed` | `internal_error` | `rms_scale_not_applied` (step `ica`) | after the fit, eegprep's scaling did not apply (its `option_scaleicarms` off, or a fit it returns as given): a fault of the environment, never of the data ("The components' scale" above) |
| `failed` | `internal_error` | `rms_scale_inexact` (step `ica`) | eegprep scaled the fit and a mixing column still misses an RMS of 1 by more than 1e-9: it recomputes the mixing as the pseudo-inverse of the scaled unmixing, so an unmixing too badly conditioned for it, or an engine's mixing that is not that pseudo-inverse, leaves the scale off ("The components' scale" above) |
| `failed` | `internal_error` | `serving_rows_mismatch` (step `reref`) | on the Zarr input, the kept channels are not the store's rows they name: a fault of the recipe, never of the data |
| `failed` | `floor_refused` | `recording_absent`, `input_mismatch`, `record_mismatch` or `replay_mismatch` (step `floor_decisions`) | given `--floor-decisions`, the recording's stored decisions cannot be used ("Starting from the stored floor" above) |
| the floor's | the floor's | the floor's | given `--floor-decisions`, a recording the floor failed or skipped ends as the floor's row says |

`asr_unstable`'s limit is derived from a measured quantity, not measured itself: on 240 recordings of a public dataset with eegprep 0.5.0, the 2-norm of ASR's reconstruction matrix `R` was at most 16.5 on the 232 sound ones and about 1e13 on the 8 others, where an update inverted a singular value that is zero in exact arithmetic. The check compares peaks instead, and an output sample is `R` times an input sample, so the ratio of the output's largest absolute value to the input's is at most `||R|| * sqrt(C)` for `C` channels: about 86 at those recordings' 27 channels and about 528 at the cap of 1,024, which leaves sound data about one order of magnitude under 1000 at the cap. The ratio of peaks itself was not measured on the 240 recordings; on the failing recording that was traced it was about 4e11 (output up to 2.5e15 uV against an input peak of 5882 uV).
`rank_collapsed` is what such an output did next on those 8 recordings: its burst left the decomposition input a numerical rank of 1 or 2, pAMICA kept that many components (correct for its input), and reading the variance of the components up to the recipe's rank raised a bare `ValueError` from eegprep's `eeg_pvaf`; the check names it whatever caused the collapse.
`asr_maxmem`, `asr_unstable`, `ica_degenerate`, `rank_collapsed` and `floor_refused` are deterministic failures (a `floor_refused` recording is refused again under the same stored floor); the transient ones (`out_of_memory`, `internal_error`, `disk_error`, `time_budget`) name only transient failures.
A recording that fails writes nothing.
No minimum number of samples is enforced: a short recording is fitted, and `stop_reason` and the log-likelihoods say how the fit ended.

### The comparison with EEGLAB's AMICA is informational

At the full length (a pull request into `main`, the image tag and the dispatch) the image workflow runs pAMICA and the image's `amica15` binary on the repository's EEG fixture (one thread, CPU float64; pAMICA at the registry's invocation, the recipe's 4000 iterations with AMICA's stops, and the binary capped at 2000, a bound on the leg's time) and prints the line E1R (the informational reading of the comparison of the two engines, named for the equivalence check E1 it replaced as a gate): `E1R (informational) min=... median=... amari=... reference: min>=0.95 median>=0.99 amari<=0.05`: the Hungarian-matched absolute correlations of the sensor-space unmixing rows and the Amari distance.
Nothing asserts on those numbers and nothing here turns them into a claim.
The correlations and the Amari distance do not change with a component's scale; ICLabel's classes do, through its power spectral density feature, so the recipe hands ICLabel both engines' components at one scale, each mixing column at an RMS of 1, as EEGLAB's `eeg_checkset` does by default ("The components' scale" above): measured on 15 recordings of the public dataset nm000132 on 2026-12-06, the two engines' most probable classes differed on 25 of 162 matched components as returned (Brain 67 for pAMICA, 86 for `amica15`) and on 2 of 162 with both scaled (Brain 68 and 66).
The binary starts from the clock, so the comparison moves from run to run: on EEGLAB's 32-channel sample one head printed `min=0.9995 median=1.0000 amari=0.0218` and another `min=0.5262 median=0.9365 amari=1.6478`; two pAMICA seeds agree at a minimum of 0.526 and a median of 0.936 there with eegprep's defaults (the measurement of sccn/eegprep#617).
A run with another seed gives a different decomposition beyond the strongest components.
A pull request into any other branch runs the same module at a short length, every run 50 iterations, and prints no E1R line (the test is skipped with its reason); `docs/images.md` says what each length proves.
At both lengths the same job runs the binary twice for 50 iterations each on the same recording and requires the two weight files to differ, as the unseeded binary implies.
Neither length runs `nemar-ica` through `nemar-launch`: these runs are `apptainer exec` with the launcher's isolation flags, and the run through the real launcher in the image is the floor's.

### Locations

ICLabel needs a scalp map of each component, and eegprep's `topoplot` raises when no channel has a finite theta and radius.
On the Zarr input eegprep-lean fills each recording's channel locations from the positions its store declares (see the Zarr section of the floor above), so ICLabel maps the components of every recording with at least two distinct located channels.
A recording with fewer (a store that declares no positions, one whose unit or coordinate system eegprep-lean refuses, or a dataset directory whose channels have no locations) ends `step_failed` at the pre-check `iclabel_locations` (counted at `preprocess`) with the detail `iclabel_no_locations`, or `iclabel_frame_unoriented` for a dataset directory whose coordsystem names a frame eegprep's table does not list (`Other`, `ACPC`, a name BIDS does not define, or none named: eegprep applies none of its electrodes file's positions, sccn/eegprep#693, and nemar-ica guesses none, the owner's ruling of 2026-11-26, with placing such channels by name a follow-up, [nemarOrg/nemar-process#102](https://github.com/nemarOrg/nemar-process/issues/102); `positions.coordinate_system` keeps the stated frame); on the Zarr input the dataset record says why, in `reader_locations` under the store's path (the reader's `reason`, or null for a store that declares no positions), because the recording itself writes no record.
The precondition is eegprep's own rule, which the owner decided to keep: at least two distinct located channels pass (since sccn/eegprep#672 `topoplot` refuses a single one, or several at one place), and the floor's `locations-usable` guard (more than half of the channels and at least four, with rank 3) decides only its RANSAC branch and is not applied to ICLabel.
The recipe finds a recording with none right after the floor, before ASR and the fit, by calling `topoplot` on the working copy's channels as ICLabel calls it (one value per channel, so the rule is eegprep's own and cannot drift from it; the error is recognized by its class), and writes nothing for the recording: a fit of up to 4000 iterations is not run to be discarded.
ICLabel is neither skipped nor removed; the owner decided that a recording it cannot classify fails.
Declared positions only: no template is applied, so a store without positions fails at this step however its channels are named.

### What a change stands for

The derivative key names eegprep alone (the engine stamp's `<package>@<version>`), so the recipe's version is what tells two products apart.
A change of the pamica pin, of the CUDA flavor's torch (`2.12.1+cu129`) or of the `amica15` binary (`ada316d3...`) is a new `RECIPE_VERSION`; `tests/recipes/test_nemar_ica.py` fails when `uv.lock` or the Dockerfiles differ from the constants in `nemar_ica/steps.py`.
A move of eegprep's commit is not a new `RECIPE_VERSION`, of this recipe or of the floor: the engine string, and so the derivative key, carries the commit (`eegprep@<version>+<commit>`), which already tells the two products apart.
Such a move can still change what the recipe reports.
At the move to `develop` at `67ee52f3` ([upstream.md](upstream.md)), eegprep scales pAMICA's and AMICA's components itself (sccn/eegprep#1141) and the recipe stops scaling them ("The components' scale"): the matrices stay scaled once, `component_scale` gains `applied_by`, so the plan hash of `nemar-ica` moves, and `RECIPE_VERSION` stays `1.0.0-b6`, which no image has published ("For the next recipe"); the floor's plan, decisions and golden files do not move, and its engine string, like `nemar-ica`'s, becomes `eegprep@0.6.0+67ee52f3...` (eegprep's own version moved from `0.5.0` to `0.6.0` in that range).
At the move to the commit of sccn/eegprep#1139 ([upstream.md](upstream.md)), the `pamica` block gains `ll_history` through the whole copy alone, with no value of the fit changed; it re-keys every derivative of both recipes all the same, because the key carries the commit.
At the move to the commit of sccn/eegprep#832 ([upstream.md](upstream.md)), ICLabel's top class, and with it nemar-quality's share of brain components (`pct_brain_components`), may change for a recording whose first decomposed channel has no position (its theta or radius not one finite number), because `topoplot` now leaves such a channel out before it scales the head.
On the public dataset of 240 recordings behind `steps.ASR_GAIN_LIMIT`, every channel typed EEG in every recording has a position, so none of them is such a recording.

## Known limits

- An estimated unit trusts the store's channel types: every EEG or untyped row without a unit joins the one estimate, a respiration or a marker typed EEG among them.
  Beside EEG that states a voltage those rows are left out again ("Units" above), but an estimate that is refused for them refuses the recording (`units_unusable`), its stated EEG included (sccn/eegprep#1972).
- A unit the store states is believed: in nm000265, M1 and M2 state `uV` and hold values of the size of volts, and no rule corrects them.
- Every read of the Zarr input (nemar-floor's and nemar-ica's) types each row of `chanlocs` with the `channel_type` the store states for that row, in the store's own text (`zarr_input.apply_types`): a row that states no type stays untyped, and no row's type comes from another row, so an electrocardiogram the store types is never a signal channel, judged by the floor or decomposed.
  This changes the floor's decisions on a store with typed non-EEG rows: on the EEG fixture's own serving copy the electrocardiogram is no longer a signal channel, T5 is no longer flagged, and the good channels and samples rise from 86.4% and 46.3% to 90.5% and 49.4%, now the dataset directory's own channel set.
- A recording in which every channel has a flat portion outside the flat stretches channels share fails (`all_channels_flat`, step `flatline`).
  eegprep's `clean_flatlines` removes nothing in that case and says so only through a log warning (or, on the reduced copy, its diagnostics), so there is no mask to read and any figure for the recording would call every channel good.
  The floor listens to that warning for the length of the call (`common/capture.py`), because the command silences logging for the whole run.
  Since 1.0.0-b5 a pause common to all channels no longer fails the recording: it is flagged, and the channels are judged outside it ("The flat-line rule" above).
  The reproduction is a comment on sccn/eegprep#535.
- `nemar-ica` gives ASR and the decomposition the samples of the flat stretches too, and its data gate counts them as frames (`K`).
  ASR calibrates itself on them and the fit spends its source densities on them.
  On the fixture with its tail held constant in every channel (200 iterations of pAMICA on the CPU), the component maps agree with those of the same recording without the tail at a tail of 1 percent (the least matched correlation is 1.00) and nearly at 5 percent (0.87); at 10 percent 6 of 20 are under 0.9, and at 20 percent ASR changes every sample of the rest and no map matches.
  Such a recording fails with `rank_collapsed` or succeeds with a decomposition of no use: a tail of 30 percent succeeded.
  The change, to give both only the samples outside the stretches and count only those, is proposed in nemarOrg/nemar-process#222 and not made; until then the rule `long-shared-flat` does not name a recording whose stretches every channel shares.
- A recording in which the no-locations criterion flags every channel also fails (`all_channels_flagged`, step `bad_channels`).
  `clean_channels_nolocs` then removes nothing and returns its mask with every entry set, which the floor used to discard.
  Channels that share nothing with each other, such as independent noise, are all flagged.
- A kernel kill (exit 137, the kernel's out-of-memory killer) ends the run without a dataset record.
  The recordings table has the rows of the recordings that finished, and the directory `<out>/.partial/` can hold the files of the one that was running; nothing in it is a finished recording.
  The job's load bound uses a peak memory estimate to reduce the chance of a kernel kill.
- The location guard accepts a montage that is flat to a picometer, because its rank test uses NumPy's default tolerance.
  `clean_channels` then returns a degraded answer (the reproduction in [upstream.md](upstream.md) loses 2 of 19 channels it should keep).
  The recipe sets no threshold of its own: where a nearly flat montage stops being usable is for the upstream check to define (sccn/eegprep#539).

## Decisions the owner has not yet confirmed

The driver adopted the plan's recommendations pending the owner; each is reversible before `nemar-floor` is released, and each is a constant or a rule in the code.

| # | Decision as built |
|---|---|
| O1 | Flatline runs before the drift filter (the evidence above), against the design's order. |
| O2 | A `.set` goes to `pop_loadset`, which ignores BIDS `electrodes.tsv`, so a set with stripped locations but an `electrodes.tsv` takes the nolocs branch. `locationSource` is recorded per recording so the effect is visible. Revisit as 1.1.0 once sccn/eegprep#533 is fixed. |
| O3 | A run with failed recordings exits 0 with the counts in the record; exit 4 only when none succeeded and a recording not skipped for its format was among them, and exit 7 when none succeeded and every recording was skipped for its format (the owner's decision). |
| O4 | The 60 s minimum for the bad-channel and bad-window steps and the 4-channel minimum are constants in `nemar_floor/steps.py`; a change is a recipe version bump. |
| O5 | The line-noise statistic is the legacy mean over channels. A median over channels would be robust to one or two bad channels; consider it for 1.1.0 once the pilot shows how often it flips a decision. |
| O6 | The decisions on the fixture are pinned (`test_golden_decisions.py`), generated on the reference machine (macOS arm64); CI reproduced them on Linux x86-64, and a difference on another host is a finding to record. |
| O7 | The extra file `desc-nemarfloor_recordings.tsv` and the `--image-digest` argument change what Epic A's recipe dispatcher must pass and read. |
| O8 | The eegprep version is recorded, not enforced: `nemar-floor` does not refuse another version, and the fixture test and the pinned decisions are what notice a change. |

## For the next recipe

`nemar_process.common` is built so that adding `nemar-ica` changes nothing in the floor.
`io.discover` and `io.load` are the one discovery and loader, `Plan` grows by `add_step`, `add_skip` and `add_rule` and is hashed with the same function, `records.build_recording_record` takes the recipe's identity, plan, files and checksums (an output entry can also carry `shape`, `dtype`, `rowLabels`, `columnLabels` and `encoding`, for matrices), `naming.product_path` takes the recipe's label, and a recipe is one `Recipe` registered in `nemar_process.recipes.REGISTRY`, which gives it `run`, `aggregate`, the exit codes, the failure isolation and the incremental table.
`nemar_floor.process` returns a `FloorResult` that carries the working copy, the sample mask, the signal channels' names and both keep vectors (so a later recipe can record the good-channel set without recomputing it) and the plan so far; it writes nothing.
`COMMON_VERSION` in `common/__init__.py` is recorded under `extensions.nemar.engine.commonLayer`.
A change under `common/` that alters a byte of the floor fixture's pinned outputs is a `nemar-floor` version bump; one that does not bumps only this version's patch.
A bump is skipped when a change only adds fields to a record shape that no released (recipe, version, input) ever wrote, because no record of that shape exists to be told apart from the new one.
That was the case for the change that made the Zarr input a variant of the floor: the records of `nemar-floor` with the Zarr input were new (the Zarr input was a recipe of its own, `nemar-floor-zarr`, and no released `nemar-floor` 1.0.0 wrote one), and the records of the directory input were byte-identical to what they had been, so `COMMON_VERSION` and `RECIPE_VERSION` stayed `1.0.0` then.
The same reasoning applied to the image tag of a CUDA release image (the rule above is about added fields; that was a new tag value in a record no released image wrote for that flavor): the only new value is `<version>-cuda`, which only a record written in a CUDA release image can name, no tagged record exists (the one published image predates the build file and writes no tag), the Worker's stamps read only `extensions.nemar.recipe`, `.engine` and `.counts` and never the tag, and every record the CPU image writes, in a source run, a dev build and a release, was byte-identical to what it had been on the floor fixture (clock aside), so `COMMON_VERSION` and `RECIPE_VERSION` stayed `1.0.0` then.
The hooks below were added to the unreleased `1.0.0` that way, and the floor fixture's whole product tree (records and engine stamp included, clock aside) was compared before and after.
Before a layer's first release its version is a pre-release, `1.0.0-b<N>`: every recipe's `RECIPE_VERSION` and `COMMON_VERSION` carry the suffix, and the nemar-process package version (the release bot's) and the image tags (a release's version) never do.
N counts iterations.
It starts at 1, and it moves to N+1 with the first change, merged after a publication of a commit where that layer is `1.0.0-b<N>`, that the rules above would make a bump of a released layer, reading "released" as "published"; a later change before the next publication keeps N+1, and nothing else moves N.
A publication is a source release or an image publication.
The release bot tags the source commit with `vX.Y.Z` and pushes the matching `image-nemar-python-vX.Y.Z` tag to start image publication.
An image can also be published by a manual dispatch from `main` ([images.md](images.md)).
The first release is the owner's act that drops the suffix: its version is `1.0.0`, and the rules above apply as written from then on.
Versions are only ever compared for equality (the aggregate, the Worker's pipeline stamps and the derivative key), so N names an iteration and never orders one.
A move of N, and the first release, regenerate the golden decisions into the directory of the new version, and a move that changes no decision changes only `recipe.version` and `plan_hash` in `decisions.json`; at `1.0.0` the plan hash is `sha256:26dcc5c1926899bc01e149e4df0723ff42f70df0abf0a9ba6236fede4249dc03`, the fixture's plan hashed with the version 1.0.0, unless a decision changes. It was the fixture's hash from before the scheme until 1.0.0-b3, where Zapline-plus replaced the two band-stops (a new step and two fewer skips are a decision). It moved again in 1.0.0-b5 (it was `sha256:146b4f664d0b671be942123bec786de9f6ae6fd85a377c0c5ce3e0c02445bc1a` from 1.0.0-b3 to 1.0.0-b4), with the parameters of the line-noise step, the flat-line rule and the window step's call, and in 1.0.0-b8 (it was `sha256:eefbcdf6293109db8a7029ff597928f9b6fa259d7a80cf76e19be25a71511180`), with the rules on a flat stretch most channels share, on what is judged and measured outside flat stretches and on the channels judged.
Every layer became `1.0.0-b1` on 2026-11-16, when nothing had been released and no image had carried a pre-release version: the one image in the registry, `0.1.0-cpu`, is a demonstration build that wrote `nemar-floor` `1.0.0` records before the sample masks, the QC summary and the `mask_grid` existed.
`1.0.0-b1` names the floor with them, for both inputs (the patch bump first made for them is withdrawn), and its channel table and bad-segment table on the fixture are byte-identical to `1.0.0`'s.
The device module, the version helper and four rows of a table of `nemar-ica` are a change the bump is skipped for, and nothing moves N: `device.py` adds fields only to `nemar-ica`'s records, which no released recipe wrote, and the helper changes no byte any released (recipe, version, input) wrote, because no release image had written a record (the one image in the registry, `0.1.0-cpu`, is the demonstration build no version counts), so `COMMON_VERSION` and `nemar-floor` stayed at `1.0.0-b1`; the four rows are the entries of `PARAMETER_TYPES` in `common/plan.py` for `eegprep.clean_asr`, `eegprep.pop_reref`, `eegprep.pop_runica` and `eegprep.pop_iclabel`, added because `plan.typed` refuses a function that is not in the table and `common/recipe.py` has no hook with which a recipe could register one, and they change no byte any floor record holds; the floor fixture's product tree was compared on eegprep 0.5.0 from PyPI with these changes and found byte-identical to the base's, clocks aside, and after the pin moved the only bytes that differ are the eegprep version texts, the hashes derived from them and the clocks.
The `+<commit>` text is not confined to unreleased runs: a release image installs eegprep from the git commit `pyproject.toml` pins (`67ee52f3` since 2026-12-14, `4e983083` from 2026-12-07, `172b4d48` from 2026-12-02, `a38e07bd` from 2026-12-01, `4df5bbe8` from 2026-11-28, `871bc7f8` in image 0.1.2), not from an index, so the records it writes carry `eegprep@<version>+<that commit>` (`0.6.0` from `67ee52f3`, `0.5.0` before), and the bare version appears only where eegprep came from an index, such as the PyPI comparison above.
Every layer became `1.0.0-b2` on 2026-11-23, because the source release `v0.1.1` (2026-11-23) published every layer at `1.0.0-b1`: `nemar-ica` with its earlier preprocessing, decomposition and record, and the floor reading the Zarr input with every row untyped, so `1.0.0-b1` names those decisions and `1.0.0-b2` names the changes merged after it.
`nemar-floor` moved because its decisions on the Zarr input changed: a row the store types as another kind than EEG is no longer a signal channel (`nemar-floor --input zarr` above), which on the EEG fixture's serving copy leaves the electrocardiogram out and with it the flag on T5.
`nemar-ica` moved for its changes since: what the decomposition is given on the serving copy and its record (`decomposition_input`), the browser weights, the owner's preprocessing (the 0.5 Hz FIR high-pass, RANSAC's 0.85, ASR's cutoff of 30 with its repaired share `asrBurstFraction`, the conditional line-noise band-stop), AMICA's convergence stops at up to 4000 iterations with its sample rejection off, the row types and their RFC 8785 digest, and the cap on the job's GPU memory with the moves to the CPU (the device section above).
The common layer moved because it changed: among its changes, the typed rows and the level-0 counts of the Zarr read, the rule for a sample ASR repaired, the RFC 8785 canonical text, the checkpoints and the progress file, the metric plugin runner, the GPU memory cap's device fields, and `errors.is_cuda_out_of_memory`, which now follows an exception's chain.
On the dataset directory the floor decided nothing differently: its golden files moved to `tests/recipes/golden/nemar-floor-1.0.0-b2/`, where `channels.tsv` and `badsegments.tsv` are byte-identical and `decisions.json` differs in `recipe.version` and `plan_hash` alone.
Image 0.1.2 (both flavors, source release `v0.1.2`) publishes every layer at `1.0.0-b2` ("Published images" in [`images.md`](images.md#published-images)).
The cap on the job's GPU memory and the moves to the CPU add `gpu_memory_cap_mb` and `gpu_allocator_limit_mb` to `nemar-ica`'s recording records and `_ica.json`, and `fallbacks` and `gpu_contention_mib` to its dataset record; the one common change the floor shares is that `errors.is_cuda_out_of_memory` now follows an exception's chain, which changes only how a recording that ran out of GPU memory through a wrapping exception is classified, no byte the floor fixture writes: inside a step, `out_of_memory`/`cuda` in place of `step_failed`; outside one, in the command's `outcome_of`, `out_of_memory`/`cuda` in place of `internal_error` or `disk_error`.
That order is kept on purpose: `outcome_of` checks for the CUDA error before `OSError`, so an `OSError` raised from torch's out-of-memory error, or while handling it, is recorded as the out-of-memory error it came from, which is the cause a reader needs; both words name transient failures (the failures table of `nemar-ica`), so a retry treats the two alike.
A run of two recordings of the fixture cut to 8 channels and 60 seconds on the CPU, with and without these changes, wrote byte-identical matrices, states and tables of components, and its records differ only in those fields and in the digests and sizes taken over them (the `_ica.json` entry of `outputs`, each row's `record_content_sha256` and the table's digest), clocks aside.
The two checks `nemar-ica` makes on ASR's output and on the fit (`ASR_GAIN_LIMIT`, `asr_unstable`, `rank_collapsed`) are a change the bump is skipped for, and `RECIPE_VERSION` stays `1.0.0-b2`: like the reclassification of a wrapped CUDA out-of-memory error above, they change only how a recording that already failed and wrote nothing is classified (`step_failed` at `asr` with `asr_unstable`, or at `ica` with `rank_collapsed`, in place of `step_failed` at `ica` with `ValueError`), and a recording that passed before passes with every output unchanged, because the checks read the data and change none; the fixture cut to 8 channels and 60 seconds wrote a byte-identical product tree with and without them, clocks aside.
`nemar-floor` became `1.0.0-b3` with the dataset decisions file (card P1 of nemarOrg/nemar-process#137), because image 0.1.2 published it at `1.0.0-b2` and the file is a change of its product; no decision changed, so its golden files moved to `tests/recipes/golden/nemar-floor-1.0.0-b3/`, where `channels.tsv` and `badsegments.tsv` are byte-identical and `decisions.json` differs in `recipe.version` and `plan_hash` alone.
The hook it uses, `Recipe.dataset_documents` in `common/recipe.py`, is a change the common layer's bump is skipped for, and `COMMON_VERSION` stays `1.0.0-b2`: it added `dataset_files` only to the dataset record of `nemar-floor` `1.0.0-b3` at that time (nemar-ica's dataset record carries it too since its gate document, "A dataset the gate rules out" above), which no published image had written then (before image 0.1.6), and a recipe that declares no dataset document writes the same bytes as before.
The row words added with it (`recipe.STEP_RE` and `recipe.DETAIL_RE`, and `cli.row_for` writing `invalid_step` or `invalid_detail` in place of anything else) change no byte any released (recipe, version, input) wrote, because every step and detail a recipe and the command produce (step ids, plugin names, fixed words and class names) already match them.
`nemar-ica` became `1.0.0-b3` when it started from the floor as it is (card P2 of nemarOrg/nemar-process#137, the owner's option A of 2026-12-01): legacy NEMAR's three values were removed from its floor (the 0.5 Hz FIR high-pass in place of `clean_drifts`, RANSAC's 0.85 and 0.5 in place of 0.8 and 0.4), so its outputs change, and `floor_plan_hash` is now named with the floor's version, `nemar_ica.steps.FLOOR_VERSION` (`1.0.0-b3`, held equal to the floor's own `RECIPE_VERSION` by `tests/recipes/test_nemar_ica.py`), the plan hash of the floor's own product.
When that change landed, before Zapline-plus (below) replaced the band-stops, the fixture (`tests/fixtures/ica-views`, made again for `1.0.0-b3`) showed the following, which is history and no longer what the fixture holds (its figures at the head are in the Zapline-plus paragraphs below): the floor judged the same channels bad (O1 and T6); the drift filter is `clean_drifts` (a 1,005-tap kernel) in place of the order-1320 FIR; the window step found 40 bad windows in place of 32 and removed 28,536 of the 56,400 samples in place of 33,396 (49.4 percent good in place of 40.8); ASR repaired 59 spans in place of 67, a repaired share (`asrBurstFraction`) of 0.240 in place of 0.294; and no line-noise band-stop ran in either, because the 60 Hz excess (7.48 dB) is below the 10 dB threshold in both and the 50 Hz excess is near zero.
The decomposition and every file after it changed accordingly, but that fixture's decomposition runs five iterations of pAMICA and is not a scientific comparison of the two versions: it shows the shape of the files only.
The decomposition is validated again against `1.0.0-b2` on the canary (card S1) before it reaches production.
A stored floor is read once and shared by every recording of the run (`StoredFloor` is never copied with the run's options, and each recording takes a copy of its own document by one lookup), so its cost per recording does not grow with the dataset; it is held once per process, at a multiple of the file's text that falls as Zapline-plus's factors (base64 text, held as compact strings) take more of it: measured with `tracemalloc` over `floor_source.read`, 4.2 times held and 7.2 times at the peak while it is read for the fixture's file (82 KB and 141 KB against 19.5 KB), 2.1 and 5.1 times at 64 channels and 11 chunks (86 KB of text), 1.8 and 4.8 times at 128 channels and 11 chunks (159 KB), and 1.3 and 4.3 times at 256 channels and an hour, 30 chunks (725 KB); so a file at the 256 MiB cap is held in about 1.3 to 4.2 times its size per process, about 4.3 to 7.2 times at the peak while it is read, times about six processes (the job's process and K = 5 workers), and card S1 sizes `memoryMb` from that.
The stored floor (`--floor-decisions`), the code `floor_refused` (`errors.FLOOR_REFUSED`) and the refusal of a run with a fixed word (`recipe.RunRefused`, `run_refused: <word>`, exit 2) are a change the common layer's bump is skipped for, and `COMMON_VERSION` stays `1.0.0-b2`: only `nemar-ica` `1.0.0-b3`, then unpublished (before image 0.1.6), writes the code or takes the option, and the floor's records are byte-identical (`plan.recorded_highpass`, which only the removed FIR step called, is gone and changes no byte).
The floor's step functions shared by its run and its replay (`pipeline.py`) and the line frequency a replayed result carries (`FloorResult.line_hz`) change no byte the floor writes: its golden files and gate I1 are unchanged.
The floor's decisions file gained `image_digest` with this change, inside the then unpublished `nemar-floor` `1.0.0-b3` (before image 0.1.6), so the floor's version does not move.
The record became the canonical carrier of the floor's decisions (the owner's decision of 2026-12-01, "The record is canonical; the files and the bundle are projections" above) inside the same then unpublished `1.0.0-b3`, before any image published it, so no version moves: the blocks are added only to records of `nemar-floor` `1.0.0-b3` and `nemar-ica` `1.0.0-b3`, which no published image had written then (before image 0.1.6), and `COMMON_VERSION` stays `1.0.0-b2`, because `records.InlineTarget` and `records.inline_problems` change no byte of a record that carries no block.
No decision changed: the golden files are byte-identical, and rendering the files and the blocks from one structure changed no byte (the floor wrote `_filters.json` and `_qc.json` with `files.write_json`, which is `files.json_text` written, the text the block carries).
When it landed, that change also gave a band-stop's `_filters.json` entry and step measurements a `tapsSha256` (on the fixture no band-stop ran, so nothing there changed); Zapline-plus (below) removed the band-stops, so at the head no code writes `tapsSha256` and no record carries it.
nemar-cli's registry and progress vectors name the floor's version, so the progress and runner pins named nemar-cli commit `56700b87` on the branch of nemarOrg/nemar-cli#2586 (the b3 registry), which moves the floor and `nemar-ica` to `1.0.0-b3` there and has taken nemarOrg/nemar-cli#2594; #2586 merged into nemar-cli's `dev` after the image release, and both pins now name its landing commit `5e64cf6a` ([contracts.md](contracts.md)).
Zapline-plus replaced the two band-stops (nemarOrg/nemar-process#142, "The line-noise step: Zapline-plus" above) inside the same then unpublished `1.0.0-b3` of both recipes (before image 0.1.6), so no version moves.
It is a decision: one step `line_noise` in place of `line_noise_50` and `line_noise_60` (in `STEP_ORDER` and both checkpoint maps, so nemar-cli's maps change with it, in nemarOrg/nemar-cli#2594, merged into #2586's branch, which also amends nemar-cli's ADR 0137 on line noise; the progress and runner pins named a commit on #2586's branch, which holds it, until #2586 landed), `threshold_db` and `thresholdDb` gone with the threshold, and `_filters.json`'s `lineNoise.filters` replaced by `lineNoise.zapline`.
On the fixture Zapline-plus removes the 60 Hz line (7.48 dB to 0.84 dB, 60.01 Hz, four chunks), RANSAC then removes no channel where it removed O1 and T6, and the window step finds 40 bad windows removing 32,548 samples (42.3 percent good in place of 49.4); the golden files and the fixture plan's hash at `1.0.0` moved accordingly.
`nemar-ica`'s product on the fixture (`tests/fixtures/ica-views`, made again) decomposes 21 channels at rank 20 where it decomposed 19 at rank 18, ASR repaired 67 spans (a share of 0.275 in place of 0.240), and nemar-quality calls 55 percent of the components brain in place of 50; five iterations, so the shape of the files only.
eegprep moved to sccn/eegprep#1061 for it, first to the head of its branch and then to its `develop` merge commit, whose report gives each chunk's filter as two low-rank factors only, which the floor stores ([upstream.md](upstream.md)); the merge commit is a new engine string, and nemar-cli's registry engine (`RECIPE_ENGINE`) moves with the image pin (card C5).
Image 0.1.6 (both flavors, source release `v0.1.6`) publishes `nemar-floor` and `nemar-ica` at `1.0.0-b3`, with the common layer at `1.0.0-b2` ("Published images" in [`images.md`](images.md#published-images)).
`common/width.py` (the job's cores and memory read from its control groups, and the recording sizes `nemar-ica`'s width rule already read, moved there with the check that a sized file is a regular file inside the dataset directory whose header names only its own companions, `headers.vetted`), with `nemar-floor`'s `width` hook and `--floor-parallel`, is a change the common layer's patch bump and both recipes' bumps are skipped for, after that publication: it changes only how many recordings run at once, so `COMMON_VERSION` stays `1.0.0-b2` and both recipes stay `1.0.0-b3`.
`nemar-floor` writes the same bytes at any width, clocks aside (the width is stated on standard error only, "Recordings at once on the CPU" above).
`nemar-ica`'s stated plan (`ica_run.parallel`: the width, `r_bound` and `r_mib`), which it sizes through the same helper, and its GPU outputs can differ only for a GPU run on a dataset directory that holds a recording its loader refuses (one linked out of the directory, a pipe, a header that names another file): that recording now sizes nothing, so the run is at width one.
It is a refusal edge of the dataset-directory input only, never of the Zarr serving copy, and the owner's ruling of 2026-12-04 skips the bump for it.
The bound of `nemar-ica`'s width by the job's memory, with its refusal `job_memory_short` ("Recordings at once" under `nemar-ica`), moves no version by the same reasoning: `nemar-ica` and `nemar-floor` stay `1.0.0-b4` and `COMMON_VERSION` stays `1.0.0-b2`.
It changes no constant or pin `RECIPE_VERSION` stands for and no file of the common layer; no record gains or loses a field (`ica_run.parallel` keeps its seven keys), and no failure code or exit code is added.
The width is already a run fact that varies under one version, with the runner's GPU memory and the number of recordings: the dataset record states it, each recording's `record_content_sha256` leaves the width facts out, so the recordings table is the same bytes at every width, and nothing keyed reads `ica_run`.
The refusal writes nothing, as the stored floor's refusals do.
What can differ for the same input is a GPU run whose memory bound is tighter than its GPU bound: it states a lower `width` and a larger `allocator_limit_mb`, and its GPU arrays, which are not claimed byte-equal across widths, can differ as they do between two GPUs of different memory.
`nemar-floor` and `nemar-ica` became `1.0.0-b4` with the input digest of version 3 (nemarOrg/nemar-process#162, nemarOrg/nemar-cli#2861), because image 0.1.6 published both at `1.0.0-b3` and the change alters a value their Zarr dataset records state: `input_digest` is `nemar.input-digest.v3` in place of version 2, beside the new `input_digest_scheme`, `stores_unread_rows` and `read_unavailable`, and the per-store lists moved out of the dataset record into `desc-<label>_inputstores.json`, which the record names by `stores_file` (nemarOrg/nemar-process#163). The dataset records of both recipes also gained `plan_hashes_truncated`, and nemar-ica's `fallbacks_truncated`, with the caps on those lists, inside the same unpublished `1.0.0-b4`.
`nemar-ica` moves for its own Zarr record, and the floor it runs in the job is the floor's current version (`steps.FLOOR_VERSION`, `1.0.0-b4`).
It replays a stored floor of either `1.0.0-b3` or `1.0.0-b4` (`steps.FLOOR_VERSIONS_ACCEPTED`, an explicit set, matched exactly, which `tests/recipes/test_nemar_ica.py` holds to contain the floor's current version), because between the two the floor's steps, decisions, plan and decisions file are the same and only the Zarr dataset record's input block changed: the floor products already stored at `1.0.0-b3` (the first production batch) stay usable, and any other version is still `floor_version_refused`.
A record's `floor_plan_hash` is the floor's part of the plan hashed under the version of the floor it came from (the stored floor's own plan hash, or the hash at `FLOOR_VERSION` in the job); `tests/recipes/test_ica_from_floor.py` replays a floor written at `1.0.0-b3` by the floor's own code to the in-job decomposition.
No decision changed: the golden files moved to `tests/recipes/golden/nemar-floor-1.0.0-b4/`, where `channels.tsv` and `badsegments.tsv` are byte-identical and `decisions.json` differs in `recipe.version` and `plan_hash` alone, and the `nemar-ica` fixture (`tests/fixtures/ica-views`, made again) differs from the `1.0.0-b3` one in the version texts and the digests and sizes taken over them, clocks aside.
The retry of a transient read, `ZarrSource.settle` and the version 3 function are a change the common layer's bump is skipped for, and `COMMON_VERSION` stays `1.0.0-b2`: they add fields and a value only to the Zarr dataset records of `nemar-floor` and `nemar-ica` at `1.0.0-b4`, which no published image has written, and a retried read that succeeds reads the same bytes as a read that did not need one; the dataset-directory input writes the same bytes as before.
nemar-cli's registry and progress vectors name both versions, so the progress and runner pins name `5a93b1ae`, the merge commit of nemarOrg/nemar-cli#2866 (stacked on #2864) on nemar-cli's `dev` branch, which holds `1.0.0-b4` in both ([contracts.md](contracts.md)); the input digest's vectors are the same file there (`VECTORS_COMMIT` in `tests/recipes/test_store_content.py`, first published at `d80736f4` on #2864), and that pin names the same commit.
`nemar-floor` and `nemar-ica` became `1.0.0-b5` with the line-noise step at the dataset's mains, because image 0.1.9 published both at `1.0.0-b4` and the change alters what the floor decides and what its files state.
The floor's line-noise step cleans one frequency, the peak within 0.5 Hz of the dataset's mains, only where a line stands there, keeps a removal only in chunks with a detected peak, and undoes a round that does not lower the line by 1.0 dB ("The dataset's mains" and "The line-noise step: Zapline-plus" above); a stretch that is flat in every channel is flagged and no longer fails the recording ("The flat-line rule"); the window step's call is the pipeline's default (0.25 and (-inf, 7) in place of 0.2 and (-3.5, 5.0)); and `robustAmplitude` and the QC spectrum state the unit the input states in place of "as loaded".
The table gained `line_basis` and `line_step`, and `line_hz` and the two dB columns are the dataset's mains and the excess there; `_filters.json` holds the line-noise block, with every fitted round (kept or undone, the frequency given to the engine, its grid, its chunks and those with a detected peak) and the kept stages by round; the dataset record gained `mains` (with `unopened`) and `line_steps`.
The step ids did not change (`flatline`, `line_noise_measure`, `line_noise`, `bad_windows`), so the checkpoint maps keep their shape.
Every keyed output of the floor changes, so nothing of `1.0.0-b4` is reused: `nemar-ica` moves with it (it records the floor's steps in its own plan), runs the floor at `1.0.0-b5` in the job with the dataset's mains the run surveyed, and replays a stored floor of `1.0.0-b5` only (`steps.FLOOR_VERSIONS_ACCEPTED`); a floor stored at `1.0.0-b3` or `1.0.0-b4` is `floor_version_refused`.
Its warnings read the floor's status word: `line_noise_beyond_floor` under `reduced`, `not_reduced`, `too_short`, `too_few_channels` and `mains_undetermined`, and the new `source_notched`.
Before any image published it, `nemar-ica` `1.0.0-b5` also scales each component so its mixing column has an RMS of 1 before ICLabel and stores the scaled decomposition ("The components' scale" above), which changes its four matrices, ICLabel's probabilities and its plan hash, can change `pct_brain_components`, and changes nothing of the floor.
The golden files moved to `tests/recipes/golden/nemar-floor-1.0.0-b5/` and were regenerated: `channels.tsv` is byte-identical, `badsegments.tsv` holds 36 segments where it held 40 (the window step's call), and `decisions.json` also pins the line-noise step's decisions (the mains and its basis, the class, the status, the rounds, the chunks) and the all-channel flat stretches; the drift filter's decisions are unchanged.
The fixture's plan hash at `1.0.0` moved with the new parameters (above).
`COMMON_VERSION` stays `1.0.0-b2`: the hooks the command gained (`Recipe.prepare`, which the floor's survey uses and which may end a run before its first recording, `PrepareRefused` at exit 6, and `Recipe.table_extras`) change no byte of a recipe that declares neither, and the statistics and the unit in `common/qc.py` change only the files of `nemar-floor` and `nemar-ica`, whose versions move.
The row `component_scale` of `eegprep.pop_runica` in `PARAMETER_TYPES` (`common/plan.py`) moves no version either, as the four rows added at `1.0.0-b1` did not: `plan.typed` refuses a key the table does not type and `common/recipe.py` has no hook with which a recipe could type one, only the plan of `nemar-ica` `1.0.0-b5`, which no published image has written, holds the key, and the floor's plan, which calls no `pop_runica`, changes in no byte.
nemar-cli's registry and progress vectors name `1.0.0-b5` at `18a77e4a`, the merge commit with which nemarOrg/nemar-cli#2945 landed on nemar-cli's `dev` branch, so the progress and runner pins name that commit, with the copies byte for byte ([contracts.md](contracts.md)); until that merge they named `c4279f3f`, the head of that pull request's branch, with the same copies, and the copies here are never edited by hand. `VECTORS_COMMIT` names the same commit: the input digest's vectors did not change, and the file there is the same bytes as at `5a93b1ae`, which it named before.

`nemar-floor` and `nemar-ica` became `1.0.0-b6` with the runner facts and the floor's derived signal (nemar-cli ADR 0176), one move and one image for both, because image 0.1.10 published both at `1.0.0-b5` and both changes alter what their files state.
Every runner fact of a job (thread counts and pins, GPU facts, widths) moved out of the records and the engine stamp into the job's runner file (["Runner facts"](#runner-facts)), so `nemar-ica`'s plan no longer states its thread count and its plan hash moved; and the floor on the Zarr input writes each recording's cleaned EEG as one `.bzx` in a last step `signal` ("The cleaned EEG"), a step of its record that `STEP_ORDER` does not list.
The checkpoint map of the floor counts it at `quality`, after `qc`: `ZARR_STEPS` beside `STEP_ORDER` in `nemar_floor/steps.py` names it, and the archive input, whose steps are `STEP_ORDER`, and `nemar-ica`, whose map is the floor's `STEP_ORDER` then its own, are unchanged by it.
The floor decided nothing differently: the golden files moved to `tests/recipes/golden/nemar-floor-1.0.0-b6/`, where `channels.tsv` and `badsegments.tsv` are byte-identical and `decisions.json` differs in `recipe.version` and `plan_hash` alone, so `nemar-ica` replays a floor stored at `1.0.0-b5` as well as one at `1.0.0-b6` (`steps.FLOOR_VERSIONS_ACCEPTED`), and runs the floor at `1.0.0-b6` in the job.
`COMMON_VERSION` became `1.0.0-b3`: the common layer changed what the records and the engine stamp state.
nemar-cli's registry and progress vectors name `1.0.0-b6`, with the floor's map counting `signal` at `quality` and each recipe's `1.0.0-b5` map kept as retired, at the commit the progress and runner pins name ([contracts.md](contracts.md)); the `.bzx` packing vectors are pinned with them, at the same commit.

The shared rule for signal-neutral commit delta paths is a change the bump is skipped for under the owner's ruling of 2026-12-16, and `COMMON_VERSION` stays `1.0.0-b4` and `RECIPE_VERSION` stays `1.0.0-b7`.
Every attestation admitted before writes the same bytes, and a newly admitted attestation was a usage error (exit 2) that wrote nothing.
The record shows which paths the run was admitted with in `commit_delta_paths` for the Zarr input or `attestation.delta_paths` for the serving index.
The floor fixture's outputs are byte-identical.

A second recipe that embeds the floor uses these, none of which the floor sets:

- `Recipe.threads` (a number, or a function of the options), `Recipe.seeds` (`(name, value)` pairs, so the recipe stays hashable, added to `determinism.SEEDS`; a name the engine fixes is refused), `Recipe.engine_extra` (fields added to the engine stamp; a field the stamp has is refused) and `Recipe.preflight`, all described above, and `Recipe.options` with the shared `TIME_BUDGET_S`.
- `Recipe.dataset_documents`: files at the root of the product that the recipe builds from the recordings' files and the table (`DatasetDocument(suffix, extension, render)`, named `desc-<label>_<suffix>.<extension>`); the command renders each after the last recording, writes it, lists it in the dataset record's `extensions.nemar.dataset_files`, and in `aggregate` rebuilds it from the merged product instead of copying an input's. A variant declares the same names. The floor's is its decisions file; nemar-ica's is its gate document (`desc-nemarica_datagate.json`).
- `Recipe.bind_options(options, identity)`: the options as the run takes them, given the run's identity, for options that must agree with it (nemar-ica binds its serving index to the attestation of its commit, `nemar_ica.options.bind`); a `ValueError` is a usage error (exit 2) reported before anything is created, a `RunRefused` is the same exit with the one line `run_refused: <word>` (nemar-ica's stored floor), and the default takes the options as given.
- `nemar_floor.process(loaded, recipe_id=, recipe_version=)` names the plan it builds (the floor's by default).
- `nemar_floor.outputs.write_product(..., info=, extra_products=, summary_extra=, nemar_extra=, profile=)` writes the floor's files (the channel table, the bad segments and the sample mask when the window step ran, the filters and the QC metrics: five files, four when the window step was skipped) under another recipe's label, name and version, then the recipe's own `Product`s (each belongs to a step of the plan, its writer returns the matrix fields for its entry, and two files with one suffix and extension are refused as `internal_error` / `duplicate_file` before any is written), and builds one record; the defaults are the floor's own.
  `nemar_extra` adds keys to `extensions.nemar` (a recipe with a remote input says where the data came from); a key the record already has is refused, `mask_grid` among them, because the grid is the floor's own.
  The `profile` of `mask_grid` (`archive` or `serving`, which `profile=` names) is `nemar_extra["input"]["profile"]` when the recipe states one, so an embedder on the Zarr input is labeled `serving` without passing it, and `archive` when there is neither; a `profile=` that disagrees with the stated one, or is neither word, is refused with a `ValueError` before any file is made.
- `files.write_matrix_tsv(path, rows, columns)` writes a numeric matrix as a header of column labels and rows of `format(x, ".17g")`, with no row-label column, so that float64 values read back exactly; NaN, infinity, non-numbers, an integer too large for a float, a matrix with no rows or no columns, and a column label that is empty, repeated, or holds a control character, a Unicode line or paragraph separator or a double quote are refused before a file is made.
- `Plan.hash_as(recipe_id, version, upto_step)` is the hash the plan's first steps (and the skips among them) would have had as the plan of the embedded recipe, for a record that states which floor decisions it shares.
- `errors.EngineUnavailable`, and the codes `ica_ineligible`, `ica_degenerate`, `time_budget` and `floor_refused`.

## Running the tests

```bash
uv run --frozen --group runtime --extra cpu pytest tests/recipes --cov=recipes --cov-fail-under=85
uv run --frozen --group runtime --extra cpu pytest tests/e2e -m "not apptainer"   # the launch end to end, stand-in runtime
```

The recipes run in the lock's `runtime` environment; the development environment has no eegprep, and `tests/recipes` leaves the modules that need it uncollected there (with a line in the report header that says so) unless `NEMAR_REQUIRE_RUNTIME=1`, which CI sets.
The gate and the fixtures are a pytest plugin, `tests/recipe_plugin.py`, registered by `tests/conftest.py`; they are not a `conftest.py` of their own, because pytest gives every such file the module name `conftest`, which the launcher tests import from.
The launch end to end runs in two places: with the stand-in runtime in `ci.yml`, and in the SIF the image workflow builds (`NEMAR_RECIPE_SIF`), where the container isolation is real; see [images.md](images.md).


`nemar-floor` and `nemar-ica` moved to `1.0.0-b7` and the common layer to `1.0.0-b4` with the job-bounded load and the Zarr plan change ([A recording is never refused for its size](decisions/0003-a-recording-is-never-refused-for-its-size.md)).
The checkpoint maps are unchanged, and the directory fixture's golden decisions changed only in the recipe version and its plan hash.

`nemar-floor` and `nemar-ica` moved to `1.0.0-b8` and the common layer to `1.0.0-b5` with the units read row by row (nemarOrg/nemar-process#209), because image 0.1.13 published both at `1.0.0-b7` and the derivative key names neither the reader nor the image: a dataset stored at `1.0.0-b7` with recordings that failed for their units would otherwise keep that partial product after a rerun.
The checkpoint maps are unchanged, and the directory fixture's golden decisions changed only in the recipe version and its plan hash.
On the Zarr input a recording of one voltage unit is decided as before, with three exceptions: its amplitudes are labeled `uV` whatever the store states, a row typed `nan` is untyped, and positions in the frame `MNI152NLin6Asym` are read.
`nemar-ica` still replays a floor stored at `1.0.0-b5`, `1.0.0-b6` or `1.0.0-b7`.
Three floors written by the code of `1.0.0-b7` were replayed: the two in microvolts gave the files of the floor run in the job, byte for byte except the record's lineage and clocks, and the one in millivolts was refused.
A recording that `1.0.0-b8` decides anew never replays quietly: one the earlier floor failed ends as that floor ended it, and one whose amplitudes were labeled `V` or `mV`, whose rows typed `nan` were left out or whose positions were not read is `floor_refused` with `replay_mismatch`, so its floor has to be run again.
nemar-cli needs no change for this version: its Worker takes the version and the checkpoint map from the image's manifest (nemar-cli ADR 0190), and the image check here holds the version to this source and only the maps to the pinned progress vectors, which stay at `1.0.0-b7` ([contracts.md](contracts.md)).
The rules on a flat stretch most channels share, on dead channels, on what is judged and measured outside flat stretches and on the channels judged (nemarOrg/nemar-process#221) are part of `1.0.0-b8` too, which no image has published.
They change what a recording with a flat stretch or a dead channel is decided, and in every other recording only the recorded rules, the plan hash and the new metric `percentJudgedChannels` with its column and its distribution.
A floor stored at an earlier version is replayed by the rules it was decided by, so its rejected channels stay rejected until that floor is run again, and `nemar-ica`'s record of it warns `few_channels_judged`.
