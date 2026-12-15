# 0002: A floor from a declared-equivalent eegprep engine is admitted; the per-recording replay stays the guard

Status: accepted (owner decision of 2026-12-13; nemarOrg/nemar-process#178).

## Context

`nemar-ica` given `--floor-decisions` starts from a stored `nemar-floor` product and replays the floor on each recording from the floor's decisions (`recipes/nemar_process/nemar_ica/floor_source.py`, [recipes.md](../recipes.md), "Starting from the stored floor").
Before anything is created, the run refused a stored floor whose engine string (`eegprep@<version>+<commit>`) was not the run's own, with `run_refused: floor_engine_differs`.

The eegprep pin moves from `172b4d483ba64782a42a27fcc928162a39708db7` (the merge of sccn/eegprep#1061) to `4e98308309cce706970d890834a763eadae7dca1` (the merge of sccn/eegprep#1139, which adds pAMICA's log-likelihood history).
Every production floor stored under the old pin would then be refused, although the floor's steps, decisions and plan hash do not move with the pin (the plan hash covers the function paths and never a step's software version).
The owner was asked whether to re-make the floors, hold the pin, or tolerate the older engine, and chose engine tolerance now.

## Decision

1. **A declared equivalence, not a wildcard.**
   `floor_source.FLOOR_ENGINE_EQUIVALENTS` maps this run's engine string to the older engine strings declared to make the same floor, written out as exact strings, never a pattern.
   It is neither symmetric nor transitive.
   Its first entry maps `eegprep@0.5.0+4e98308309cce706970d890834a763eadae7dca1` to `{eegprep@0.5.0+172b4d483ba64782a42a27fcc928162a39708db7}`; the amendment below adds a second.
   A stored floor is refused `floor_engine_differs` only when its engine is neither the run's nor in the run's entry (`floor_source.engine_admitted`).
2. **The replay stays the guard.**
   The equivalence lifts the run-wide refusal and nothing else.
   Every admitted recording is replayed under this run's engine from the floor's own decisions, as before, and any difference (a flat channel, the drift kernel's SHA-256, the Zapline-plus factors, the branch, a bad channel, the mask grid, a step, the plan hash or the line frequency) still ends that recording `failed` with `floor_refused` at `floor_decisions` and the detail `replay_mismatch`.
   The floor recipe, its plan hash and the replay do not change.
3. **The record shows both engines.**
   The dataset record states the stored floor's engine in `extensions.nemar.floor.engine`, and the recording record states it in `extensions.nemar.ica.floor.engine`.
   Both records also carry the run's engine in `extensions.nemar.engine`, so a reader can identify a parent from a declared-equivalent engine.
4. **The proof required for an entry.**
   An entry is added only with a floor that released code stored under the older engine, kept as a fixture, and replayed under the run's engine with no `replay_mismatch` by a test required in CI on Linux x86-64 (`NEMAR_REQUIRE_RELEASED_REPLAY=1` in the `recipes` job), which fails `floor_engine_differs` with the entry removed.
   The entry above is proven by `tests/fixtures/floor-b5-released` (made by image 0.1.10 under `172b4d48`) and the `released` cases of `tests/recipes/test_ica_from_floor.py`, and the unit rule by `tests/recipes/test_floor_engine_equivalence.py`.
   A comment above the constant says so.

## Amendment of 2026-12-14: the move to `develop` at 67ee52f3

The owner decided that the pin `eegprep@0.6.0+67ee52f33b7566f96b15b3549a1a0949cf9f1e51` (sccn/eegprep `develop` at the merge of #1171) gets an entry with the same set, `{eegprep@0.5.0+172b4d483ba64782a42a27fcc928162a39708db7}`, and that the `4e983083` entry stays; neither declares the other.
The evidence is the inventory of the 111 commits in [upstream.md](../upstream.md) ("The move to `develop` at 67ee52f"):
no floor decision moves, and `clean_windows` (sccn/eegprep#1171) changes only the dataset it returns, never the mask the floor keeps.
The proof is the same released `1.0.0-b5` floor replayed under the new engine on Linux x86-64 in CI, and `tests/recipes/test_floor_engine_equivalence.py` holds the table.

## What stays refused

- A floor whose engine is any other string, including the bare `0.5.0`, another package, the declared string with a change of case or a space, and the run's own engine read in the other direction (a run under `172b4d48` given a floor made under `4e983083`).
- A floor with an empty or missing engine, or an engine with other keys than `package` and `version`.
- Everything the other refusals cover: an unusable file, a floor version outside `steps.FLOOR_VERSIONS_ACCEPTED`, another dataset, another input.

## Consequences

The next eegprep pin move refuses every stored floor again until its own entry is proven the same way, or the floors are re-made; `tests/recipes/test_floor_engine_equivalence.py` fails on a pin move until the table is reviewed.
A replay that differs on Linux under a declared entry means the engines are not equivalent: the entry is removed, and the owner chooses between re-making the floors and holding the pin.
