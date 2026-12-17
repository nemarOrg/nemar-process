# 0005: An image attests its own pipeline manifest

Status: accepted by the owner on 2026-12-15 (nemarOrg/nemar-cli#3216).

## Decision

Following nemar-cli's “nemar-process is the pipeline and nemar-compute is whatever runs it; they meet only at the result contract”, this repository supplies pipeline facts from the image that runs the recipes.
The “A pipeline release is a manifest stored under its image digest” contract belongs to nemar-cli.
We copy its version 1 schema and test vectors byte for byte at a recorded commit.

Each CPU and CUDA image bakes the schema-validated output of `nemar-recipe manifest` at `/opt/nemar/pipeline-manifest.json`.
The command reads the release and source commit from the build file, the flavor from the flavor file, and the pipeline facts from the recipes and installed engine.
Smoke tests compare the baked text with a fresh print and check the flavor.
The text can be produced before an image has a digest.

After the image and its SIF artifact are signed and verified, the sign job attests the manifest text, its SHA-256 and the SIF artifact digest.
It uses the existing keyless signing identity, the image digest as the subject and `https://nemar.org/attestations/pipeline-manifest/v1` as the predicate type.
The job verifies the predicate and checks the published image digest again before writing the digest record.
[Every release publishes its image](0004-every-release-publishes-its-image.md) records how releases trigger publication.

Recipes declare their maps in the image.
Tests check that checkpoints are in contract order and every recipe step is counted once.
The pinned progress vectors continue to exercise the launcher's counting rules.
Until nemar-cli 0.10.78 is in production, the owner requires a matching nemar-cli registry change before releasing an image that changes a recipe version or checkpoint map.

## Fallback

If Cosign 3 cannot publish or read back the attestation, sign the same predicate with `cosign sign-blob --bundle nemar-python-<version>-<flavor>-manifest.bundle predicate.json`.
Attach the bundle and its predicate as release assets, or as run artifacts on dispatch.
Verify the predicate with `cosign verify-blob`, the bundle and the same signing identity.
nemar-cli admission accepts either verification route.
