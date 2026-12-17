# 0004: Every release publishes its image

Status: accepted by the owner on 2026-12-15 (nemarOrg/nemar-cli#3216).

## Decision

After it creates the source release `vX.Y.Z`, the release bot pushes the annotated tag `image-nemar-python-vX.Y.Z` on the same commit.
The bot's personal access token makes the tag push start `image-nemar-python.yml`, using the signing identity runners already accept.
The workflow publishes, signs and verifies the CPU and CUDA images and their SIF artifacts.
Its tag-only release job attaches both digest records to the image tag's GitHub release.

## Consequences

Every source release uses runner time for both image flavors, including the build, smoke tests, upload and signing jobs.
Manual dispatch from `main` remains available for an existing source release whose registry tags are still available, with digest records stored as run artifacts.
