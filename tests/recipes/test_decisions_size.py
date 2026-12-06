"""How large the floor's dataset decisions file grows, against the cap on a stored derivative input.

nemar-ica reads ``desc-nemarfloor_decisions.json`` as a derivative input the Worker stages
(``--floor-decisions``), and one staged file is at most ``COMPUTE_DERIVATIVE_INPUT_MAX_BYTES``
(256 MiB, the launch specification's ``derivative_inputs[].size`` maximum, the launcher's
``DERIVATIVE_INPUT_MAX_BYTES``). The file is its recordings' documents and a short header, so the
dataset size at which it reaches the cap is the cap over one recording's document.

A recording's document (``decisions.from_product``) is measured here as the floor's writer writes it,
nothing replaced: the fixture's own result, and the fixture's result widened to ``C`` channels all
judged bad on the noise criterion (the longest row a channel can have, named twice in the bad-channel
step and once in the QC amplitudes) with Zapline-plus filters of ``n`` chunks of ``k`` components each
(``test_record_size.with_filters``). Its size in bytes is held to the envelope docs/recipes.md states,

    S(C, chunks) = BASE + PER_CHANNEL * C + sum over chunks (PER_CHUNK + 8 * ceil(8 * C * k / 3))

the last term being one chunk's two factors as base64 (``16 * C * k`` bytes of float64), from above
and, within ``SLACK``, from below, so a change that grows or shrinks the document moves this test and
the paragraph with it. ``BASE`` holds the fixture's 36 bad windows; each further window adds two sample
indices (about ``2 * d + 4`` bytes at ``d`` digits).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from nemar_process.common import files
from nemar_process.common.determinism import canonical_json
from nemar_process.nemar_floor import decisions
from nemar_process.nemar_floor import steps as floor_steps
from recipe_support import DATASET_ID, DATASET_VERSION, SOURCE_COMMIT, make_context
from test_record_size import widened, with_filters, write

ROOT = Path(__file__).resolve().parents[2]
CAP = 256 * 1024 * 1024
BASE = 10_500
PER_CHANNEL = 212
PER_CHUNK = 180
SLACK = 0.97
# the dataset file around its documents: format, recipe, dataset, engine, image, input and table
HEADER_MAX = 600
# What docs/recipes.md states the fixture measured, and how far a fresh measurement may stray from it
# (the floats' digits may differ across machines; a change of the document's content strays further)
DOCS = ROOT / "docs" / "recipes.md"
STATED = re.compile(
    r"the document is ([0-9,]+) bytes against an envelope of ([0-9,]+), and its dataset file ([0-9,]+)"
)
STATED_TOLERANCE = 0.01


def stated() -> tuple[int, int, int]:
    """The fixture's document, envelope and dataset file sizes as the docs state them."""
    (found,) = STATED.findall(DOCS.read_text(encoding="utf-8"))
    document, bound, whole = (int(value.replace(",", "")) for value in found)
    return document, bound, whole


def factor_text(n_channels: int, k: int) -> int:
    """One chunk's two factors (``k`` by ``C`` and ``C`` by ``k`` float64) as base64 text."""
    return 2 * 4 * math.ceil(8 * n_channels * k / 3)


def envelope(n_channels: int, ks: list[int]) -> int:
    return BASE + PER_CHANNEL * n_channels + sum(PER_CHUNK + factor_text(n_channels, k) for k in ks)


def document_bytes(product, directory: Path) -> int:
    document = decisions.from_product(directory, product.record_path, product.row)
    return len(canonical_json(document).encode("utf-8"))


def test_the_cap_is_the_launch_specifications_size_maximum():
    spec = json.loads((ROOT / "launcher/schema/launch-spec.v3.json").read_text(encoding="utf-8"))

    def maxima(node):
        if isinstance(node, dict):
            if "derivative_inputs" in node.get("properties", {}):
                found = node["properties"]["derivative_inputs"]
                yield found["items"]["properties"]["size"]["maximum"]
            for value in node.values():
                yield from maxima(value)
        elif isinstance(node, list):
            for value in node:
                yield from maxima(value)

    assert set(maxima(spec)) == {CAP}


def test_the_fixtures_document_is_within_the_envelope(fixture_result, tmp_path):
    """The fixture: 22 channels, Zapline-plus on 21 of them in 4 chunks removing 4, 2, 4 and 4."""
    zapline = fixture_result.filters["lineNoise"]["zapline"]
    ks = [
        chunk["factorComponents"] or 0 for stage in zapline["stages"] for chunk in stage["chunks"]
    ]
    assert (zapline["nChannels"], ks) == (21, [4, 2, 4, 4])
    size = document_bytes(write(fixture_result, tmp_path), tmp_path)
    document, bound, _ = stated()
    assert size <= envelope(len(fixture_result.all_names), ks) == bound, size
    assert abs(size - document) <= STATED_TOLERANCE * document, (size, document)


@pytest.mark.parametrize(
    ("n_channels", "n_chunks", "k"),
    [
        pytest.param(21, 1, 4, id="21 channels, 1 chunk of 4"),
        pytest.param(21, 11, 4, id="21 channels, 11 chunks of 4"),
        pytest.param(64, 11, 4, id="64 channels, 11 chunks of 4"),
        pytest.param(64, 11, 13, id="64 channels, 11 chunks at the cap of 13"),
        pytest.param(128, 11, 2, id="128 channels, 11 chunks of 2"),
        pytest.param(256, 30, 4, id="256 channels, an hour: 30 chunks of 4"),
    ],
)
def test_a_widened_document_is_the_envelope(fixture_result, tmp_path, n_channels, n_chunks, k):
    base = widened(fixture_result, n_channels, fixture_result.sample_mask, fixture_result.srate_hz)
    size = document_bytes(write(with_filters(base, n_channels, n_chunks, k), tmp_path), tmp_path)
    bound = envelope(n_channels, [k] * n_chunks)
    assert SLACK * bound <= size <= bound, (size, bound)


def test_the_dataset_file_is_its_documents_and_a_short_header(fixture_result, tmp_path):
    product = write(fixture_result, tmp_path / "product")
    context = make_context()
    found = decisions.for_dataset(
        tmp_path / "product",
        "nemarfloor",
        [product.row],
        recipe={"id": floor_steps.RECIPE_ID, "version": floor_steps.RECIPE_VERSION},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine=context.engine,
        input_kind="bids",
        table={"location": "desc-nemarfloor_recordings.tsv", "sha256": "0" * 64, "size": 0},
        image_digest="sha256:" + "f" * 64,
    )
    path = tmp_path / "desc-nemarfloor_decisions.json"
    files.write_text(path, decisions.dataset_text(found))
    document = document_bytes(product, tmp_path / "product")
    assert 0 < path.stat().st_size - document <= HEADER_MAX
    whole = stated()[2]
    assert abs(path.stat().st_size - whole) <= STATED_TOLERANCE * whole, (
        path.stat().st_size,
        whole,
    )


@pytest.mark.parametrize(
    ("n_channels", "ks", "recordings"),
    [
        pytest.param(22, [4, 2, 4, 4], 11_946, id="the fixture's envelope"),
        pytest.param(64, [4] * 30, 1_388, id="64 channels, an hour"),
        pytest.param(128, [4] * 30, 723, id="128 channels, an hour"),
        pytest.param(256, [4] * 30, 369, id="256 channels, an hour"),
    ],
)
def test_the_recordings_at_the_cap_are_the_ones_the_docs_state(n_channels, ks, recordings):
    """The dataset size at which the file reaches the cap, as docs/recipes.md states it: the cap less
    the header, over a document and its comma."""
    assert (CAP - HEADER_MAX) // (envelope(n_channels, ks) + 1) == recordings
