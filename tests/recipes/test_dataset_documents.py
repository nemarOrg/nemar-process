"""``Recipe.dataset_documents``: what a dataset document may be named, and that a recipe's variants
write the same ones (``common/recipe.py``)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from nemar_process.common.recipe import DatasetDocument
from nemar_process.nemar_floor import RECIPE
from nemar_process.nemar_floor.recipe import BIDS_RECIPE, DECISIONS
from nemar_process.nemar_floor.zarr_recipe import ZARR_RECIPE


def render(recipe, directory, rows, context, table_info) -> str:
    return "{}\n"


@pytest.mark.parametrize(
    ("suffix", "extension"),
    [
        ("", "json"),
        ("1decisions", "json"),
        ("my-decisions", "json"),
        ("my_decisions", "json"),
        ("decisions", "txt"),
        ("decisions", "JSON"),
        ("decisions", ""),
    ],
)
def test_a_dataset_document_is_named_by_a_bids_suffix_and_json_or_tsv(suffix, extension):
    with pytest.raises(ValueError, match="BIDS suffix"):
        DatasetDocument(suffix, extension, render)


@pytest.mark.parametrize(("suffix", "extension"), [("decisions", "json"), ("summary2", "tsv")])
def test_a_named_dataset_document_is_accepted(suffix, extension):
    assert DatasetDocument(suffix, extension, render).suffix == suffix


def test_the_floors_inputs_write_the_same_dataset_documents():
    assert BIDS_RECIPE.dataset_documents == ZARR_RECIPE.dataset_documents == (DECISIONS,)
    assert RECIPE.reading("zarr").dataset_documents == (DECISIONS,)


@pytest.mark.parametrize(
    "documents",
    [
        (),
        (DatasetDocument("other", "json", render),),
        (DECISIONS, DatasetDocument("other", "json", render)),
    ],
)
def test_a_variant_that_writes_other_dataset_documents_is_refused(documents):
    with pytest.raises(ValueError, match="same dataset documents"):
        replace(BIDS_RECIPE, variants=(replace(ZARR_RECIPE, dataset_documents=documents),))


def test_a_variant_with_the_same_names_and_another_renderer_is_accepted():
    other = replace(ZARR_RECIPE, dataset_documents=(DatasetDocument("decisions", "json", render),))
    assert replace(BIDS_RECIPE, variants=(other,)).variants == (other,)
