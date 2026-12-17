"""The image's manifest command and nemar-cli's positive and negative vectors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nemar_process import cli as command
from nemar_process.common import build, contract, zarr_input
from nemar_process.nemar_floor import parallel
from nemar_process.nemar_floor import steps as floor_steps
from nemar_process.nemar_ica import steps as ica_steps

VECTORS = json.loads(
    (
        Path(__file__).resolve().parents[1] / "contract/pipeline-manifest-vectors.v1.json"
    ).read_bytes()
)
VERSION = "0.1.12"
COMMIT = "ab" * 20


@pytest.fixture
def image_files(tmp_path, monkeypatch):
    build_file = tmp_path / "build.json"
    flavor_file = tmp_path / "flavor"
    monkeypatch.setattr(build, "BUILD_FILE", build_file)
    monkeypatch.setattr(build, "FLAVOR_FILE", flavor_file)
    monkeypatch.setattr(command, "AMICA15_SHA256_FILE", tmp_path / "amica15.sha256")
    build.write_build_file(build_file, VERSION, COMMIT, "release")
    flavor_file.write_text("cpu\n", encoding="ascii")
    return build_file, flavor_file


@pytest.mark.parametrize("flavor", ["cpu", "cuda"])
def test_the_manifest_prints_the_image_and_recipe_facts(cli, image_files, flavor):
    _, flavor_file = image_files
    flavor_file.write_text(flavor + "\n", encoding="ascii")
    code, text, err = cli("manifest")
    assert (code, err) == (0, "")
    document = json.loads(text)
    contract.pipeline_manifest_validator().validate(document)
    assert text == json.dumps(document, sort_keys=True) + "\n"
    assert cli("manifest") == (0, text, "")
    assert document["format"] == "nemar.pipeline-manifest.v1"
    assert document["provider"] == "nemar"
    assert document["release"] == VERSION
    assert document["source"] == {"repository": "nemarOrg/nemar-process", "commit": COMMIT}
    assert document["contract"] == {"launch_spec": 3, "progress": 1}
    assert document["flavor"] == flavor

    code, version_text, _ = cli("version")
    assert code == 0
    version = json.loads(version_text)
    floor, ica = document["pipelines"]
    assert [floor["id"], ica["id"]] == sorted(command.REGISTRY)
    for pipeline in (floor, ica):
        key = pipeline["id"]
        assert pipeline["version"] == command.REGISTRY[key].version
        assert pipeline["engine"] == "eegprep@" + version["eegprep"]
        assert pipeline["inputs"] == version["inputs"][key]
        assert pipeline["checkpoints"] == version["checkpoints"][key]
        assert "presentation" not in pipeline
    exits = {"3": "nothing_to_process", "7": "nothing_to_process"}
    assert floor["terminal_exits"] == exits
    assert ica["terminal_exits"] == exits | {"17": "ica_data_gated"}
    assert floor["pre_checks"] == list(floor_steps.PRE_CHECKS)
    assert ica["pre_checks"] == list(ica_steps.PRE_CHECKS)
    assert floor["plugins"] == [
        {"name": name, "version": version} for name, version in getattr(floor_steps, "PLUGINS", ())
    ]
    assert ica["plugins"] == [
        {"name": name, "version": version} for name, version in ica_steps.PLUGINS
    ]
    assert floor["outputs"] == {"signals": True}
    assert floor["resources"]["memory"] == {
        "rule": "nemar.width-memory.v1",
        "base_mib": parallel.BASE_MIB,
        "bytes_per_channel_sample": parallel.BYTES_PER_CHANNEL_SAMPLE,
        "margin": parallel.MARGIN,
        "max_width": zarr_input.MAX_CONCURRENT_READS,
        "cpu_percent": parallel.CPU_PERCENT["zarr"],
    }
    assert "outputs" not in ica
    assert "resources" not in ica


def test_the_manifest_reads_plugins_declared_by_floor(cli, image_files, monkeypatch):
    declared_plugins = ica_steps.PLUGINS[:1]
    monkeypatch.setattr(floor_steps, "PLUGINS", declared_plugins, raising=False)
    code, text, err = cli("manifest")
    assert (code, err) == (0, "")
    floor = json.loads(text)["pipelines"][0]
    assert floor["id"] == "nemar-floor"
    assert floor["plugins"] == [
        {"name": name, "version": version} for name, version in declared_plugins
    ]


@pytest.mark.parametrize("missing", [0, 1], ids=["build", "flavor"])
def test_the_manifest_refuses_a_missing_image_file(cli, image_files, missing):
    image_files[missing].unlink()
    code, out, err = cli("manifest")
    assert (code, out) == (command.EXIT_INTERNAL, "")
    assert "the image has" in err


def test_the_manifest_refuses_a_document_the_schema_rejects(cli, image_files):
    build_file, _ = image_files
    # The build reader accepts a semantic version whose digits exceed the manifest's length bound.
    build.write_build_file(build_file, "1" * 64 + ".0.0", COMMIT, "release")
    code, out, err = cli("manifest")
    assert (code, out) == (command.EXIT_INTERNAL, "")
    assert "invalid pipeline manifest at release" in err


@pytest.mark.parametrize("vector", VECTORS["valid"], ids=lambda case: case["name"])
def test_a_valid_pipeline_manifest_vector_is_accepted(vector):
    assert contract.pipeline_manifest_errors(vector["text"]) == []


@pytest.mark.parametrize("vector", VECTORS["invalid"], ids=lambda case: case["name"])
def test_an_invalid_pipeline_manifest_vector_is_refused(vector):
    assert contract.pipeline_manifest_errors(vector["text"])
