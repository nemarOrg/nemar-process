"""Small datasets for the tests of the dataset's mains: BrainVision recordings with a sidecar.

Each recording is 70 s of 8 correlated channels at 250 Hz (``recipe_support.correlated_channels``),
optionally with a line of its own spatial pattern, written as a real BrainVision triple (32-bit
floats) with the sidecar that declares, or does not declare, a ``PowerLineFrequency``: the route on
which the loader reads a declared value (a set is read without its sidecar).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from recipe_support import correlated_channels, write_brainvision

RATE = 250.0
SECONDS = 70
CHANNELS = 8


def signal(seed: int, line_hz: float | None = None, amplitude: float = 8.0) -> np.ndarray:
    """Channels by samples: correlated channels, with a line at ``line_hz`` when one is asked for."""
    rng = np.random.default_rng(seed)
    samples = int(RATE * SECONDS)
    data = 10.0 * correlated_channels(rng, CHANNELS, samples)
    if line_hz is not None:
        t = np.arange(samples) / RATE
        pattern = rng.uniform(0.5, 1.5, (CHANNELS, 1))
        data = data + amplitude * pattern * np.sin(2 * np.pi * line_hz * t)
    return data


def write_recording(root: Path, subject: str, data: np.ndarray, declared: float | None) -> str:
    """One recording of the dataset at ``root``; its path in the dataset."""
    stem = "{}_task-rest_eeg".format(subject)
    directory = root / subject / "eeg"
    write_brainvision(
        directory,
        stem,
        channels=data.shape[0],
        samples=data.shape[1],
        binary="IEEE_FLOAT_32",
    )
    # the samples, multiplexed (one frame of channels at a time); the header's resolution is 0.1
    (10.0 * data.T).astype("<f4").tofile(directory / (stem + ".eeg"))
    sidecar = {"TaskName": "rest", "SamplingFrequency": RATE, "EEGReference": "n/a"}
    if declared is not None:
        sidecar["PowerLineFrequency"] = declared
    (directory / (stem + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    return "{}/eeg/{}.vhdr".format(subject, stem)


def write_dataset(root: Path, recordings: list[tuple[np.ndarray, float | None]]) -> list[str]:
    """A dataset of these recordings (``sub-01`` on), each with its declared value; their paths."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "mains", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    return [
        write_recording(root, "sub-{:02d}".format(number), data, declared)
        for number, (data, declared) in enumerate(recordings, start=1)
    ]
