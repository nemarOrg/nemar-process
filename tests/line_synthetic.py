"""The synthetic recordings the line-noise tests and the confirmation harness use.

Seven cases, 300 s at 250 Hz, made by this code and nothing else, with seeds 1, 2 and 3: S1 no line
and no notch, 64 channels; S2 a notch at 50 Hz and no line, 64 channels; S3 a line at 50 Hz, 64
channels; S4 a notch at 50 Hz and no line, 8 channels; S5 a line at 60 Hz, 8 channels; S6 no line and
no notch, 8 channels; S7 a line at 60 Hz in the first half only, 8 channels. Their mains is 50 Hz for
S1 to S4 and 60 Hz for S5 to S7 (``MAINS``).

They are signals of known content run through the real functions: no function of the recipe or the
engine is replaced in any test. ``one_round`` is the reference a round of the floor's line-noise step
is held to, written with eegprep's two public functions alone.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

FS = 250.0
N = int(300 * FS)
SEEDS = (1, 2, 3)
MAINS = {"S1": 50, "S2": 50, "S3": 50, "S4": 50, "S5": 60, "S6": 60, "S7": 60}
# The status word each case ends with, and whether its samples change.
STATUS = {
    "S1": "no_line",
    "S2": "source_notched",
    "S3": "cleaned",
    "S4": "source_notched",
    "S5": "cleaned",
    "S6": "no_line",
    "S7": "cleaned",
}
UNTOUCHED = ("S1", "S2", "S4", "S6")
CLEANED = ("S3", "S5", "S7")


def brain(n_ch, rng):
    n_src = max(n_ch, 8)
    white = rng.standard_normal((n_src, N))
    f = np.fft.rfftfreq(N, 1 / FS)
    src = np.fft.irfft(np.fft.rfft(white, axis=1) / np.maximum(f, 1.0) ** 0.5, n=N, axis=1)
    src /= src.std(axis=1, keepdims=True)
    x = rng.standard_normal((n_ch, n_src)) @ src
    return 10 * x / x.std() + 0.5 * rng.standard_normal((n_ch, N))


def notch(x, f0):
    sos = signal.butter(4, [f0 - 1.0, f0 + 1.0], btype="bandstop", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=1)


def line(n_ch, f0, rng):
    t = np.arange(N) / FS
    return 3.0 * np.outer(
        rng.standard_normal(n_ch), np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
    )


def half_line(n_ch, f0, rng):
    y = line(n_ch, f0, rng)
    y[:, N // 2 :] = 0.0
    return y


def cases(seed):
    rng = np.random.default_rng(seed)
    b64, b8 = brain(64, rng), brain(8, rng)
    return {
        "S1": b64,
        "S2": notch(b64, 50),
        "S3": b64 + line(64, 50.0, rng),
        "S4": notch(b8, 50),
        "S5": b8 + line(8, 60.0, rng),
        "S6": b8,
        "S7": b8 + half_line(8, 60.0, rng),
    }


def case(name, seed):
    """One case as a contiguous float64 copy, channels by samples."""
    return np.ascontiguousarray(cases(seed)[name], dtype=np.float64)


def one_round(x, rate, f_peak):
    """The reference round: one explicit frequency, a fixed count of one, the adaptive loop off, no
    extra pass; every chunk without a detected peak has its removal set to nothing; the stage is
    applied to the round's input."""
    from eegprep import zapline_plus, zapline_plus_apply

    view = {"data": x, "srate": float(rate), "trials": 1, "etc": {}}
    _, report = zapline_plus(
        view, [f_peak], fixedNremove=1, adaptiveSigma=False, extra_pass_db=None
    )
    assert len(report["filters"]) == 1
    found = [bool(v) for v in report["analyticsResults"]["foundNoise"][0]]
    stage = []
    for chunk, has_peak in zip(report["filters"][0], found, strict=True):
        chunk = dict(chunk)
        if not has_peak:
            chunk["n_removed"] = 0
            chunk["unmixing"] = None
            chunk["mixing"] = None
        stage.append(chunk)
    return zapline_plus_apply(x, {"filters": [stage]}), stage, found
