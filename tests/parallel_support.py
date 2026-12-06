"""What the tests of several recordings at once share (``test_parallel_fits.py`` for nemar-ica,
``test_floor_parallel.py`` for nemar-floor): a ``sitecustomize`` the run and its workers load, which
answers the external Zarr hosts from the test's stand-in (``GC1_STANDIN_PORT``), logs which worker runs
which recording (``GC1_SERVED_LOG``), holds one recording until others are placed (``GC1_HOLD``), and
for nemar-ica scales one recording's ASR output (``FX2_FAULT``), and ends the worker that read one Zarr store (``GC1_DIE_AFTER_LOAD``). Nothing of the recipe is replaced.
"""

from __future__ import annotations

from pathlib import Path

STANDIN_HOOK = """
import os
_port = os.environ.get("GC1_STANDIN_PORT")
if _port:
    import zarr_support
    from nemar_process.common import zarr_hosts, zarr_input

    class LoopbackFence(zarr_hosts.Fence):
        # the recipe's own socket fence, with the stand-in's loopback address admitted beside the
        # allowlist: every other lookup and connection is refused as in a real run
        def __init__(self):
            super().__init__((*zarr_hosts.ALLOWED_HOSTS, "127.0.0.1"))

        def check_connect(self, address):
            if isinstance(address, tuple) and address and address[0] == "127.0.0.1":
                return
            super().check_connect(address)

    def fenced(what):
        # the process (the run's or a worker's) has a fence open, or nothing may be read
        if not zarr_hosts._open:
            raise RuntimeError(what + " outside the network fence")

    _stand_in = zarr_support.StandIn(int(_port))

    def fetch(*args, **kwargs):
        fenced("a read")
        return _stand_in.fetch(*args, **kwargs)

    _adopt = zarr_input.ZarrSource.adopt.__func__

    def adopt(cls, handed, width):
        fenced("a worker's source")  # the fence comes before the worker's source is built
        return _adopt(cls, handed, width)

    # the external Zarr hosts, answered by the test's stand-in on the loopback address
    zarr_input.fetch_https = fetch
    zarr_hosts.fence = LoopbackFence
    zarr_input.ZarrSource.adopt = classmethod(adopt)
_die = os.environ.get("GC1_DIE_AFTER_LOAD")
if _die:
    import sys as _die_sys

    from nemar_process.common import zarr_input as _die_zarr

    _load = _die_zarr.ZarrSource.load

    def _load_then_die(self, path):
        # the worker that read this store in full ends before the recording does, as one killed
        # mid-recording would: its row is the run's, and its read is never reported. Only a worker
        # ends (a worker is the interpreter run with ``-c``): the run's own process reads every store
        # once, for the survey that decides the dataset's mains, and goes on
        loaded = _load(self, path)
        if path == _die and _die_sys.argv[0] == "-c":
            os._exit(9)
        return loaded

    _die_zarr.ZarrSource.load = _load_then_die
_served = os.environ.get("GC1_SERVED_LOG")
_hold = os.environ.get("GC1_HOLD")
if _served or _hold:
    import time as _time

    from nemar_process import cli as _cli

    _serve = _cli.serve

    def serve(recipe, context, out, task, results):
        if _served:
            # which worker runs which recording, for a test that ends one worker
            with open(_served, "a", encoding="utf-8") as log:
                log.write("{} {}\\n".format(os.getpid(), task.recording.path))
        if _hold:
            # "<path>|<glob>,<glob>": the worker handed that recording waits, before it starts it,
            # until every glob names a file under the product (the other recordings placed), so
            # the order the recordings end in is fixed whatever the machine's scheduling
            held, _, wanted = _hold.partition("|")
            deadline = _time.monotonic() + 300
            while task.recording.path == held and _time.monotonic() < deadline:
                if all(any(out.glob(pattern)) for pattern in wanted.split(",")):
                    break
                _time.sleep(0.05)
        return _serve(recipe, context, out, task, results)

    _cli.serve = serve
_fault = os.environ.get("FX2_FAULT")
if _fault:
    import functools as _functools
    import math as _math

    from nemar_process import cli as _fx_cli
    from nemar_process.nemar_ica import steps as _steps

    # "<path>|asr_unstable" or "<path>|rank_collapsed": eegprep's real clean_asr runs for every
    # recording, and for that one recording its output is scaled as the FX2 tests of
    # test_nemar_ica.py scale it (a 123-sample burst of 1e13, or a 1e15 offset along one direction
    # with the ASR guard lifted for that recording alone); nothing of the recipe is replaced
    _target, _, _kind = _fault.partition("|")
    _current = [None]
    _stage = _fx_cli.stage_recording

    def _scaled(data):
        import numpy as _np

        data = _np.array(data, dtype=_np.float64)
        middle = data.shape[1] // 2
        if _kind == "asr_unstable":
            data[:, middle : middle + 123] *= 1e13
        else:
            direction = _np.random.default_rng(7).standard_normal(data.shape[0])
            data[:, middle : middle + 123] += 1e15 * direction[:, None]
        return data

    def _wrap_asr():
        import eegprep as _eegprep

        if getattr(_eegprep.clean_asr, "_fx2", False):
            return
        _real = _eegprep.clean_asr

        @_functools.wraps(_real)  # the real signature, which the recipe reads for its parameters
        def clean_asr(eeg, *args, **kwargs):
            repaired, state = _real(eeg, *args, **kwargs)
            if _current[0] == _target:
                repaired["data"] = _scaled(repaired["data"])
            return repaired, state

        clean_asr._fx2 = True
        _eegprep.clean_asr = clean_asr

    def stage_recording(recipe, recording, context, out, counter):
        # the first half of the failure boundary, in a worker as at width one
        _wrap_asr()
        _current[0] = recording.path
        limit = _steps.ASR_GAIN_LIMIT
        if _kind == "rank_collapsed" and recording.path == _target:
            _steps.ASR_GAIN_LIMIT = _math.inf
        try:
            return _stage(recipe, recording, context, out, counter)
        finally:
            _current[0] = None
            _steps.ASR_GAIN_LIMIT = limit

    _fx_cli.stage_recording = stage_recording
"""


def hooked(base: Path) -> Path:
    """A directory holding the test's ``sitecustomize``, which the run and its workers load."""
    hook = base / "hook"
    hook.mkdir(exist_ok=True)
    (hook / "sitecustomize.py").write_text(STANDIN_HOOK, encoding="utf-8")
    return hook
