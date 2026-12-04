"""What one run has seen across its recordings: the devices they wrote a product on, and the moves.

The dataset record states ``devices`` (the recordings that wrote a product, per device) and
``fallbacks`` (every move of the job to the CPU), and the command gives a recipe's ``dataset_extras``
hook the run's context and nothing else, so both are kept here. ``preflight`` starts the run's state
(the command calls it once, before any recording); each recording starts on the device ``begin``
gives it, and adds itself to ``devices`` only after it wrote its product (``note``), so a recording
that failed in the recipe is in no count, whatever device it started on. A process that merges
product directories (``aggregate``) runs no recording and has neither: its record states none
(``dataset_extras``).

The moves (docs/recipes.md, ``nemar-ica``): under ``--ica-device auto``, a job on the GPU moves to
the CPU for the rest of the job when a fit runs out of the GPU's memory (``after_failure``: that
recording is fitted again on the CPU, with every setting the same) or when the GPU memory outside
this process's torch allocator grew by more than ``device.CONTENTION_MIB`` since the job first
initialized CUDA (``before_fit``: that recording and every later one). That memory is mostly other
processes', but it can include the job's own CUDA libraries, so a ``gpu_contended`` move lists what
was measured (``baseline_bytes`` and ``others_bytes``, which the rule compares exactly, and the same
in mebibytes, ``baseline_mib`` and ``others_mib``). Both moves hand the memory torch cached back to the
driver; the CUDA context stays until the job ends. The rule is ``device.next_device``; the move is
the run's state because every recording resolves its device alike (``device.resolve``), and it
overrides the resolution of every later one. A move is listed when it is made, so a recording that
then fails keeps it in ``fallbacks``. An explicit ``--ica-device cuda`` is never answered with
another device (the device changes only under ``auto``), and the CPU never moves.

A job that runs several recordings at once (docs/recipes.md, "Recordings at once") runs each in a
worker process, and the state that crosses processes is the lane of ``common/device.py``: the job's
width, the allocator limit at it, the move, the counts and the events. Per width: an out-of-memory
error at a width above one refits that recording on the CPU and lowers the width by one, without
moving the job (at width one it moves the job, as above), and contention is growth beyond what the
job's other fits may hold (``device.contention_allowance_mib``). Every event is listed with the
width before and after it (``device.step_width``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from nemar_process.common import device
from nemar_process.common.device import Resolution
from nemar_process.nemar_ica import parallel


@dataclass
class _Run:
    gpu: device.GpuStart | None = None  # set when this process first initialized CUDA


_RUN = _Run()


def reset() -> None:
    """Start a run's state: no count, no move, width one, CUDA not yet initialized by the job."""
    global _RUN
    _RUN = _Run()
    device.reset_lane()


def begin(resolution: Resolution) -> Resolution:
    """The device a recording starts on: its own resolution, unless the job has moved to the CPU, in
    which case a recording that resolved to the GPU runs on the CPU with the move's event as its
    reason."""
    moved = device.lane().moved
    if moved is not None and resolution.device == "cuda":
        return Resolution(resolution.requested, "cpu", moved)
    return resolution


def _move(
    path: str,
    resolution: Resolution,
    event: str,
    measured: dict[str, Any] | None = None,
) -> Resolution | None:
    """The recording's fit on the CPU after ``event``, with the event listed (what was measured, and
    the job's width before and after it, ``device.step_width``), or None when nothing moves (an
    explicit device, or the CPU). The job itself moves to the CPU when the rule says so; a
    ``cuda_oom`` at a width above one lowers the width instead, and only this recording is fitted
    on the CPU."""
    if resolution.requested != "auto":
        return None
    target = device.next_device(resolution.device, event)
    if target == resolution.device:
        return None
    lane = device.lane()
    before = lane.width
    after, moves_job = device.step_width(before, event)
    # the width the recording started under stays this process's until its next recording: a
    # job of worker processes lowers it in the parent, which hands each recording its width
    if moves_job:
        lane.moved = event
    lane.fallbacks.append(
        {
            "event": event,
            "path": path,
            **(measured or {}),
            "width_before": before,
            "width_after": after,
        }
    )
    return Resolution(resolution.requested, target, event)


def allocator_cap_mb() -> int | None:
    """The cap this process's fits take on the GPU: the launcher's own cap for a job of one process;
    in a worker of a job that splits the GPU, the share of the job's memory at the width its
    recording started under (``device.share_limit_mb``; the memory is the launcher's cap, or the
    GPU's memory less ``parallel.GPU_RESERVE_MIB``, as the width rule took it), kept in the lane."""
    lane = device.lane()
    if not lane.pooled:
        return device.memory_cap_mb()
    memory = device.memory_cap_mb()
    if memory is None:
        memory = max(1, device.gpu_memory_mib() - parallel.GPU_RESERVE_MIB)
    lane.limit_mb = device.share_limit_mb(memory, lane.width)
    return lane.limit_mb


def before_fit(path: str, resolution: Resolution) -> Resolution:
    """The device the recording's fit runs on, decided right before it.

    On the GPU, this process's first fit there initializes CUDA, limits torch's allocator to the
    launcher's ``NEMAR_GPU_MEMORY_MB``, or to the fit's share of it when the job runs several fits at
    once (``allocator_cap_mb``, ``device.start_gpu``), and reads the memory outside the allocator;
    a later fit after the job's width changed sets the limit for the new width
    (``device.relimit_gpu``). Before every later fit there, growth of that memory by more than the
    allowance (``device.contention_allowance_mib``: ``device.CONTENTION_MIB``, plus what the job's
    other fits may hold) is contention, which under ``auto`` moves this recording and every later
    one to the CPU, lists both readings and hands torch's cache back. A fit already running is never
    interrupted. On the CPU nothing is read.
    """
    if resolution.device != "cuda":
        return resolution
    cap = allocator_cap_mb()
    pooled = device.lane().pooled
    if _RUN.gpu is None:
        started = device.start_gpu(cap)
        # the record states the launcher's cap beside the limit this fit had
        _RUN.gpu = replace(started, cap_mb=device.memory_cap_mb()) if pooled else started
        return resolution
    if pooled and cap is not None and cap != _RUN.gpu.limit_mb:
        _RUN.gpu = replace(device.relimit_gpu(_RUN.gpu, cap), cap_mb=_RUN.gpu.cap_mb)
    if resolution.requested != "auto":
        return resolution  # an explicit device never moves: nothing to read
    moved = contention_move(path, resolution, _RUN.gpu.baseline, device.others_bytes())
    if moved is None:
        return resolution
    device.release_cached_memory()
    return moved


def contention_move(
    path: str, resolution: Resolution, baseline: int, now: int
) -> Resolution | None:
    """The move a contention reading makes, from the two readings in bytes (``device.others_bytes``
    when the job first initialized CUDA, and now): ``gpu_contended`` under ``auto`` on the GPU when
    the growth is above the allowance at the job's width (``device.contention_allowance_mib``),
    listed with both readings in whole bytes (so a record can be checked against the threshold
    exactly) and in mebibytes; None otherwise."""
    lane = device.lane()
    allowance = device.contention_allowance_mib(lane.width, lane.limit_mb)
    if not device.contended(baseline, now, allowance):
        return None
    measured = {
        "baseline_bytes": baseline,
        "others_bytes": now,
        "baseline_mib": device.as_mib(baseline),
        "others_mib": device.as_mib(now),
    }
    return _move(path, resolution, device.GPU_CONTENDED, measured)


def after_failure(path: str, resolution: Resolution, error: BaseException) -> Resolution | None:
    """The device to fit the recording again on after its fit raised ``error``, or None to let the
    error fail the recording as it would have.

    Only torch's CUDA out-of-memory error, found by its class in the error's chain, under ``auto``
    on the GPU, gives a refit: the recording is fitted again on the CPU, with every setting the same
    (the caller hands torch's cache back first). At width one the job moves to the CPU with it, and
    so does every later recording; at a width above one the width is lowered by one and later
    recordings stay on the GPU (``_move``). Any other error, an explicit device or a fit on the CPU
    gives None.
    """
    if not device.holds_cuda_out_of_memory(error):
        return None
    return _move(path, resolution, device.CUDA_OOM)


def note(ran_on: str) -> None:
    """One recording of the run wrote its product after running on ``ran_on``."""
    device.lane().devices[ran_on] += 1


def devices() -> dict[str, int]:
    """The recordings of the run by device, in a fixed order."""
    return dict(sorted(device.lane().devices.items()))


def fallbacks() -> list[dict[str, Any]]:
    """Every device event of the run, in the order made: its event, the recording it was made in,
    for contention the two readings it was decided on, and the job's width before and after it."""
    return [dict(entry) for entry in device.lane().fallbacks]


# The most device events the dataset record lists (``fallbacks``), the first made; the rest are counted
# in ``fallbacks_truncated``, so the record of a dataset where thousands of recordings ran out of GPU
# memory stays under its cap (each recording's row still says its device, the reason and whether it
# fell back).
FALLBACKS_CAP = 200


def listed_fallbacks() -> tuple[list[dict[str, Any]], int]:
    """The first ``FALLBACKS_CAP`` device events of the run and how many more there were."""
    events = fallbacks()
    return events[:FALLBACKS_CAP], max(0, len(events) - FALLBACKS_CAP)


def width() -> int:
    """How many recordings the job ran at once when this process's recording started."""
    return device.lane().width


def gpu_memory_cap_mb() -> int | None:
    """The cap the launcher passed, as the job read it when it first initialized CUDA; None when
    none was passed or the job never initialized CUDA."""
    return None if _RUN.gpu is None else _RUN.gpu.cap_mb


def gpu_allocator_limit_mb() -> int | None:
    """The most torch's allocator could reserve in this process, ``min(cap, the GPU's memory)`` in
    whole mebibytes (the CUDA context and the libraries' own memory come on top); None when the job
    never initialized CUDA."""
    return None if _RUN.gpu is None else _RUN.gpu.limit_mb
