# 0003: A recording is never refused for its size

Status: accepted by the owner on 2026-12-15 (nemarOrg/nemar-process#200).

## Decision

The job's memory determines whether a recording can be read and how many recordings can run at once.
The command reads its cgroup limit once and derives one channel-sample bound per recipe from the estimated peak of one worker beside the command.
The ICA estimate includes the stored floor when one is given.
Without a cgroup limit, the same model uses the machine's physical memory, or 2 GiB when no memory size can be read.

The same bound applies to the serving input, eegprep-lean, the dataset-directory header guard and both recipes' width rules.
A large recording that fits brings automatic width down to one.
Above the bound, the recording fails before sample loading with `out_of_memory` at `load`.
The row states the size through its channel count, rate and duration when available.
Otherwise the `exceeds_job_memory` detail includes the channel-sample count.
Other recordings can still finish and the job writes its table.
The bound is logged on standard error and is absent from the product and the plan hash.
The mains summary reports affected recording sizes and the job's granted MiB under `unopened.platform.out_of_memory`, apart from permanent data failures.
The existing BrainVision text and recording-record limits still produce `too_large`.

## Consequences

nemar-cli treats an unread serving store with `out_of_memory` as a transient failure (nemar-cli ADR 0123, decision 7).
That product is unkeyable and a job with a larger grant can try the recording again.
The recipes move together to `1.0.0-b7` with the common layer at `1.0.0-b4`.

The next stage (nemarOrg/nemar-process#201) will chunk the floor and decimate the ICA fit so that larger recordings can run within a smaller grant.
