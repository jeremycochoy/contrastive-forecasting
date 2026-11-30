#!/usr/bin/env python3
"""Train the heads of several runs of train_forecasting_head.py on one data
stream (#425).

Each job is one solo run: the flags of ``train_forecasting_head.py``, as one
JSON list per line of the jobs file. Each job keeps its own frozen backbone,
head, optimizer, seed and output files. One stream feeds all the jobs: each
batch goes to the step of each job in turn. So the process reads the stream
once, not once per job. A solo head on GiftEvalPretrain reads about 80 GB.

Each job swaps in its own random state for its step: torch on the CPU (the
draws of patch size and split), on the GPU (dropout) and numpy. So each job
takes the steps of its solo run: the same batches and the same draws.

The jobs of one process must read one data stream (``HeadJob.data_key``):
the same source, seed, vocabulary, batch size, start and number of steps.

The jobs that train a head of one latent (#486) on one backbone share its
weights and one backbone pass in each step (``HeadJob.pass_key``). Each head
then steps alone on the frozen latents, and frees its graph before the next
head. Jobs on several backbones can be in one process.

The clock of the speed record waits for the work of the GPU before and after
the work of each job (:class:`Clock`), a control head too. So the times of two
jobs compare. The wait changes no value. ``--no-clock-sync`` stops the wait:
see its help.

Usage:
    python scripts/train_forecasting_heads_shared.py --jobs jobs.jsonl
"""

import argparse
import contextlib
import json
import sys
import time

import numpy as np
import torch

import train_forecasting_head as head_trainer


class RandomState:
    """The random state of one job: torch on the CPU and on the GPU of the
    job, and numpy. A job restores it for its step and saves it after, so
    the steps of the other jobs do not move it."""

    def __init__(self, device):
        self.device = device
        self.save()

    def save(self):
        self.cpu = torch.get_rng_state()
        self.numpy = np.random.get_state()
        self.gpu = (torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda" else None)

    def restore(self):
        torch.set_rng_state(self.cpu)
        np.random.set_state(self.numpy)
        if self.gpu is not None:
            torch.cuda.set_rng_state(self.gpu, self.device)


class Prefixed:
    """A text stream that starts each line with ``prefix``."""

    def __init__(self, stream, prefix):
        self.stream, self.prefix, self.at_start = stream, prefix, True

    def write(self, text):
        for piece in text.splitlines(keepends=True):
            if self.at_start:
                self.stream.write(self.prefix)
            self.stream.write(piece)
            self.at_start = piece.endswith("\n")
        return len(text)

    def flush(self):
        self.stream.flush()


class Member:
    """One job of the shared run: its HeadJob, the random state that its
    own setup left, and its log lines, which start with its run name."""

    def __init__(self, argv):
        args = head_trainer.parse_args(argv)
        self.out = Prefixed(sys.stdout, f"[{args.run_name}] ")
        with contextlib.redirect_stdout(self.out):
            self.job = head_trainer.HeadJob(args)
        self.state = RandomState(self.job.device)
        # The time of the shared passes that the job needs, and of its own
        # steps. The pass of a job that makes its own input is in its steps.
        self.pass_seconds = self.head_seconds = 0.0

    @contextlib.contextmanager
    def turn(self):
        """The random state and the log of this job, for one call."""
        self.state.restore()
        with contextlib.redirect_stdout(self.out):
            yield self.job
        self.state.save()


def read_jobs(path):
    """The flags of each solo run: one JSON list per line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def check_one_stream(members):
    """Refuse jobs that read other batches, or that share an output file."""
    keys = {m.job.data_key() for m in members}
    if len(keys) > 1:
        raise SystemExit("The jobs of one process must read one data stream "
                         "for the same steps. These read several:\n  "
                         + "\n  ".join(map(str, sorted(keys, key=str))))
    outputs = {(m.job.args.save_dir, m.job.args.run_name) for m in members}
    if len(outputs) < len(members):
        raise SystemExit("Two jobs write the same files: give each job its "
                         "own --save-dir or --run-name.")


def own_copy(batch):
    """A copy of the batch for one job, so no job sees what another job's
    step did to it."""
    if isinstance(batch, tuple):
        return tuple(t.clone() for t in batch)
    return batch.clone()


def share_backbones(members):
    """Give the jobs of one backbone pass one copy of the backbone."""
    shared = {}
    for member in members:
        key = member.job.pass_key()
        if key is not None:
            member.job.backbone = shared.setdefault(key, member.job.backbone)


def step_groups(members):
    """The members by backbone pass (``HeadJob.pass_key``), in the order of
    the jobs. A job that makes its own input is a group of one member."""
    groups = {}
    for i, member in enumerate(members):
        key = member.job.pass_key()
        groups.setdefault(i if key is None else key, []).append(member)
    return list(groups.values())


class Clock:
    """The seconds between two calls of :meth:`lap`. Each call waits for the
    work of the GPU, when ``sync`` is set."""

    sync = True

    def __init__(self, device):
        self.device, self.last = device, 0.0
        self.lap()

    def lap(self):
        if self.sync and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        before, self.last = self.last, time.time()
        return self.last - before


def step_group(group, step, batch):
    """One step of each member of a group: one backbone pass for the batch,
    the rolled copies that a member reads, then each head alone."""
    first = group[0].job
    clock = Clock(first.device)
    if not first.latent_run:
        with group[0].turn() as job:
            job.train_step(step, own_copy(batch))
        group[0].head_seconds += clock.lap()
        return
    with group[0].turn() as job:
        latents = job.frozen_pass(step, own_copy(batch))
        passed = clock.lap()
        job.roll(latents, max(m.job.depth for m in group))
        copies = clock.lap()
    for member in group:
        with member.turn() as job:
            job.latent_step(step, latents)
        member.pass_seconds += passed + (copies if member.job.depth else 0.0)
        member.head_seconds += clock.lap()


def report(done, n_jobs, seconds, recent, device, waited):
    """The step rate of the process, the share of the recent time that it
    waited for a batch of the stream, and its peak GPU memory.

    ``recent`` is ``(steps, seconds)`` since the last report, and ``waited``
    the seconds of them in which the process waited for a batch. A process
    that waits is as fast as its stream, so more jobs cost it no time. A
    process that does not wait is as fast as its GPU."""
    rate, last = done / seconds, recent[0] / recent[1]
    line = (f"[shared] {done} steps: {rate:.2f} steps/s since the start, "
            f"{last:.2f} steps/s over the last {recent[0]}, "
            f"{last * n_jobs:.1f} job steps/s, "
            f"the stream took {100 * waited / recent[1]:.0f}% of that time")
    if device.type == "cuda":
        gib = 2 ** 30
        line += (f", peak {torch.cuda.max_memory_allocated(device) / gib:.2f}"
                 f" GiB allocated, "
                 f"{torch.cuda.max_memory_reserved(device) / gib:.2f} GiB "
                 f"reserved")
    else:
        line += ", 0.00 GiB on the GPU (a CPU run)"
    print(line, flush=True)


def train(members, loader):
    """Each batch of the stream to the step of each job, in turn."""
    first = members[0].job
    groups = step_groups(members)
    data_iter = iter(loader)
    for member in members:
        with member.turn() as job:
            job.start()
    every = first.args.log_every
    t0 = last = time.time()
    last_done, waited = 0, 0.0
    for step in range(first.start_step + 1, first.args.total_steps + 1):
        asked = time.time()
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        waited += time.time() - asked
        for group in groups:
            step_group(group, step, batch)
        done = step - first.start_step
        # The first report also tells queue.sh that the memory of the
        # process is in use.
        if step % every == 0 or done == 1:
            now = time.time()
            report(done, len(members), now - t0,
                   (done - last_done, now - last), first.device, waited)
            last, last_done, waited = now, done, 0.0
    for member in members:
        with member.turn() as job:
            job.finish(jobs=len(members), pass_seconds=member.pass_seconds,
                       head_seconds=member.head_seconds, clock_sync=Clock.sync)


def parse_args():
    p = argparse.ArgumentParser(
        description="Train the heads of several runs on one data stream")
    p.add_argument("--jobs", required=True,
                   help="One JSON list per line: the flags of one solo run "
                        "of train_forecasting_head.py.")
    p.add_argument("--no-clock-sync", action="store_true",
                   help="The clock of the speed record does not wait for the "
                        "GPU, so the steps overlap. A head then waits for the "
                        "GPU when it reads its loss, so head_seconds gets the "
                        "time of the backbone pass. Only seconds and the sum "
                        "of pass_seconds and head_seconds are usable. The "
                        "record has clock_sync false.")
    return p.parse_args()


def main():
    args = parse_args()
    Clock.sync = not args.no_clock_sync
    path = args.jobs
    argvs = read_jobs(path)
    if not argvs:
        raise SystemExit(f"no job in {path}")
    members = []
    for argv in argvs:
        members.append(Member(argv))
        share_backbones(members)
    check_one_stream(members)
    with members[0].turn() as job:
        loader = job.data_loader()
    print(f"[shared] {len(members)} jobs on one stream: "
          + ", ".join(m.job.args.run_name for m in members), flush=True)
    passes = [g for g in step_groups(members) if g[0].job.latent_run]
    if passes:
        print(f"[shared] latent runs: {sum(map(len, passes))}, backbone "
              f"passes in a step: {len(passes)}", flush=True)
    train(members, loader)
    print("[shared] done", flush=True)


if __name__ == "__main__":
    main()
