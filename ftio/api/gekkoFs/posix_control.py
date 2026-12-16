"""
This module provides functionality for managing file operations in a GekkoFS environment.

The module leverages GekkoFS-specific environment variables and commands to manage file operations
efficiently. It also includes mechanisms for monitoring file modification times and ensuring
compatibility with GekkoFS libraries.

Author: Ahmad Tarraf
Copyright (c) 2024-2026 TU Darmstadt, Germany
Version: v0.1.0
Date: Apr 2025

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ftio/blob/main/LICENSE
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import fcntl
import math
import mmap
import multiprocessing as mp
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    TimeoutError,
    as_completed,
)

from ftio.api.gekkoFs.file_queue import FileQueue
from ftio.api.gekkoFs.gekko_helper import get_modification_time, preloaded_call
from ftio.api.gekkoFs.jit.jitsettings import JitSettings
from ftio.api.gekkoFs.jit.logger import Logger

TRIGGER_LOGGER = Logger(prefix="trigger", stream=sys.stdout).get()

# Copy workers get the parent's queue through _init_copy_worker instead.
files_in_progress = FileQueue() if mp.parent_process() is None else None

# Copy workers are spawned, not forked: this process runs several flush threads, and a
# forked child inherits every lock one of them holds at that moment and waits on it
# forever (BSC 49875507: executor shutdown lock in GC; 50067363: stdout lock in a log
# call). A fork server cannot be used: forked trigger workers cannot reach it.
_COPY_CONTEXT = mp.get_context("spawn")


def _init_copy_worker(queue: FileQueue) -> None:
    global files_in_progress
    files_in_progress = queue


def _copy_pool(num_workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=_COPY_CONTEXT,
        initializer=_init_copy_worker,
        initargs=(files_in_progress,),
    )


# A daemon rank can be alive (os.kill(pid, 0) succeeds) yet unresponsive to every
# RPC (Mercury NA_TIMEOUT on every destination) -- gkfs_daemon_is_alive() cannot see
# that. Track consecutive flushes where every item failed; after a few in a row it's
# the same situation as a dead daemon, just without the crash.
_CONSECUTIVE_FULL_FAILURE_LIMIT = 3
_consecutive_full_failures = 0
_daemon_degraded = False

# A stuck copy (wedged Mercury RPC) previously hung this whole flush call forever --
# as_completed()/future.result() had no timeout, so nothing stopped it short of
# SLURM's outer walltime killing the entire job (see QMC 81N: two separate 3h
# submissions both hit the outer walltime with the gekko leg still "running").
# Override with STAGE_OUT_FLUSH_TIMEOUT= for a slower/faster filesystem.
STAGE_OUT_FLUSH_TIMEOUT = float(os.getenv("STAGE_OUT_FLUSH_TIMEOUT", "60"))


# FTIO's in-flight registry: one path per line, next to the flush log (jit keeps it
# on the node-local /dev/shm it shares with FTIO), so jit can tell which items FTIO
# is still copying when the app ends and stage those out in parallel without
# touching them.
INFLIGHT_SUFFIX = ".inflight"


def inflight_registry(flush_log: str) -> str:
    """Path of the in-flight registry that belongs to `flush_log` ("" without one)."""
    return f"{flush_log}{INFLIGHT_SUFFIX}" if flush_log else ""


def read_inflight(registry: str) -> list[str]:
    """Items FTIO is copying right now. A missing registry means none.

    Writers replace the file atomically, so a reader never sees a partial list.
    """
    if not registry or not os.path.exists(registry):
        return []
    with open(registry) as f:
        return [line for line in f.read().splitlines() if line]


def reset_inflight(registry: str) -> None:
    """Start an empty registry, dropping entries a killed FTIO left behind."""
    if registry:
        _write_inflight(registry, [])


def _write_inflight(registry: str, items: list[str]) -> None:
    tmp = f"{registry}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write("".join(f"{item}\n" for item in items))
    os.replace(tmp, registry)


def _update_inflight(registry: str, items: list[str], add: bool) -> None:
    """Add or remove `items` under an exclusive lock (flush workers are processes)."""
    if not registry or not items:
        return
    with open(f"{registry}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            current = read_inflight(registry)
            if add:
                current += [item for item in items if item not in current]
            else:
                current = [item for item in current if item not in items]
            _write_inflight(registry, current)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


# --defer_delete: FTIO's flushes copy but keep the source, so they do not unlink
# chunks on every daemon while the app writes its next checkpoint. The copied
# registry ("path<TAB>newest mtime" per line, next to the flush log) lets later
# triggers and jit's final stage-out skip what is already on the target.
COPIED_SUFFIX = ".copied"


def keeps_ftio_copies(args: argparse.Namespace) -> bool:
    """FTIO's flushes copy and keep the source: --defer_delete, or --async_delete,
    whose background threads delete it later. Either way the copied registry is
    what tells later triggers and jit's final stage-out the item is on the target.
    """
    return bool(getattr(args, "defer_delete", False)) or bool(
        getattr(args, "async_delete", False)
    )


def copied_registry(flush_log: str) -> str:
    """Path of the copied-items registry that belongs to `flush_log` ("" without one)."""
    return f"{flush_log}{COPIED_SUFFIX}" if flush_log else ""


def read_copied(registry: str) -> dict[str, float]:
    """Items FTIO copied and kept, with their newest mtime at copy time."""
    if not registry or not os.path.exists(registry):
        return {}
    out = {}
    with open(registry) as f:
        for line in f.read().splitlines():
            path, _, stamp = line.rpartition("\t")
            if path:
                out[path] = float(stamp)
    return out


def reset_copied(registry: str) -> None:
    """Start an empty copied registry (a previous leg's entries do not apply)."""
    if registry:
        with open(registry, "w"):
            pass


def _record_copied(registry: str, item: str, stamp: float) -> None:
    if not registry:
        return
    with open(f"{registry}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(registry, "a") as f:
                f.write(f"{item}\t{stamp}\n")
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _registry_of(args: argparse.Namespace, triggered_by: str) -> str:
    """Only FTIO's own flushes are tracked; jit's post-app pass never is."""
    if triggered_by != "ftio":
        return ""
    return inflight_registry(getattr(args, "flush_log", "") or "")


def _is_excluded(path: str, excluded: list[str]) -> bool:
    path = os.path.normpath(path)
    return any(path == e or path.startswith(f"{e}/") for e in excluded)


def format_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n_bytes < 1024.0:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024.0
    return f"{n_bytes:.1f} PB"


def _write_flush_log(
    log_file: str,
    item: str,
    dst: str,
    triggered_by: str,
    copy_time: float,
    delete_time: float,
) -> None:
    if not log_file:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    label = "FTIO-trigger" if triggered_by == "ftio" else "post-app    "
    line = (
        f"{ts} | {label} | {item} -> {dst}"
        f" | copy: {copy_time:.3f} s | delete: {delete_time:.3f} s\n"
    )
    try:
        with open(log_file, "a") as f:
            f.write(line)
    except Exception:
        pass


def move_files_os(
    args: argparse.Namespace,
    parallel: bool = False,
    period: float = 0,
    triggered_by: str = "ftio",
) -> None:
    """
    Moves files and directories from the source directory to the stage-out path.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        parallel (bool, optional): Whether to use parallel processing for file moving.
            modification time checks. Defaults to False.
        period (float, optional): Time period for file modification checks. Defaults to 0.
        triggered_by (str): Who initiated the flush — "ftio" (predictor) or "post_app".
    """
    TRIGGER_LOGGER.info("Moving files")
    args.ld_preload = (args.ld_preload or "").replace("libc_", "")
    if not os.path.exists(args.stage_out_path):
        os.makedirs(args.stage_out_path)

    # Iterate over all items in the source directory. FTIO's triggers list with
    # time stamps and sizes, so files already copied can be left out below.
    stats = stat_files(args) if triggered_by == "ftio" else None
    files = list(stats) if stats is not None else get_files(args)
    if args.parallel_move_threads > 0:
        TRIGGER_LOGGER.info(
            f"{len(files)} files flagged to move in parallel with {args.parallel_move_threads} threads"
        )
    else:
        TRIGGER_LOGGER.info(f"{len(files)} files flagged to move")

    if args.debug:
        TRIGGER_LOGGER.debug(f"Files are:\n{files}")

    # Ensure the target directory exists
    os.makedirs(args.stage_out_path, exist_ok=True)
    # Check if to submit files or folders
    # items_to_submit = get_items_to_submit(files, args, "files")
    exclude = list(getattr(args, "exclude", None) or [])
    if exclude:
        TRIGGER_LOGGER.info(
            f"Leaving {len(exclude)} in-flight item(s) to FTIO: {exclude}"
        )
    items_to_submit = get_items_to_submit(
        files, args, "folder", collapse_root=triggered_by == "post_app", exclude=exclude
    )
    if stats is not None:
        items_to_submit = _drop_copied(args, items_to_submit, stats)

    # Size the files get_files() already listed instead of a second full
    # `find` traversal of the mount just to format a log message.
    try:
        total_bytes = 0
        for f in files:
            # suppress: f may be moved/removed between listing and sizing
            with contextlib.suppress(OSError):
                total_bytes += os.path.getsize(f)
        size_str = format_size(total_bytes)
    except Exception:
        size_str = "unknown size"
    TRIGGER_LOGGER.info(
        f"Staging {len(items_to_submit)} item(s) ({size_str})"
        f" from {args.gkfs_mntdir} → {args.stage_out_path}"
    )
    if files and not items_to_submit:
        # Silently staging nothing looks like a fast flush; it is not. Most often
        # the regex for this mode is empty, which matches no file at all.
        TRIGGER_LOGGER.warning(
            f"{len(files)} file(s) present but the {triggered_by} regex "
            f"({args.regex!r}) selected none — nothing will be staged out"
        )

    if triggered_by == "post_app" and getattr(args, "all_nodes", 0) and items_to_submit:
        stage_out_all_nodes(args, items_to_submit)
    elif "cp" in args.flush_call:
        flush_using_cp(args, items_to_submit, period, triggered_by)
    else:  # flush using tar
        flush_using_tar(args, items_to_submit, triggered_by)


def _keeps_source(args: argparse.Namespace, triggered_by: str) -> bool:
    """Whether a copy leaves its source in the mount.

    --defer_delete keeps FTIO's copies; --keep_source keeps the final stage-out's.
    Deleting at the end is not needed (the burst buffer goes away with the job) and
    took as long as the copy itself: LAMMPS 124+1, copy 90 s, delete 113 s.
    """
    if triggered_by == "post_app":
        return bool(getattr(args, "keep_source", False))
    return keeps_ftio_copies(args) and triggered_by == "ftio"


def stat_files(args: argparse.Namespace) -> dict[str, tuple[float, int]]:
    """Every regular file in the mount with its newest time stamp and size, one find.

    ctime as well as mtime: GekkoFS reports mtime 0 (see newest_mtime).
    """
    out = _list_with_retry(
        args, f"find {args.gkfs_mntdir} -type f -printf '%T@ %C@ %s %p\\n'"
    )
    stats = {}
    for line in out.splitlines():
        parts = line.split(" ", 3)
        if len(parts) == 4:
            stats[parts[3]] = (max(float(parts[0]), float(parts[1])), int(parts[2]))
    return stats


def _drop_copied(
    args: argparse.Namespace, items: list[str], stats: dict[str, tuple[float, int]]
) -> list[str]:
    """Leave out files FTIO already copied that have not changed since.

    Each trigger lists every checkpoint in the mount. With --defer_delete the copied
    ones stay, and resubmitting them filled all 32 worker slots with re-checks (one
    GekkoFS stat each) while the newest checkpoint waited (MILC weak 32+1, BSC
    49108594). Directory items are left to the workers.
    """
    done = (
        read_copied(copied_registry(getattr(args, "flush_log", "") or ""))
        if keeps_ftio_copies(args)
        else {}
    )
    todo = [
        item
        for item in items
        if item not in stats
        or not (
            files_in_progress.already_flushed(item, stats[item][0])
            or stats[item][0] <= done.get(item, float("-inf"))
        )
    ]
    if len(todo) < len(items):
        TRIGGER_LOGGER.info(
            f"Leaving out {len(items) - len(todo)} item(s) already copied and unchanged"
        )
    return todo


def size_key(path: str) -> str:
    """Checkpoints of one kind share a name up to their numbers (cfg.17, cfg.18)."""
    return re.sub(r"\d+", "#", path)


def ready_by_size(args: argparse.Namespace, state: dict) -> list[str]:
    """Checkpoints that reached the size all earlier ones of their kind had and did
    not change since the previous call.

    FTIO triggers at the predicted end of a write phase. With MILC's 5 s period the
    newest checkpoint was still waiting for that trigger, or still being copied, when
    the app ended, so jit's stage-out waited 8-20 s even when the last checkpoint
    was skipped (BSC 49108576, 49108594). A checkpoint whose kind has a constant
    size is complete once it has that size and its time stamp stays put between two
    listings, so it can be copied right away.

    `state` carries the previous listing and the learned sizes between calls. A
    size is learned when a file is copied (in the copied registry, or gone from the
    mount after copy + delete); at least two copies of one kind, all of one size,
    are needed.
    """
    flush_log = getattr(args, "flush_log", "") or ""
    regex = re.compile(args.regex) if args.regex else None
    stats = {
        p: st for p, st in stat_files(args).items() if not regex or regex.fullmatch(p)
    }
    copied = read_copied(copied_registry(flush_log)) if keeps_ftio_copies(args) else {}
    inflight = set(read_inflight(inflight_registry(flush_log)))
    last = state.get("last", {})
    sizes = state.setdefault("sizes", {})
    done = state.setdefault("done", set())
    for p, (_, size) in last.items():
        if p not in done and (p not in stats or p in copied):
            done.add(p)
            sizes.setdefault(size_key(p), []).append(stats[p][1] if p in stats else size)
    ready = []
    for p, st in stats.items():
        if p in done or p in copied or p in inflight:
            continue
        known = sizes.get(size_key(p), [])
        constant = len(known) >= 2 and len(set(known)) == 1
        if constant and st[1] == known[0] and last.get(p) == st:
            ready.append(p)
    state["last"] = stats
    return ready


def ready_when_stable(args: argparse.Namespace, state: dict) -> list[str]:
    """Files whose time stamp and size did not change since the previous call.

    GLASS_STRATEGY=on_close: the flush-on-close policy of checkpoint libraries
    (VeloC, SCR) without their API. They copy a checkpoint once the app reports it
    complete; here a file that stopped changing between two listings stands in for
    that call. No FTIO trigger and no size learning, so it is the ablation baseline
    for FTIO's timing.
    """
    flush_log = getattr(args, "flush_log", "") or ""
    regex = re.compile(args.regex) if args.regex else None
    stats = {
        p: st for p, st in stat_files(args).items() if not regex or regex.fullmatch(p)
    }
    copied = read_copied(copied_registry(flush_log)) if keeps_ftio_copies(args) else {}
    inflight = set(read_inflight(inflight_registry(flush_log)))
    last = state.get("last", {})
    sent = state.setdefault("sent", {})
    ready = [
        p
        for p, st in stats.items()
        if last.get(p) == st
        and p not in inflight
        and st[0] > max(copied.get(p, float("-inf")), sent.get(p, float("-inf")))
    ]
    for p in ready:
        sent[p] = stats[p][0]
    state["last"] = stats
    return ready


def stage_out_all_nodes(args: argparse.Namespace, items: list[str]) -> None:
    """Final stage-out copied by every app node at once, not by the FTIO node alone.

    GekkoFS stripes each file over all daemons, so any node can read any file, and
    the one node's link was the limit (LAMMPS 124+1: 1.8 TB through one node). The
    files are split over all tasks; each task runs `cp -L` on its share.
    """
    flush_log = getattr(args, "flush_log", "")
    files = []
    for item in items:
        files += [
            f for f in preloaded_call(args, f"find {item} -type f").splitlines() if f
        ]
    if not files:
        return
    ntasks = args.all_nodes * args.tasks_per_node
    batch = max(1, math.ceil(len(files) / ntasks))
    by_dir: dict[str, list[str]] = {}
    for f in files:
        dst = f.replace(args.gkfs_mntdir, args.stage_out_path, 1)
        by_dir.setdefault(os.path.dirname(dst), []).append(f)
    # One line per cp call: target directory, then the sources. Every node reads it,
    # so it sits next to the hosts file on the shared FS, not in the node-local
    # flush-log dir (/dev/shm on the FTIO node).
    file_list = os.path.join(os.path.dirname(args.host_file), "stage_out_all_nodes.txt")
    with open(file_list, "w") as fh:
        for target, srcs in by_dir.items():
            os.makedirs(target, exist_ok=True)
            for i in range(0, len(srcs), batch):
                fh.write(f"{target} {' '.join(srcs[i : i + batch])}\n")
    call = (
        f"srun {args.srun_nodes} --disable-status -N {args.all_nodes} "
        f"--ntasks-per-node={args.tasks_per_node} --overcommit --overlap --oversubscribe "
        f"--mem=0 bash -c 'awk -v r=$SLURM_PROCID -v n=$SLURM_NTASKS "
        f'"(NR-1)%n==r" {file_list} | while read d s; do '
        f"LIBGKFS_HOSTS_FILE={args.host_file} LD_PRELOAD={args.ld_preload} "
        f"cp -L $s -t $d; done'"
    )
    TRIGGER_LOGGER.info(
        f"Copying {len(files)} file(s) from {args.all_nodes} nodes x "
        f"{args.tasks_per_node} tasks"
    )
    start = time.time()
    subprocess.run(call, shell=True, check=True)
    copy_time = time.time() - start
    if flush_log:
        shutil.copy(file_list, os.path.dirname(flush_log))

    # The targets are on the PFS: plain os.path checks, no GekkoFS client call.
    missing = [
        f
        for f in files
        if not os.path.isfile(f.replace(args.gkfs_mntdir, args.stage_out_path, 1))
    ]
    if missing:
        raise RuntimeError(
            f"all-node stage-out incomplete: {len(missing)} of {len(files)} file(s) "
            f"missing, e.g. {missing[:3]} — sources left in place"
        )
    delete_time = 0.0
    if not _keeps_source(args, "post_app"):
        start = time.time()
        for item in items:
            preloaded_call(args, f"find {item} -type f -delete")
        delete_time = time.time() - start
    TRIGGER_LOGGER.info(
        f"Done {len(files)} file(s) from all nodes: copy {copy_time:.3f} s, "
        + (f"delete {delete_time:.3f} s" if delete_time else "source kept")
    )
    for item in items:
        _write_flush_log(
            flush_log,
            item,
            item.replace(args.gkfs_mntdir, args.stage_out_path, 1),
            "post_app",
            copy_time,
            delete_time,
        )


def flush_using_tar(
    args: argparse.Namespace,
    items_to_submit: list[str] = None,
    triggered_by: str = "ftio",
):
    if items_to_submit is None:
        items_to_submit = []
    flush_log = getattr(args, "flush_log", "")
    tar_dst = f"{args.stage_out_path}/data.tar"
    tar_cmd = f"tar -rf {tar_dst} {' '.join(items_to_submit)}"
    TRIGGER_LOGGER.info(f"Taring {len(items_to_submit)} items to {args.stage_out_path}")
    start = time.time()
    preloaded_call(args, tar_cmd)
    tar_time = time.time() - start
    TRIGGER_LOGGER.info(
        f"Finished taring {len(items_to_submit)} items to {args.stage_out_path}"
    )
    start_del = time.time()
    delete_items(args, items_to_submit)
    delete_time = time.time() - start_del
    TRIGGER_LOGGER.info(
        f"Tar {len(items_to_submit)} items: tarred in {tar_time:.3f} s, deleted in {delete_time:.3f} s"
    )
    summary = f"TAR {len(items_to_submit)} items"
    _write_flush_log(flush_log, summary, tar_dst, triggered_by, tar_time, delete_time)


def gkfs_daemon_is_alive(args: argparse.Namespace) -> bool:
    """Checks whether the srun process that launched the gkfs daemon is still
    running. A dead daemon turns every RPC into a generic EBUSY (GekkoFS's
    catch-all error), so `cp` failures alone can't tell "busy" from "gone" —
    this is what actually distinguishes them.
    """
    pid = getattr(args, "gkfs_daemon_pid", 0)
    if not pid:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _record_flush_outcome(failed: int, total: int) -> None:
    """Update the daemon-degraded streak from one flush's failed/total item count."""
    global _consecutive_full_failures, _daemon_degraded
    if total and failed == total:
        _consecutive_full_failures += 1
        if _consecutive_full_failures >= _CONSECUTIVE_FULL_FAILURE_LIMIT:
            _daemon_degraded = True
            TRIGGER_LOGGER.critical(
                f"GEKKO DAEMON DEGRADED: {_consecutive_full_failures} consecutive "
                "flushes failed every item — treating as unresponsive, further "
                "flushes will be skipped"
            )
    else:
        _consecutive_full_failures = 0


def flush_using_cp(
    args: argparse.Namespace,
    items_to_submit: list[str],
    period: float,
    triggered_by: str = "ftio",
):
    """
    Submits file processing tasks to a ProcessPoolExecutor and tracks progress, ensuring no
    duplicate or ignored items are processed.
    Args:
        args (argparse.Namespace): Command-line arguments namespace.
        items_to_submit (list[str]): List of items (file paths) that need to be processed.
        period (float): Time interval in seconds between task executions.
        triggered_by (str): Who initiated the flush — "ftio" or "post_app".
    Returns:
        None
    """
    global _consecutive_full_failures, _daemon_degraded
    if not gkfs_daemon_is_alive(args):
        TRIGGER_LOGGER.critical(
            f"GEKKO DAEMON DEAD (pid {args.gkfs_daemon_pid}) — skipping this "
            f"{triggered_by} flush of {len(items_to_submit)} item(s) instead of "
            "retrying against a dead daemon until the job times out"
        )
        return
    if _daemon_degraded:
        TRIGGER_LOGGER.critical(
            f"GEKKO DAEMON DEGRADED (pid alive but {_CONSECUTIVE_FULL_FAILURE_LIMIT} "
            f"consecutive flushes failed every item) — skipping this {triggered_by} "
            f"flush of {len(items_to_submit)} item(s) instead of retrying against an "
            "unresponsive daemon until the job times out"
        )
        return

    # Step 3: Submit tasks to the executor ((only move the files if they are not
    # already in progress
    # futures map to the indices of the items they carry: one per item, or a
    # whole batch with --flush_batch.
    futures: dict = {}
    num_workers = args.parallel_move_threads
    registry = _registry_of(args, triggered_by)
    executor = _copy_pool(num_workers)
    try:
        todo = []
        for idx, item in enumerate(items_to_submit):
            # check that the item is not in progress and not  not in the ignored list
            if not files_in_progress.in_progress(
                item
            ) and not files_in_progress.is_ignored(args, item):
                files_in_progress.put(item)
                # Register at submission, not when the worker starts: jit reads the
                # registry the moment the app ends, and a queued item is as much
                # FTIO's as one being copied. move_item removes it when done.
                _update_inflight(registry, [item], add=True)
                todo.append(idx)
                if args.debug:
                    TRIGGER_LOGGER.debug(f"Moving {item}")
            else:
                if args.debug:
                    TRIGGER_LOGGER.debug(f"Already moving {item}")
        for chunk in _batches(args, items_to_submit, todo, num_workers):
            if len(chunk) == 1:
                fut = executor.submit(
                    move_item, args, items_to_submit[chunk[0]], period, triggered_by
                )
            else:
                batch = [items_to_submit[i] for i in chunk]
                fut = executor.submit(move_batch, args, batch, triggered_by)
            futures[fut] = chunk

        n_items = sum(len(c) for c in futures.values())
        TRIGGER_LOGGER.info(
            f"Submitted {n_items} item(s) in {len(futures)} futures using "
            f"{num_workers} workers"
        )
        if args.debug:
            TRIGGER_LOGGER.debug(f"Files in progress: {files_in_progress}")

        # post_app is the final, complete stage-out -- an incomplete one invalidates
        # the whole run's result, unlike a live trigger where the next one picks up
        # the slack. Only live triggers get the wedged-daemon timeout; post_app falls
        # back to the pre-timeout behavior (SLURM's outer walltime is the backstop).
        flush_timeout = None if triggered_by == "post_app" else STAGE_OUT_FLUSH_TIMEOUT
        failed = 0
        try:
            for future in as_completed(futures, timeout=flush_timeout):
                chunk = [items_to_submit[i] for i in futures[future]]
                try:
                    future.result()
                    if triggered_by == "ftio" and getattr(args, "async_delete", False):
                        queue_deletes(args, chunk)
                except Exception as e:
                    failed += len(chunk)
                    TRIGGER_LOGGER.error(f"{', '.join(chunk)} had an error: {e}")
                for item in chunk:
                    files_in_progress.mark_done(item)
                remaining = len(files_in_progress)
                if remaining:
                    TRIGGER_LOGGER.info(f"{remaining} item(s) still in the queue")
        except TimeoutError:
            stuck = [
                items_to_submit[i] for f in futures if not f.done() for i in futures[f]
            ]
            failed += len(stuck)
            TRIGGER_LOGGER.critical(
                f"STAGE-OUT TIMEOUT: {len(stuck)} item(s) still not done after "
                f"{flush_timeout}s, giving up on this flush instead of "
                f"hanging until SLURM's outer walltime kills the job: {stuck}"
            )
            for item in stuck:
                files_in_progress.mark_done(item)
    finally:
        # wait=False: a wedged worker process must not block jit from moving on.
        # It's abandoned, not killed -- SLURM reclaims it when the job ends.
        executor.shutdown(wait=False, cancel_futures=True)
        # A cancelled item never reached move_item, so nothing else unregisters it.
        cancelled = [
            items_to_submit[i] for f in futures if f.cancelled() for i in futures[f]
        ]
        _update_inflight(registry, cancelled, add=False)

    # A flush where every item failed still returns a time, so the run looks
    # like a fast stage-out instead of a broken one. Say so loudly.
    if failed:
        TRIGGER_LOGGER.error(
            f"STAGE-OUT INCOMPLETE: {failed}/{n_items} item(s) failed to copy "
            f"— the reported {triggered_by} time is not a valid measurement"
        )

    if futures:
        _record_flush_outcome(failed, n_items)


def get_items_to_submit(
    files: list,
    args: argparse.Namespace,
    mode: str = "files",
    collapse_root: bool = True,
    exclude: list[str] | None = None,
):
    """
    Determine which items (files or folders) should be submitted based on
    regex filtering and the submission mode.

    If `mode` includes "folder", each file is matched against `args.regex`:
      - If the regex matches only a proper path prefix that names a directory
        containing the file (an AMReX checkpoint such as Castro/WarpX), that
        top-level checkpoint directory is submitted as a single flush unit.
      - Otherwise the file is a flush unit and the folder-collapse optimisation
        applies: if all files in its immediate parent match, the parent folder
        is submitted; else only the matching files are submitted.

    If `mode` does not include "folder", all provided files are returned.

    Args:
        files (list[str]): List of file paths to consider for submission.
        args (Namespace): Parsed arguments containing at least:
            - regex (str | None): Regex pattern to filter files.
            - debug (bool): Whether to print debug information.
        mode (str, optional): Submission mode. If it contains "folder", directory-level
            grouping and filtering logic is applied.
        collapse_root (bool, optional): Allow the mount root itself to become the
            flush unit. Runtime flushes must pass False: the app keeps writing into
            the root, so its newest file is always younger than the mtime threshold
            and every flush of it is skipped. Only the post-app flush may take it.
        exclude (list[str], optional): Items FTIO is still copying. Nothing at or
            under them is submitted, and a folder holding one is never collapsed,
            so the post-app pass neither copies nor deletes them.

    Returns:
        list[str]: List of items (file paths or folder paths) to be submitted.
    """
    excluded = [os.path.normpath(e) for e in (exclude or [])]
    regex = None
    # Compile the regex pattern if provided
    if args.regex:
        TRIGGER_LOGGER.info(f"Using pattern: {args.regex}")
        regex = re.compile(args.regex)

    if "folder" in mode:
        TRIGGER_LOGGER.info(f"Using regex: {regex}")

        # Step 1: Match each file and split into two kinds of flush units.
        #   - directory unit: the regex matched a proper path prefix that names a
        #     directory *containing* the file (the char after the match is "/").
        #     This is how AMReX checkpoints (Castro/WarpX) are handled: many
        #     dot-free files under <mnt>/sedov_3d_sph_chk00010/... collapse to the
        #     single top-level checkpoint directory, not to their Level_0 parent.
        #   - file unit: the regex matched the whole path, so the file itself is
        #     the flush unit (nek, lammps, dlio, s3d, wrf, qmc, ...).
        dir_units: list[str] = []
        file_matches: list[str] = []
        if regex:
            for file_path in files:
                match = regex.match(file_path)
                if not match or _is_excluded(file_path, excluded):
                    continue
                unit = match.group(0)
                if len(unit) < len(file_path) and file_path[len(unit)] == "/":
                    if any(_is_excluded(e, [os.path.normpath(unit)]) for e in excluded):
                        continue
                    if unit not in dir_units:
                        dir_units.append(unit)
                        if args.debug:
                            TRIGGER_LOGGER.debug(f"Will move checkpoint dir: {unit}")
                else:
                    file_matches.append(file_path)

        # Step 2: Apply the folder-collapse optimisation to the file units: if
        # every file in an immediate parent folder matches, submit the folder;
        # otherwise submit the matching files individually. Files that belong to
        # a directory unit are never in `matching_set`, so their descendant
        # folders (e.g. .../chk00010/Level_0) are skipped here.
        matching_set = set(file_matches)
        folder_to_all_files: dict[str, list[str]] = {}
        for file_path in files:
            folder = file_path.rsplit("/", 1)[0] if "/" in file_path else "."
            folder_to_all_files.setdefault(folder, []).append(file_path)

        items_to_submit: list[str] = list(dir_units)
        mount_root = os.path.normpath(getattr(args, "gkfs_mntdir", "") or "/")

        for folder, all_files_in_folder in folder_to_all_files.items():
            matching_files_in_folder = [
                f for f in all_files_in_folder if f in matching_set
            ]
            # If all files in the folder match, submit the folder
            if matching_files_in_folder:
                if set(all_files_in_folder) == set(matching_files_in_folder) and (
                    collapse_root or os.path.normpath(folder) != mount_root
                ):
                    items_to_submit.append(folder)
                    if args.debug:
                        TRIGGER_LOGGER.debug(f"Will move folder: {folder}")
                else:
                    items_to_submit.extend(matching_files_in_folder)
                    if args.debug:
                        TRIGGER_LOGGER.debug(
                            f"Will move {len(matching_files_in_folder)} files from {folder}"
                        )
        items_to_submit = drop_nested_items(items_to_submit)
    else:
        items_to_submit = [f for f in files if not _is_excluded(f, excluded)]

    return items_to_submit


def drop_nested_items(items: list[str]) -> list[str]:
    """Drop items that live inside another item, keeping the outermost.

    Folders are grouped by immediate parent, so a checkpoint whose entries are
    themselves directories (TensorFlow writes <epoch>/model_states-N_temp/<shards>)
    yields both the epoch dir and every model_states dir. Staging both copies the
    same bytes twice.

    Args:
        items (list[str]): Items selected for staging.

    Returns:
        list[str]: The items with any descendant of another item removed.
    """
    unique = list(dict.fromkeys(items))  # de-duplicate, keeping the caller's order
    return [
        item
        for item in unique
        if not any(item.startswith(f"{other}/") for other in unique if other != item)
    ]


def newest_mtime(args: argparse.Namespace, item: str) -> float:
    """
    Return the newest modification time (epoch seconds) among an item's files.

    A plain stat on a directory reports the directory's own mtime, which only
    advances when entries are added or removed — not while a descendant file is
    being written. For an AMReX checkpoint that is still being filled, that would
    look "old" and be flushed mid-write. So for directories we take the newest
    mtime over all descendant files instead. For regular files this is just the
    file's own mtime.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        item (str): Path of the file or directory to inspect.

    Returns:
        float: Newest modification time in epoch seconds.
    """
    # `test -d` cannot be used to tell a directory apart here: GekkoFS has no
    # real directory inodes, so it reports false for every path inside the mount.
    # `find <item> -type f` covers both cases -- for a regular file it simply
    # prints that file's own timestamps.
    #
    # Ask for mtime *and* ctime and take the newest of the two. GekkoFS does not
    # maintain mtime: it answers 0 (epoch) for every file in the mount, which made
    # `time.time() - mtime` evaluate to the current epoch (~1.78e9 s) and sail past
    # any threshold -- the "too new to flush" guard never fired and WarpX had a
    # checkpoint staged out from under it while it was still being written. gkfs
    # does keep ctime, and it advances on write. On a normal filesystem mtime is
    # the meaningful one and ctime tracks it, so the max is correct on both.
    try:
        out = preloaded_call(args, f"find {item} -type f -printf '%T@ %C@\\n'")
        times = [float(x) for x in out.split() if x.strip()]
        if times:
            return max(times)
    except Exception:
        pass
    # No files under the item. Either it is genuinely empty or a flush already
    # emptied it and gekko is still handing back stale directory metadata -- that
    # is what made an already-staged WarpX checkpoint get copied a second time.
    # Report it as brand new so the caller's freshness check skips it: there is
    # nothing left to stage either way.
    try:
        stamp = get_modification_time(args, item)
    except Exception:
        return time.time()
    return stamp if stamp > 0 else time.time()


def _batches(
    args: argparse.Namespace, items: list[str], todo: list[int], workers: int
) -> list[list[int]]:
    """Group item indices into copy batches for --flush_batch.

    Every GekkoFS client call starts a new process that sets up the client again
    (~2 s on MN5), and the per-item path makes about five of them per file. For
    many large per-rank checkpoint files that start-up, not bandwidth, limited
    the flush (HACC-IO 8/node: 35-70 MB/s per copy, 632 of 1280 files out
    during the run). A batch shares three calls (stat, cp, rm) among up to
    --flush_batch files of one directory. Without the flag every item is its
    own batch, i.e. the per-item path.

    Batches are spread so all workers get work: at most ceil(n / workers) items
    each. Only files in the same directory share a batch (one cp target).
    """
    size = int(getattr(args, "flush_batch", 0) or 0)
    if size <= 1:
        return [[i] for i in todo]
    by_dir: dict[str, list[int]] = {}
    for i in todo:
        by_dir.setdefault(os.path.dirname(items[i]), []).append(i)
    size = max(1, min(size, math.ceil(len(todo) / max(1, workers))))
    return [
        idx[k : k + size] for idx in by_dir.values() for k in range(0, len(idx), size)
    ]


def move_batch(
    args: argparse.Namespace, items: list[str], triggered_by: str = "ftio"
) -> None:
    """Stage out several regular files of one directory with one cp and one rm.

    Same rules as move_item for each file: skip files already staged and
    unchanged, keep the source with --defer_delete, never unlink a file whose
    copy is not verified. Only for flush units that are files (regex ending in
    a file name), not AMReX-style checkpoint directories: `cp -L` without -r
    refuses a directory, which fails the batch loudly instead of copying half.
    """
    registry = _registry_of(args, triggered_by)
    try:
        _move_batch(args, items, triggered_by)
    finally:
        _update_inflight(registry, items, add=False)


def _move_batch(args: argparse.Namespace, items: list[str], triggered_by: str) -> None:
    flush_log = getattr(args, "flush_log", "")
    keep = keeps_ftio_copies(args) and triggered_by == "ftio"
    copied = copied_registry(flush_log or "") if keep else ""
    done = read_copied(copied) if keep else {}

    # One stat for the whole batch. ctime as well as mtime: GekkoFS reports
    # mtime 0 (see newest_mtime).
    out = preloaded_call(
        args, f"find {' '.join(items)} -maxdepth 0 -type f -printf '%T@ %C@ %s %p\\n'"
    )
    stamp, size = {}, {}
    for line in out.splitlines():
        parts = line.split(" ", 3)
        if len(parts) == 4:
            stamp[parts[3]] = max(float(parts[0]), float(parts[1]))
            size[parts[3]] = int(parts[2])
    missing = [i for i in items if i not in stamp]
    if missing:
        raise RuntimeError(f"not regular files in the mount: {missing}")

    todo = []
    for item in items:
        if files_in_progress.already_flushed(item, stamp[item]) or (
            keep and stamp[item] <= done.get(item, float("-inf"))
        ):
            TRIGGER_LOGGER.info(f"Skipping {item}: already staged and unchanged since")
            continue
        todo.append(item)
    if not todo:
        return

    dst_parent = os.path.dirname(todo[0].replace(args.gkfs_mntdir, args.stage_out_path))
    os.makedirs(dst_parent, exist_ok=True)
    TRIGGER_LOGGER.info(f"Copying {len(todo)} file(s) to {dst_parent}")
    start = time.time()
    preloaded_call(args, f"cp -L {' '.join(todo)} {dst_parent}")
    copy_time = time.time() - start

    # The targets are on the PFS, so plain os.stat verifies them without a
    # GekkoFS client call.
    short = [
        i
        for i in todo
        if not os.path.isfile(d := os.path.join(dst_parent, os.path.basename(i)))
        or os.path.getsize(d) < size[i]
    ]
    if short:
        raise RuntimeError(f"copy incomplete for {short} — sources left in place")

    delete_time = 0.0
    kept = _keeps_source(args, triggered_by)
    if not kept:
        start = time.time()
        preloaded_call(args, f"rm -f {' '.join(todo)}")
        delete_time = time.time() - start
    TRIGGER_LOGGER.info(
        f"Done {len(todo)} file(s): copy {copy_time:.3f} s, "
        + ("delete deferred" if kept else f"delete {delete_time:.3f} s")
    )
    for item in todo:
        dst = os.path.join(dst_parent, os.path.basename(item))
        _write_flush_log(flush_log, item, dst, triggered_by, copy_time, delete_time)
        if keep:
            _record_copied(copied, item, stamp[item])
        files_in_progress.mark_flushed(item, stamp[item])


@contextlib.contextmanager
def _warn_if_slow(step: str, item: str, limit: float = 2.0):
    """Log a step of a worker's bookkeeping that took longer than `limit` seconds.

    Workers sometimes log "Done" and then finish their future a minute later,
    which blocks every flush slot (LAMMPS 64+1, BSC 48759689). This names the step.
    """
    start = time.time()
    yield
    took = time.time() - start
    if took > limit:
        TRIGGER_LOGGER.warning(f"{item}: {step} took {took:.1f} s (pid {os.getpid()})")


def move_item(
    args: argparse.Namespace,
    item: str,
    period: float = 0,
    triggered_by: str = "ftio",
) -> None:
    """
    Stages out a single file if it matches the regex and meets modification time criteria.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        item (str): Name of the file to stage out.
        period (float): Expected I/O period used to derive mtime threshold.
        triggered_by (str): Who initiated the flush — "ftio" or "post_app".
    """
    # Workers sometimes block until the app ends (LAMMPS, BSC 48759689): dump
    # the stack to stderr if this item is still running after 45 s.
    faulthandler.dump_traceback_later(45)
    try:
        # A queued item whose turn comes after the app ended goes back to jit:
        # jit waits (up to 120 s) for everything in the in-flight registry, and
        # its own final pass copies the item anyway. Nek 48871819 had 3590 items
        # queued at app end, so jit sat out the full 120 s.
        flag = getattr(args, "app_start_file", None)
        if triggered_by == "ftio" and flag and not os.path.isfile(flag):
            TRIGGER_LOGGER.info(f"App ended before {item} was copied; left to jit")
            return
        _move_item(args, item, period, triggered_by)
    finally:
        faulthandler.cancel_dump_traceback_later()
        # Also on failure: a failed copy is no longer in flight, and leaving it
        # registered would keep jit from ever staging it out.
        with _warn_if_slow("inflight registry update", item):
            _update_inflight(_registry_of(args, triggered_by), [item], add=False)


def _move_item(
    args: argparse.Namespace,
    item: str,
    period: float = 0,
    triggered_by: str = "ftio",
) -> None:
    fast = False  # fast copy still has an error with the preload

    # threshold = period / 2  # the IO took half the time
    threshold = 0  # already considered in calculation of flush time
    threshold = max(threshold, 5)

    item_time = newest_mtime(args, item)
    modification_time = time.time() - item_time

    # Unlinking an item does not immediately retire its metadata in GekkoFS, so a
    # later listing can still report its files and stage the very same checkpoint
    # a second time (WarpX copied one twice every run). Re-copying it is wasted
    # stage-out bandwidth; skip unless the item actually got newer since.
    if files_in_progress.already_flushed(item, item_time):
        TRIGGER_LOGGER.info(f"Skipping {item}: already staged and unchanged since")
        files_in_progress.mark_done(item)
        return

    # Flush workers are processes, so with --defer_delete the record of what is
    # already on the target lives in the copied registry, not in memory.
    keep = keeps_ftio_copies(args) and triggered_by == "ftio"
    copied = copied_registry(getattr(args, "flush_log", "") or "") if keep else ""
    if keep and item_time <= read_copied(copied).get(item, float("-inf")):
        TRIGGER_LOGGER.info(f"Skipping {item}: already copied (kept) and unchanged since")
        files_in_progress.mark_done(item)
        return

    if args.ignore_mtime or modification_time >= threshold:
        dst = item.replace(args.gkfs_mntdir, args.stage_out_path)
        TRIGGER_LOGGER.info(
            f"Moving {item} → {dst}"
            f" (last modified {modification_time:.3f} s ago > threshold {threshold} s)"
        )
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if fast:
            # Todo: add mode for folder. However this currenlty not used
            fast_chunk_copy_file(args, item, threads=4)
        else:
            copy_file_and_unlink(
                args, item, triggered_by, keep=_keeps_source(args, triggered_by)
            )
        if keep:
            with _warn_if_slow("copied registry update", item):
                _record_copied(copied, item, item_time)
        with _warn_if_slow("mark_flushed", item):
            files_in_progress.mark_flushed(item, item_time)
    else:
        TRIGGER_LOGGER.warning(
            f"Skipping {item}: too new (last modified {modification_time:.3f} s ago < threshold {threshold} s)"
        )
        files_in_progress.mark_failed(item)


def _count_files(args: argparse.Namespace, path: str) -> int:
    """Number of regular files under `path`, or -1 if it cannot be counted."""
    try:
        raw = preloaded_call(args, f"find {path} -type f -printf '.' | wc -c")
        return int(raw.strip().splitlines()[-1])
    except Exception as e:
        TRIGGER_LOGGER.error(f"Could not count files under {path}: {e}")
        return -1


_mount_names_logged = False


def _log_mount_names_once(args: argparse.Namespace) -> None:
    """Log the mount's top-level entry names the first time a recovery fails.

    Recovering from the pre-rename prefix assumes `<item>.temp` is where the data
    still lives. Castro says otherwise and the listing is the only way to see what
    names really exist at flush time. Once per run: the listing is large.
    """
    global _mount_names_logged
    if _mount_names_logged:
        return
    _mount_names_logged = True
    try:
        raw = preloaded_call(args, f"find {args.gkfs_mntdir}")
    except Exception as e:
        TRIGGER_LOGGER.error(f"Could not list {args.gkfs_mntdir}: {e}")
        return
    prefix = f"{args.gkfs_mntdir}/"
    top = sorted(
        {
            p[len(prefix) :].split("/", 1)[0]
            for p in raw.splitlines()
            if p.startswith(prefix)
        }
    )
    TRIGGER_LOGGER.warning(f"mount top-level entries at flush time ({len(top)}): {top}")


def _orphaned_children(args: argparse.Namespace, item: str) -> list[str]:
    """Paths under `item` relative to it, for a directory GekkoFS has renamed.

    `rename` re-keys only the directory entry, so after AMReX moves <chk>.temp/
    to <chk>/ a readdir of <chk> lists the children but every stat on them
    misses -- their metadata still sits under the old name. `find` walks the
    listing without stat'ing, so it still returns the tree; a path that another
    path is nested inside is a directory, everything else is a file.
    """
    try:
        raw = preloaded_call(args, f"find {item}")
    except Exception as e:
        TRIGGER_LOGGER.error(f"Could not list {item}: {e}")
        return []
    paths = [p for p in raw.splitlines() if p.startswith(f"{item}/")]
    files = [p for p in paths if not any(q.startswith(f"{p}/") for q in paths)]
    return [p[len(item) + 1 :] for p in files]


def _copy_tree_parallel(
    args: argparse.Namespace, item: str, dst: str, threads: int
) -> None:
    """Copy every file under `item` to the same relative path under `dst`.

    Every `cp` goes through preloaded_call itself. The earlier one-liner
    `cd <mount> && find . | xargs cp --parents` never worked: preloaded_call
    puts LD_PRELOAD in front of the first command only, so the `cd` builtin ran
    in an un-intercepted shell, failed, and every whole-mount stage-out from
    2026-09-29 burned its retries and left the data behind (LAMMPS/S3D-IO
    "STAGE-OUT INCOMPLETE", ~16 s each).
    """
    raw = preloaded_call(args, f"find {item} -type f -printf '%P\\n'")
    by_dir: dict[str, list[str]] = {}
    for rel in filter(None, raw.splitlines()):
        by_dir.setdefault(os.path.dirname(rel), []).append(rel)
    n_files = sum(len(v) for v in by_dir.values())
    # Batched, not one fork per file: each fork re-initialises the GekkoFS client.
    batch = max(1, math.ceil(n_files / threads))
    cmds = []
    for sub, rels in by_dir.items():
        target = os.path.join(dst, sub)
        os.makedirs(target, exist_ok=True)
        for i in range(0, len(rels), batch):
            srcs = " ".join(f"{item}/{r}" for r in rels[i : i + batch])
            cmds.append(f"cp -L {srcs} -t {target}")
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for future in [pool.submit(preloaded_call, args, c) for c in cmds]:
            future.result()


def copy_file_and_unlink(
    args: argparse.Namespace, item: str, triggered_by: str = "ftio", keep: bool = False
) -> None:
    """
    Copies a file or folder to the stage-out path and removes it from the source.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        item (str): Name of the file or folder to copy and remove.
        triggered_by (str): Who initiated the flush — "ftio" or "post_app".
        keep (bool): Copy only and leave the source in place (--defer_delete).
    """
    flush_log = getattr(args, "flush_log", "")
    # Preserve intermediate directories: copy into the parent of the intended
    # destination so that e.g. .../checkpoints/epoch10 lands at
    # stage_out_path/checkpoints/epoch10, not stage_out_path/epoch10.
    dst = item.replace(args.gkfs_mntdir, args.stage_out_path)
    dst_parent = os.path.dirname(dst)

    # When every file in the mount matches the regex, the flush unit collapses to
    # the mount itself. Then dst *is* stage_out_path and dst_parent is its parent,
    # so `cp -rL <mnt> <dst_parent>` recreated the mount under the stage dir:
    # LAMMPS' last checkpoint landed in <stage>/tarraf_gkfs_mountdir/ while the
    # flush log claimed <stage>/output/. Copy the mount's *contents* instead.
    whole_mount = os.path.normpath(item) == os.path.normpath(args.gkfs_mntdir)
    if whole_mount:
        dst = args.stage_out_path
        src = f"{item}/."
    else:
        src = item
    # One command pair covers files and directories alike. Do not branch on
    # `test -d`: GekkoFS has no real directory inodes, so it answers "not a
    # directory" for every path inside the mount, and an AMReX checkpoint
    # directory would then be copied with `cp -L` -> "omitting directory".
    # `cp -rL` copies a regular file just as well (-L dereferences symlinks so
    # the destination holds real data once the source is unlinked), and
    # `find <item> -type f` matches a regular file by itself.
    #
    # `-delete` unlinks from find itself, so there is no `rm` and no fork per
    # file. Forking is the whole cost here: every fork re-initialises the GekkoFS
    # client. Measured on a 54-file AMReX checkpoint, single-node gkfs:
    #   -exec unlink {} \;   34.15 s  (one fork per file)
    #   -exec rm -f {} +      1.22 s  (one fork in total)
    #   -delete               0.72 s  (no fork at all)
    # `rm -f {} +` remains the fallback: -f tolerates a path a concurrent flush
    # has already removed, and it covers a find without -delete.
    if whole_mount:
        # A single serial `cp -rL` here was the entire stage-out cost once
        # every real correctness bug was fixed (S3D-IO 96+1/124+1,
        # 2026-09-29): the folder-collapse optimisation intentionally
        # bundles many/most-matching files into ONE flush unit (this is
        # correct and expected -- see get_items_to_submit, other apps like
        # nek rely on it), but that made this one `cp` the sole worker
        # regardless of `--parallel_move_threads`, since the executor only
        # ever sees one item to hand out. 165-264s against a ~29-53s app
        # time at 96-124 nodes, vs pfs's ~40s. Parallelize the copy itself
        # instead of changing what gets collapsed: walk the mount's files
        # and hand them to `xargs -P` so multiple `cp` processes actually
        # run concurrently, batched (not one fork per file -- the existing
        # per-file-fork cost measured elsewhere in this file, 34s for 54
        # files, applies here too).
        threads = max(1, int(getattr(args, "parallel_move_threads", 0) or 1))

        def copy() -> None:
            _copy_tree_parallel(args, item, dst, threads)

    else:
        cp_cmd = f"cp -rL {src} {dst_parent}"

        def copy() -> None:
            preloaded_call(args, cp_cmd)

    remove_cmd = f"find {item} -type f -delete"
    fallback_remove_cmd = f"find {item} -type f -exec rm -f {{}} +"

    TRIGGER_LOGGER.info(f"Copying {item} to {dst}")
    n_src = _count_files(args, item)
    start = time.time()
    # Retry the whole attempt (bare name, then the .temp fallback) a few times
    # before giving up. Found 2026-09-24 (Castro job 46252936): 100% of 55
    # checkpoints failed ENOENT on BOTH the bare name AND the .temp fallback,
    # within ~4s of the rename being detected -- too fast to be the documented
    # "readdir lists children under the pre-rename name" staleness case
    # _orphaned_children was built for (that predicts .temp keeps working, and
    # here it does not either). Looks like GekkoFS is dropping metadata for
    # these entries outright under Castro's write pattern (many small
    # Level_0/SD_0_* files from 64 concurrent ranks), not just answering with a
    # stale name -- unverified mechanism, but a short backoff is cheap to try
    # before concluding this needs a GekkoFS-side fix (upstream bug list).
    copy_attempts = int(os.getenv("GLASS_COPY_RETRIES", "3"))
    copy_retry_delay = float(os.getenv("GLASS_COPY_RETRY_DELAY", "3"))
    last_exc: Exception | None = None
    for attempt in range(1, copy_attempts + 1):
        try:
            copy()
            last_exc = None
            break
        except Exception as e:
            last_exc = e
            # A renamed directory keeps its children under the pre-rename name, so
            # `cp` reads the listing and then cannot stat a single entry. The data
            # is intact; reach it through the old prefix. Verified on gkfs: after
            # `mv d.temp d`, `cat d/f` is ENOENT while `cat d.temp/f` still works.
            rel = _orphaned_children(args, item)
            if not rel:
                if attempt < copy_attempts:
                    TRIGGER_LOGGER.warning(
                        f"{item}: attempt {attempt}/{copy_attempts} found no "
                        f"children at all ({e}); retrying in {copy_retry_delay}s"
                    )
                    time.sleep(copy_retry_delay)
                    continue
                raise
            TRIGGER_LOGGER.warning(
                f"{item} lost its children to a rename ({e}); "
                f"copying {len(rel)} file(s) from {item}.temp "
                f"(attempt {attempt}/{copy_attempts})"
            )
            src = f"{item}.temp"
            n_src = len(rel)
            for r in rel:
                os.makedirs(os.path.dirname(f"{dst}/{r}"), exist_ok=True)
            # ponytail: one shell per flush unit, so the command grows with the
            # file count. Chunk it if a checkpoint ever gets near ARG_MAX.
            try:
                preloaded_call(args, "; ".join(f"cp -L {src}/{r} {dst}/{r}" for r in rel))
                last_exc = None
                # `find` cannot reach these either -- the old directory entry is
                # gone from the namespace even though its children still
                # resolve by path.
                remove_cmd = " ".join(["rm", "-f", *(f"{src}/{r}" for r in rel)])
                fallback_remove_cmd = remove_cmd
                break
            except Exception as e2:
                last_exc = e2
                if attempt < copy_attempts:
                    TRIGGER_LOGGER.warning(
                        f"{item}: .temp fallback also failed on attempt "
                        f"{attempt}/{copy_attempts} ({e2}); retrying in "
                        f"{copy_retry_delay}s"
                    )
                    time.sleep(copy_retry_delay)
                    continue
                _log_mount_names_once(args)
    if last_exc is not None:
        raise last_exc
    copy_time = time.time() - start
    TRIGGER_LOGGER.info(f"Finished copying {item} ({copy_time:.3f} s)")

    # A copy that silently moves nothing looks like a very fast flush, and the
    # unlink below would then destroy the only copy. Never unlink unverified.
    n_dst = _count_files(args, dst)
    if n_src < 0 or n_dst < n_src:
        raise RuntimeError(
            f"copy of {item} is incomplete: {n_dst} of {n_src} file(s) reached "
            f"{dst} — source left in place"
        )

    if keep:
        TRIGGER_LOGGER.info(f"Done {item}: copy {copy_time:.3f} s, delete deferred")
        _write_flush_log(flush_log, item, dst, triggered_by, copy_time, 0.0)
        return

    start = time.time()
    TRIGGER_LOGGER.info(f"Removing {item} from source")
    try:
        preloaded_call(args, remove_cmd)
    except Exception as e:
        TRIGGER_LOGGER.error(f"Exception during {remove_cmd}: {e}")
        try:
            preloaded_call(args, fallback_remove_cmd)
        except Exception as e:
            TRIGGER_LOGGER.error(f"Fallback also failed for {fallback_remove_cmd}: {e}")
            # Only now is the item genuinely stuck in the mount. If the fallback
            # cleared it there is nothing left to ignore.
            files_in_progress.put_ignore(args, item)
            TRIGGER_LOGGER.warning(f"Added {item} to ignore queue")

    delete_time = time.time() - start
    TRIGGER_LOGGER.info(
        f"Done {item}: copy {copy_time:.3f} s, delete {delete_time:.3f} s"
    )
    _write_flush_log(flush_log, item, dst, triggered_by, copy_time, delete_time)


# --async_delete: the flush workers only copy; these threads delete what was copied,
# so a delete (as slow as the copy in GekkoFS: LAMMPS 124+1, copy 90 s, delete
# 113 s) never holds a copy slot. They are daemon threads of the trigger process:
# nothing waits for them when the app ends, since the burst buffer goes away with
# the job and the copied registry keeps the final stage-out from copying again.
_delete_queue: queue.Queue = queue.Queue()
_delete_threads: list[threading.Thread] = []
_delete_lock = threading.Lock()


def queue_deletes(args: argparse.Namespace, items: list[str]) -> None:
    """Queue copied items for deletion, starting the delete threads on first use."""
    with _delete_lock:
        if not _delete_threads:
            n = max(1, int(os.getenv("GLASS_DELETE_THREADS", "2")))
            for _ in range(n):
                t = threading.Thread(target=_delete_loop, args=(args,), daemon=True)
                t.start()
                _delete_threads.append(t)
    _delete_queue.put(list(items))


def _delete_loop(args: argparse.Namespace) -> None:
    while True:
        items = _delete_queue.get()
        try:
            delete_copied(args, items)
        except Exception as e:
            TRIGGER_LOGGER.error(f"Async delete of {items} failed: {e}")
        finally:
            _delete_queue.task_done()


def delete_copied(args: argparse.Namespace, items: list[str]) -> None:
    """Delete the files of `items` that are unchanged since FTIO copied them.

    The app may rewrite a name after its copy (restart files alternate names); a
    file whose time stamp is newer than the copied registry's is left alone.
    """
    flush_log = getattr(args, "flush_log", "") or ""
    copied = read_copied(copied_registry(flush_log))
    items = [i for i in items if i in copied]
    if not items:
        return
    start = time.time()
    out = preloaded_call(args, f"find {' '.join(items)} -type f -printf '%T@ %C@ %p\\n'")
    newest: dict[str, float] = {}
    files: dict[str, list[str]] = {}
    for line in out.splitlines():
        parts = line.split(" ", 2)
        if len(parts) != 3:
            continue
        path = parts[2]
        item = next((i for i in items if path == i or path.startswith(f"{i}/")), None)
        if item is None:
            continue
        stamp = max(float(parts[0]), float(parts[1]))
        newest[item] = max(newest.get(item, float("-inf")), stamp)
        files.setdefault(item, []).append(path)
    todo = [f for i in files if newest[i] <= copied[i] for f in files[i]]
    changed = [i for i in files if newest[i] > copied[i]]
    if changed:
        TRIGGER_LOGGER.info(f"Not deleting {changed}: changed since their copy")
    if todo:
        preloaded_call(args, f"rm -f {' '.join(todo)}")
    TRIGGER_LOGGER.info(
        f"Async delete: {len(todo)} file(s) of {len(files) - len(changed)} item(s) "
        f"in {time.time() - start:.3f} s"
    )


def delete_items(args: argparse.Namespace, items: list[str]) -> None:
    """
    Deletes a list of files or folders from the source.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        items (list[str]): List of file or folder paths to delete.
    """
    for item in items:
        start = time.time()
        TRIGGER_LOGGER.info(f"Removing {item}")

        # Choose deletion command based on type
        if "." in item.split("/")[-1]:  # assume file
            remove_cmd = f"unlink {item}"
        else:  # assume folder
            remove_cmd = f"find {item} -type f -exec unlink {{}} \\; && rm -rf {item}"

        try:
            preloaded_call(args, remove_cmd)
            elapsed = time.time() - start
            TRIGGER_LOGGER.info(f"Removed {item} in {elapsed:.2f} s")

        except Exception as e:
            TRIGGER_LOGGER.error(f"Exception during deletion of {item}: {e}")
            try:
                # fallback: try file-only unlink for directories
                remove_cmd = f"find {item} -type f -exec unlink {{}} \\;"
                preloaded_call(args, remove_cmd)
            except Exception as e2:
                TRIGGER_LOGGER.error(f"Fallback deletion also failed for {item}: {e2}")
                files_in_progress.put_ignore(args, item)
                TRIGGER_LOGGER.warning(f"Added {item} to ignore queue")


def _list_with_retry(
    args: argparse.Namespace, call: str, attempts: int = 20, delay: float = 5.0
) -> str:
    """Run a listing command, retrying while GekkoFS reports the mount busy.

    A flush in flight makes the daemon answer EBUSY to a concurrent listing. The
    condition clears on its own once the other client is done, so back off and
    retry rather than letting the caller abort.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        call (str): The listing command to run under the GekkoFS preload.
        attempts (int): How many times to try before giving up.
        delay (float): Seconds to wait between attempts.

    Returns:
        str: Output of the listing command.

    Raises:
        Exception: The last error, if every attempt failed.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return preloaded_call(args, call)
        except Exception as e:
            last = e
            if attempt < attempts:
                TRIGGER_LOGGER.warning(
                    f"Listing the mount failed (attempt {attempt}/{attempts}),"
                    f" retrying in {delay:.0f} s: {e}"
                )
                time.sleep(delay)
    raise last  # type: ignore[misc]


def get_files(args: argparse.Namespace) -> list[str]:
    """
    Retrieves a list of files from the GekkoFS mount directory.

    Args:
        args (argparse.Namespace): Parsed command line arguments.

    Returns:
        list[str]: List of file paths.
    """
    try:
        # Ask find for regular files only. The old `"." in item` heuristic
        # dropped every dot-free path, which silently discarded AMReX
        # checkpoints (Castro/WarpX) whose files live under dot-free directory
        # names (e.g. <mnt>/sedov_3d_sph_chk00010/Header, .../Level_0/Cell_D_*).
        #
        # Retry: while another client is mid-flush the daemon can answer EBUSY
        # ("Device or resource busy"). That is transient, but an unhandled raise
        # here aborts the whole post-app stage-out and any checkpoint still in the
        # mount is lost with it -- exactly how WarpX's chk000085 disappeared.
        files = _list_with_retry(args, f"find {args.gkfs_mntdir} -type f")
        if isinstance(files, str):
            files = files.strip().splitlines()
        files = [item for item in files if item.strip()]
        if args.debug:
            TRIGGER_LOGGER.debug(f"Found files: {files}")

    except Exception as e:
        if args.debug:
            TRIGGER_LOGGER.error(f"Error listing files: {e}")

        try:
            files = _list_with_retry(args, f"ls -R {args.gkfs_mntdir}")
        except Exception as e2:
            # Both listing methods exhausted their retries -- a saturated daemon,
            # not a one-off EBUSY. Raising here used to kill move_files_os() (and
            # with it the whole FTIO-trigger or post-app stage-out), silently
            # losing everything still in the mount. Degrade to "nothing to move
            # this cycle" instead: the FTIO-trigger path gets another chance on
            # the next flush, and the post-app sweep already retried for
            # attempts*delay seconds (100 s) before giving up here.
            TRIGGER_LOGGER.error(
                f"Mount listing failed after both find and ls -R retries: {e2}"
            )
            files = []

        if files:
            files = files.splitlines()
            files = [f for f in files if "LIBGKFS" not in f]
            # Drop blank separators and the "directory:" header lines that
            # `ls -R` emits, keeping the file entries (dot-free names included).
            files = [
                f"{args.gkfs_mntdir}/{item}"
                for item in files
                if item.strip() and not item.rstrip().endswith(":")
            ]

    if files:
        return files
    else:
        return []


def write_chunk(
    mmapped_file: mmap.mmap,
    dst: str,
    start: int,
    end: int,
    ld_preload: str = "",
) -> None:
    """
    Writes a chunk of the file to the destination using memory mapping.

    Args:
        mmapped_file (mmap.mmap): Memory-mapped file object.
        dst (str): Destination file path.
        start (int): Start byte of the chunk.
        end (int): End byte of the chunk.
        ld_preload (str, optional): LD_PRELOAD environment variable. Defaults to None.
    """
    # Ensure the LD_PRELOAD is set in the thread environment
    if ld_preload:
        os.environ["LD_PRELOAD"] = str(ld_preload)

    with open(dst, "r+b") as fdst:
        fdst.seek(start)
        fdst.write(mmapped_file[start:end])


def copy_metadata(src: str, dst: str, ld_preload: str = None) -> None:
    """
    Copies metadata (permissions and timestamps) from the source to the destination file.

    Args:
        src (str): Source file path.
        dst (str): Destination file path.
        ld_preload (str, optional): LD_PRELOAD environment variable. Defaults to None.
    """
    # Ensure the LD_PRELOAD is set in the current environment before performing metadata copy
    if ld_preload:
        os.environ["LD_PRELOAD"] = str(ld_preload)

    # Get the current metadata of the source file
    stat_info = os.stat(src)

    # Set the metadata on the destination file (timestamps and permissions)
    os.utime(
        dst, (stat_info.st_atime, stat_info.st_mtime)
    )  # Access and modification times
    os.chmod(dst, stat_info.st_mode)  # File permissions


def fast_chunk_copy_file(
    args: argparse.Namespace, file_name: str, threads: int = 4
) -> None:
    """
    Copies a single file in parallel using multiple threads.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        file_name (str): Name of the file to copy.
        threads (int, optional): Number of threads to use. Defaults to 4.
    """
    src = file_name
    dst = f"{args.stage_out_path}/{file_name}"  # Corrected dst path
    os.environ["LIBGKFS_HOSTS_FILE"] = str(args.host_file)
    os.environ["LD_PRELOAD"] = str(args.ld_preload) if args.ld_preload else ""

    # Get file size using open() to avoid potential issues with os.path.getsize()
    with open(src, "rb") as fsrc:
        fsrc.seek(0, os.SEEK_END)
        file_size = fsrc.tell()  # This retrieves the file size

    # Memory-mapped file for reading (this will use LD_PRELOAD)
    with open(src, "rb") as fsrc:
        mmapped_file = mmap.mmap(fsrc.fileno(), 0, access=mmap.ACCESS_READ)

    # Create an empty file at destination with the same size
    with open(dst, "wb") as fdst:
        fdst.write(b"\0" * file_size)

    # Split file into chunks for each thread
    chunk_size = math.ceil(file_size / threads)
    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = []
        for i in range(threads):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, file_size)
            futures.append(
                executor.submit(
                    write_chunk, mmapped_file, dst, start, end, args.ld_preload
                )
            )

        # Wait for all threads to finish
        for future in futures:
            future.result()

    # Copy metadata using os.utime and os.chmod (these system calls will be affected by LD_PRELOAD)
    copy_metadata(src, dst, args.ld_preload)


def jit_move(settings: JitSettings, exclude: list[str] | None = None) -> None:
    """
    Moves files based on JitSettings configuration.

    Args:
        settings (JitSettings): JIT settings for file staging.
        exclude (list[str], optional): Items FTIO is still copying; left untouched.
    """
    # Prepare argument list based on JitSettings
    args = [
        "--stage_out_path",
        str(settings.stage_out_path),
        "--stage_in_path",
        str(settings.stage_in_path),
        "--ld_preload",
        str(settings.gkfs_intercept),
        "--host_file",
        str(settings.gkfs_hostfile),
        "--gkfs_mntdir",
        str(settings.gkfs_mntdir),
        "--ignore_mtime",
        "--flush_call",
        str(settings.flush_call),
    ]
    if settings.regex_match:
        args += ["--regex", f"{str(settings.regex_match)}"]

    if settings.parallel_move_threads > 0:
        args += ["--parallel_move_threads", f"{str(settings.parallel_move_threads)}"]

    if settings.flush_batch > 0:
        args += ["--flush_batch", str(settings.flush_batch)]

    if settings.debug_lvl > 0:
        args += ["--debug"]

    if settings.fuse:
        args += ["--node", f"{str(settings.single_node)}"]

    if settings.flush_log:
        args += ["--flush_log", str(settings.flush_log)]

    if settings.stage_out_keep:
        args += ["--keep_source"]

    if settings.stage_out_all_nodes:
        args += [
            "--all_nodes",
            str(settings.app_nodes),
            "--srun_nodes",
            f"--jobid={settings.job_id} {settings.app_nodes_command}",
            "--tasks_per_node",
            str(settings.stage_out_tasks_per_node),
        ]

    # Define CLI parser
    parser = argparse.ArgumentParser(
        description="Data staging arguments", prog="file_mover"
    )

    parser.add_argument(
        "--stage_out_path",
        type=str,
        help="Cargo stage out path",
        default="/lustre/project/nhr-admire/tarraf/stage-out",
    )
    parser.add_argument(
        "--stage_in_path",
        type=str,
        help="Cargo stage in path",
        default="/lustre/project/nhr-admire/tarraf/stage-in",
    )
    parser.add_argument(
        "--regex",
        type=str,
        default=None,
        help="Files that match the regex expression are ignored during stage out",
    )
    parser.add_argument(
        "--ld_preload",
        type=str,
        default=None,
        help="LD_PRELOAD call to GekkoFs file.",
    )
    parser.add_argument(
        "--host_file", type=str, default=None, help="Hostfile for GekkoFs."
    )
    parser.add_argument(
        "--gkfs_mntdir",
        type=str,
        default=None,
        help="Mount directory for GekkoFs.",
    )
    parser.add_argument("--ignore_mtime", action="store_true", default=True)
    parser.add_argument("--parallel_move_threads", type=int, default=1)
    parser.add_argument(
        "--flush_batch",
        type=int,
        default=0,
        help="Copy up to this many files of one directory per cp call (0: one each).",
    )
    parser.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help="Debug flag",
        default=False,
    )
    parser.add_argument(
        "--handle_new_prediction",
        dest="handle_new_prediction",
        help="Adaptive flag for flushing",
        default="cancel",
        choices={"skip", "cancel", ""},
    )

    parser.add_argument(
        "--strategy",
        type=str,
        choices=["flush", "job_end", "buffer_size", "on_close"],
        default="flush",
        help="Flushing strategy: 'flush' (immediate), 'job_end' (wait until job finishes), 'buffer_size' (flush after reaching given size), or 'on_close' (copy each file once it stops changing, no FTIO trigger).",
    )
    parser.add_argument(
        "--job_time",
        type=int,
        default=0,
        help="Time in seconds required for strategy 'job_end'.",
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=0,
        help="Buffer size in bytes required for strategy 'buffer_size'.",
    )
    parser.add_argument(
        "--flush_call",
        type=str,
        choices=["cp", "tar"],
        default="cp",
        help="Flushing method: 'cp' to copy files or 'tar' to compress them.",
    )

    parser.add_argument(
        "--node",
        type=str,
        default=None,
        help="single node to flush with srun if fuse is set",
    )
    parser.add_argument(
        "--flush_log",
        type=str,
        default="",
        help="Path to the flush log file.",
    )

    parser.add_argument(
        "--keep_source",
        action="store_true",
        default=False,
        help="Final stage-out copies only; the burst buffer goes away with the job.",
    )
    parser.add_argument(
        "--all_nodes",
        type=int,
        default=0,
        help="Copy the final stage-out from this many app nodes at once (0: FTIO node).",
    )
    parser.add_argument(
        "--srun_nodes", type=str, default="", help="srun job and node list options."
    )
    parser.add_argument("--tasks_per_node", type=int, default=4)

    # Parse and call mover
    parsed_args = parser.parse_args(args)
    parsed_args.exclude = list(exclude or [])

    if not settings.dry_run:
        move_files_os(parsed_args, triggered_by="post_app")
