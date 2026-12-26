"""Background parsing worker process.

Usage:
    python -m app.worker                 # run forever
    python -m app.worker --once          # claim/process one job, then exit

One worker process runs an asyncio event loop.  Workflow/general runs use a
bounded thread pool of ``JSXST_WORKER_CONCURRENCY`` slots, while Tencent async
question-split runs have an isolated lane with fixed serial concurrency (1).
This keeps the workflow concurrency unchanged while preventing overlapping
Tencent async jobs, which can return silently incomplete/duplicated results.

The existing strategy pipelines are synchronous (blocking HTTP clients + local
image work), so each claimed run is offloaded to its lane's thread pool.  That
keeps the event loop responsive for claiming jobs, heartbeats and shutdown.

Multiple worker processes may still run against the same queue.  The queue claim
is atomic, and Tencent claim is globally guarded at the database level so only
one Tencent run can be running across all worker processes.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .config import (
    TENCENT_WORKER_CONCURRENCY,
    WORKER_CONCURRENCY,
    WORKER_HEARTBEAT_SECONDS,
    WORKER_MAX_ATTEMPTS,
    WORKER_POLL_SECONDS,
    WORKER_STALE_SECONDS,
    ensure_dirs,
    ensure_runtime_env,
)
from .db import init_db
from .job_queue import JobQueue, get_job_queue
from .runner import process_run


def log(message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [worker] {message}", flush=True)


def _default_worker_id() -> str:
    configured = os.environ.get("JSXST_WORKER_ID", "").strip()
    if configured:
        return configured
    return f"{socket.gethostname()}-{os.getpid()}"


async def _heartbeat_loop(queue: JobQueue, run_id: int, worker_id: str, stop_evt: asyncio.Event) -> None:
    """Refresh the lease periodically without blocking the event loop."""
    while not stop_evt.is_set():
        try:
            await asyncio.wait_for(stop_evt.wait(), timeout=WORKER_HEARTBEAT_SECONDS)
            return
        except asyncio.TimeoutError:
            pass
        try:
            ok = await asyncio.to_thread(queue.heartbeat, run_id, worker_id)
            if not ok:
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log(f"heartbeat error run_id={run_id}: {exc}")


async def _process_claimed_run(
    run_id: int,
    worker_id: str,
    queue: JobQueue,
    run_executor: ThreadPoolExecutor,
    lane: str = "run",
) -> None:
    """Run one claimed job in the executor while heartbeating from the event loop."""
    log(f"claimed run_id={run_id} lane={lane}")
    hb_stop = asyncio.Event()
    hb_task = asyncio.create_task(_heartbeat_loop(queue, run_id, worker_id, hb_stop))
    started = time.perf_counter()
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(run_executor, process_run, run_id)
        log(f"finished run_id={run_id} in {time.perf_counter() - started:.1f}s")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log(f"worker exception run_id={run_id}: {exc}")
        try:
            await asyncio.to_thread(
                queue.mark_failed, run_id, worker_id, f"worker exception: {exc}"
            )
        except Exception as mark_exc:
            log(f"mark_failed error run_id={run_id}: {mark_exc}")
    finally:
        hb_stop.set()
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb_task


async def _serve(
    worker_id: str,
    queue: JobQueue,
    stop_event: asyncio.Event,
    concurrency: int,
    once: bool = False,
) -> int:
    slots = 1 if once else max(1, concurrency)
    tencent_slots = 1 if once else TENCENT_WORKER_CONCURRENCY
    general_executor = ThreadPoolExecutor(max_workers=slots, thread_name_prefix="jsxst-run")
    tencent_executor = ThreadPoolExecutor(max_workers=tencent_slots, thread_name_prefix="jsxst-tencent")
    active_general: set[asyncio.Task] = set()
    active_tencent: set[asyncio.Task] = set()
    last_recover = 0.0
    recover_interval = max(30.0, WORKER_POLL_SECONDS * 10)

    def start_run(
        run_id: int,
        executor: ThreadPoolExecutor,
        bucket: set[asyncio.Task],
        lane: str,
    ) -> None:
        task = asyncio.create_task(
            _process_claimed_run(run_id, worker_id, queue, executor, lane)
        )
        bucket.add(task)
        task.add_done_callback(bucket.discard)

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now - last_recover >= recover_interval:
                last_recover = now
                try:
                    recovered = await asyncio.to_thread(
                        queue.recover_stale, WORKER_STALE_SECONDS, WORKER_MAX_ATTEMPTS
                    )
                    if recovered:
                        log(f"recovered {recovered} stale run(s)")
                except Exception as exc:
                    log(f"queue recover error: {exc}")

            if once:
                try:
                    run_id = await asyncio.to_thread(queue.claim_next, worker_id)
                except Exception as exc:
                    log(f"queue error: {exc}")
                    return 1
                if run_id is None:
                    log("no queued runs")
                    return 0
                start_run(run_id, general_executor, active_general, "once")
                await asyncio.gather(*list(active_general))
                return 0

            # Tencent lane: max 1 in-flight job; other tencent runs stay queued
            # and never consume workflow/general slots or block workflow claims.
            if len(active_tencent) < TENCENT_WORKER_CONCURRENCY and not stop_event.is_set():
                try:
                    run_id = await asyncio.to_thread(
                        queue.claim_next, worker_id, "tencent_async", ()
                    )
                except Exception as exc:
                    log(f"queue error (tencent lane): {exc}")
                    run_id = None
                if run_id is not None:
                    start_run(run_id, tencent_executor, active_tencent, "tencent")

            # Workflow/general lane: keeps the existing JSXST_WORKER_CONCURRENCY.
            while len(active_general) < slots and not stop_event.is_set():
                try:
                    run_id = await asyncio.to_thread(
                        queue.claim_next, worker_id, None, ("tencent_async",)
                    )
                except Exception as exc:
                    log(f"queue error (workflow lane): {exc}")
                    break
                if run_id is None:
                    break
                start_run(run_id, general_executor, active_general, "workflow")

            active = active_general | active_tencent
            if not active:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=WORKER_POLL_SECONDS)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.wait(
                    active,
                    timeout=WORKER_POLL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )

        active = active_general | active_tencent
        if active:
            log(f"stopping; waiting for {len(active)} active run(s)")
            await asyncio.gather(*list(active), return_exceptions=True)
        return 0
    finally:
        general_executor.shutdown(wait=True)
        tencent_executor.shutdown(wait=True)


async def _run_cli(worker_id: str, queue: JobQueue, concurrency: int, once: bool) -> int:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _stop(_signum, _frame):
        try:
            loop.call_soon_threadsafe(stop_event.set)
        except RuntimeError:
            pass

    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _stop)
            except Exception:
                pass

    log(
        f"started id={worker_id} queue=sqlite poll={WORKER_POLL_SECONDS}s "
        f"concurrency={1 if once else concurrency} "
        f"workflow_concurrency={1 if once else concurrency} "
        f"tencent_concurrency={1}"
    )
    return await _serve(worker_id, queue, stop_event, concurrency, once=once)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="jsxst parsing worker")
    parser.add_argument("--once", action="store_true", help="process one queued job then exit")
    parser.add_argument("--worker-id", default="", help="stable worker identifier")
    args = parser.parse_args(argv)

    ensure_runtime_env()
    ensure_dirs()
    init_db()
    queue = get_job_queue()
    worker_id = args.worker_id or _default_worker_id()

    try:
        return asyncio.run(_run_cli(worker_id, queue, WORKER_CONCURRENCY, args.once))
    except KeyboardInterrupt:
        log("stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())