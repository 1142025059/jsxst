"""Background parsing worker process.

Usage:
    python -m app.worker                 # run forever
    python -m app.worker --once          # claim/process one job, then exit

One worker process runs an asyncio event loop and may keep up to
``JSXST_WORKER_CONCURRENCY`` parsing runs active at the same time.  The existing
strategy pipelines are synchronous (blocking HTTP clients + local image work), so
each claimed run is offloaded to a dedicated thread pool.  That keeps the event
loop responsive for claiming jobs, heartbeats and shutdown while remote waits for
different runs overlap inside one process.

Multiple worker processes may still run against the same queue.  The queue claim
is atomic, so each parsing run is handed to at most one worker at a time.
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
) -> None:
    """Run one claimed job in the executor while heartbeating from the event loop."""
    log(f"claimed run_id={run_id}")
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
    run_executor = ThreadPoolExecutor(max_workers=slots, thread_name_prefix="jsxst-run")
    active: set[asyncio.Task] = set()
    last_recover = 0.0
    recover_interval = max(30.0, WORKER_POLL_SECONDS * 10)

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

            # Fill all free run slots before waiting; this is what allows one
            # worker process to wait on many remote calls concurrently.
            while len(active) < slots and not stop_event.is_set():
                try:
                    run_id = await asyncio.to_thread(queue.claim_next, worker_id)
                except Exception as exc:
                    log(f"queue error: {exc}")
                    if once:
                        return 1
                    break
                if run_id is None:
                    break

                task = asyncio.create_task(
                    _process_claimed_run(run_id, worker_id, queue, run_executor)
                )
                active.add(task)
                task.add_done_callback(active.discard)
                if once:
                    break

            if once:
                if not active:
                    log("no queued runs")
                    return 0
                await asyncio.gather(*list(active))
                return 0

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

        if active:
            log(f"stopping; waiting for {len(active)} active run(s)")
            await asyncio.gather(*list(active), return_exceptions=True)
        return 0
    finally:
        run_executor.shutdown(wait=True)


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
        f"concurrency={1 if once else concurrency}"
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