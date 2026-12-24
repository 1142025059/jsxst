"""Background parsing worker process.

Usage:
    python -m app.worker                 # run forever
    python -m app.worker --once          # claim/process one job, then exit

Multiple worker processes may run against the same queue.  The queue claim is
atomic, so each parsing run is handed to at most one worker at a time.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import threading
import time
from datetime import datetime

from .config import (
    WORKER_HEARTBEAT_SECONDS,
    WORKER_MAX_ATTEMPTS,
    WORKER_POLL_SECONDS,
    WORKER_STALE_SECONDS,
    ensure_dirs,
    ensure_runtime_env,
)
from .db import init_db
from .job_queue import get_job_queue
from .runner import process_run


def log(message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [worker] {message}", flush=True)


def _default_worker_id() -> str:
    configured = os.environ.get("JSXST_WORKER_ID", "").strip()
    if configured:
        return configured
    return f"{socket.gethostname()}-{os.getpid()}"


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
    stop_event = threading.Event()

    def _stop(_signum, _frame):
        stop_event.set()

    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _stop)
            except Exception:
                pass

    log(f"started id={worker_id} queue=sqlite poll={WORKER_POLL_SECONDS}s")
    while not stop_event.is_set():
        try:
            recovered = queue.recover_stale(WORKER_STALE_SECONDS, WORKER_MAX_ATTEMPTS)
            if recovered:
                log(f"recovered {recovered} stale run(s)")
            run_id = queue.claim_next(worker_id)
        except Exception as exc:
            log(f"queue error: {exc}")
            if args.once:
                return 1
            stop_event.wait(WORKER_POLL_SECONDS)
            continue

        if run_id is None:
            if args.once:
                log("no queued runs")
                return 0
            stop_event.wait(WORKER_POLL_SECONDS)
            continue

        log(f"claimed run_id={run_id}")
        hb_stop = threading.Event()

        def _heartbeat_loop() -> None:
            while not hb_stop.wait(WORKER_HEARTBEAT_SECONDS):
                try:
                    if not queue.heartbeat(run_id, worker_id):
                        break
                except Exception as exc:
                    log(f"heartbeat error run_id={run_id}: {exc}")

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        hb_thread.start()
        started = time.perf_counter()
        try:
            process_run(run_id)
            log(f"finished run_id={run_id} in {time.perf_counter() - started:.1f}s")
        except Exception as exc:
            log(f"worker exception run_id={run_id}: {exc}")
            try:
                queue.mark_failed(run_id, worker_id, f"worker exception: {exc}")
            except Exception as mark_exc:
                log(f"mark_failed error run_id={run_id}: {mark_exc}")
        finally:
            hb_stop.set()
            hb_thread.join(timeout=2)
        if args.once:
            return 0
    log("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())