"""Automated background scheduler for periodic news ingestion, notification dispatch, and indexing."""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.news_collector import ingest_all
from modules.notifications import trigger_notifications_for_articles
from modules.storage import read_json, write_json

logger = logging.getLogger("news_assistant.scheduler")


class NewsAssistantScheduler:
    """Thread-safe background scheduler for automated ingestion and notification workflows."""

    def __init__(
        self,
        interval_seconds: int = 3600,
        run_notifications: bool = True,
        max_errors_consecutive: int = 5,
    ) -> None:
        self.interval_seconds = max(1, interval_seconds)
        self.run_notifications = run_notifications
        self.max_errors_consecutive = max_errors_consecutive
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._consecutive_errors = 0
        self._last_run_timestamp: str | None = None
        self._total_runs = 0
        self._total_added_articles = 0
        self._total_dispatched_notifications = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run_pass(self) -> dict[str, Any]:
        """Execute a single atomic pass of news ingestion and notification dispatch."""
        pass_start = datetime.now(timezone.utc)
        start_iso = pass_start.isoformat()
        errors: list[str] = []
        ingest_result: dict[str, Any] = {"fetched": 0, "added": 0, "errors": []}
        notif_dispatched: list[dict[str, Any]] = []

        # 1. Ingestion Pass
        try:
            ingest_result = ingest_all()
            if ingest_result.get("errors"):
                errors.extend(ingest_result["errors"])
        except Exception as exc:
            err_msg = f"Ingestion error: {exc}"
            logger.error(err_msg)
            errors.append(err_msg)

        # 2. Notification Dispatch Pass
        if self.run_notifications:
            try:
                users = read_json("users.json", [])
                articles = read_json("articles.json", [])
                # Evaluate notifications on recently added or fresh articles
                candidates = articles[: max(30, ingest_result.get("added", 0) * 2)]
                notif_dispatched = trigger_notifications_for_articles(
                    articles=candidates,
                    users=users,
                    max_age_hours=24.0,
                    persist=True,
                )
            except Exception as exc:
                err_msg = f"Notification dispatch error: {exc}"
                logger.error(err_msg)
                errors.append(err_msg)

        duration_sec = round((datetime.now(timezone.utc) - pass_start).total_seconds(), 3)
        status = "SUCCESS" if not errors else ("PARTIAL_FAILURE" if ingest_result.get("added", 0) > 0 else "FAILURE")

        pass_summary = {
            "timestamp": start_iso,
            "status": status,
            "duration_sec": duration_sec,
            "fetched_articles": ingest_result.get("fetched", 0),
            "added_articles": ingest_result.get("added", 0),
            "dispatched_notifications": len(notif_dispatched),
            "errors": errors,
        }

        # Update telemetry
        self._total_runs += 1
        self._total_added_articles += ingest_result.get("added", 0)
        self._total_dispatched_notifications += len(notif_dispatched)
        self._last_run_timestamp = start_iso

        if errors and status == "FAILURE":
            self._consecutive_errors += 1
        else:
            self._consecutive_errors = 0

        # Log pass record
        try:
            scheduler_log = read_json("scheduler_log.json", [])
            scheduler_log.append(pass_summary)
            write_json("scheduler_log.json", scheduler_log[-100:])
        except Exception as exc:
            logger.warning(f"Failed to persist scheduler log: {exc}")

        return pass_summary

    def start(self) -> None:
        """Start the background scheduling loop thread."""
        if self.is_running:
            logger.warning("Scheduler is already running.")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="NewsSchedulerThread")
        self._thread.start()
        logger.info(f"Background scheduler started (interval: {self.interval_seconds}s).")

    def stop(self, timeout: float = 5.0) -> None:
        """Signal scheduler thread to stop and wait for termination."""
        if not self.is_running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        logger.info("Background scheduler stopped.")

    def _worker_loop(self) -> None:
        """Continuous background execution loop."""
        while not self._stop_event.is_set():
            try:
                self.run_pass()
            except Exception as exc:
                logger.critical(f"Unhandled error in scheduler loop: {exc}")
                self._consecutive_errors += 1

            if self._consecutive_errors >= self.max_errors_consecutive:
                logger.critical(f"Scheduler paused: {self._consecutive_errors} consecutive failures.")
                break

            # Sleep in small slices to respond promptly to stop_event
            elapsed = 0
            while elapsed < self.interval_seconds and not self._stop_event.is_set():
                time.sleep(min(1.0, self.interval_seconds - elapsed))
                elapsed += 1

    def get_status(self) -> dict[str, Any]:
        """Return live health and operational status."""
        return {
            "is_running": self.is_running,
            "interval_seconds": self.interval_seconds,
            "total_runs": self._total_runs,
            "total_added_articles": self._total_added_articles,
            "total_dispatched_notifications": self._total_dispatched_notifications,
            "last_run_timestamp": self._last_run_timestamp,
            "consecutive_errors": self._consecutive_errors,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="News Assistant Background Scheduler")
    parser.add_argument("--run-once", action="store_true", help="Execute a single pass and exit")
    parser.add_argument("--interval", type=int, default=3600, help="Interval between runs in seconds (default: 3600)")
    parser.add_argument("--no-notifications", action="store_true", help="Skip notification dispatch")
    args = parser.parse_args()

    scheduler = NewsAssistantScheduler(
        interval_seconds=args.interval,
        run_notifications=not args.no_notifications,
    )

    if args.run_once:
        print("[*] Executing single scheduled pass...")
        res = scheduler.run_pass()
        print(f"[+] Done in {res['duration_sec']}s: Added {res['added_articles']} articles, dispatched {res['dispatched_notifications']} notifications. Status: {res['status']}")
        if res["errors"]:
            print(f"Warnings/Errors: {res['errors']}")
        return

    print(f"[*] Starting News Assistant Scheduler (interval: {args.interval}s). Press Ctrl+C to stop.")
    scheduler.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[*] Stopping scheduler...")
        scheduler.stop()
        print("[+] Scheduler stopped gracefully.")


if __name__ == "__main__":
    main()

