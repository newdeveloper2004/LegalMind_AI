"""Resumable progress tracking backed by a CSV file."""

import csv
import os
from datetime import datetime

FIELDS = ["url", "status", "timestamp", "error_message"]
VALID_STATUSES = {"success", "failed", "skipped"}


class ProgressTracker:
    def __init__(self, progress_file, save_every=10):
        self.progress_file = progress_file
        self.save_every = save_every
        self._rows = {}            # url -> full row dict
        self._unsaved = 0
        self.progress = self.load_progress()
        if self.progress:
            done = sum(1 for s in self.progress.values() if s == "success")
            print(f"Resuming from previous session: {done} URLs already completed")

    def load_progress(self):
        """Read the progress CSV and return {url: status}."""
        if not os.path.exists(self.progress_file):
            return {}
        with open(self.progress_file, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                url = row.get("url")
                if url:
                    self._rows[url] = {k: row.get(k, "") for k in FIELDS}
        return {url: row["status"] for url, row in self._rows.items()}

    def is_completed(self, url):
        return self.progress.get(url) == "success"

    def mark_completed(self, url, status="success", error=None):
        if status not in VALID_STATUSES:
            raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}")
        self.progress[url] = status
        self._rows[url] = {
            "url": url,
            "status": status,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "error_message": "" if error is None else str(error)[:500],
        }
        self._unsaved += 1
        if self._unsaved >= self.save_every:
            self.save_progress()

    def save_progress(self):
        parent = os.path.dirname(self.progress_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = self.progress_file + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self._rows.values())
        os.replace(tmp, self.progress_file)
        self._unsaved = 0

    def get_stats(self):
        stats = {"success": 0, "failed": 0, "skipped": 0}
        for status in self.progress.values():
            if status in stats:
                stats[status] += 1
        return stats
