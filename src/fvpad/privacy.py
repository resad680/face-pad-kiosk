"""F5 privacy by design: encrypted embeddings only, 'delete my data', minimal event log."""
import base64
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet

from .utils import ensure_dir

KEY_ENV = "FVPAD_KEY"
LOG_FIELDS = ["user_id", "timestamp", "match_score", "liveness_score", "decision"]


def get_key(session_only):
    """Session mode: ephemeral key (data unrecoverable after exit). Persistent mode: key from env."""
    if session_only:
        return Fernet.generate_key()
    key = os.environ.get(KEY_ENV)
    if not key:
        raise RuntimeError(f"Persistent mode needs an encryption key in ${KEY_ENV} "
                           f"(create one with `python cli.py keygen`).")
    return key.encode()


class EncryptedGallery:
    """Only embeddings + an ID are kept - never images. At rest the whole store is Fernet-encrypted;
    with path=None nothing is written to disk at all."""

    def __init__(self, key, path=None):
        self.f = Fernet(key)
        self.path = Path(path) if path else None
        self._data = {}
        if self.path and self.path.exists():
            obj = json.loads(self.f.decrypt(self.path.read_bytes()))
            self._data = {k: [np.frombuffer(base64.b64decode(e), np.float32).copy() for e in v]
                          for k, v in obj.items()}

    def save(self):
        if not self.path:
            return
        obj = {k: [base64.b64encode(e.astype(np.float32).tobytes()).decode() for e in v]
               for k, v in self._data.items()}
        ensure_dir(self.path.parent)
        self.path.write_bytes(self.f.encrypt(json.dumps(obj).encode()))

    def enroll(self, user_id, emb):
        self._data.setdefault(user_id, []).append(np.asarray(emb, np.float32))
        self.save()

    def delete(self, user_id):
        existed = self._data.pop(user_id, None) is not None
        self.save()
        return existed

    def ids(self):
        return sorted(self._data)

    def matrix(self):
        labels, rows = [], []
        for k, v in self._data.items():
            for e in v:
                labels.append(k)
                rows.append(e)
        if not rows:
            return np.array([]), np.zeros((0, 512), np.float32)
        return np.array(labels), np.stack(rows)

    def wipe(self):
        self._data = {}
        if self.path and self.path.exists():
            self.path.unlink()


class EventLog:
    """Stores IDs, timestamps and scores only."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.rows = []
        if self.path and self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))

    def _flush(self):
        if not self.path:
            return
        ensure_dir(self.path.parent)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            w.writeheader()
            w.writerows(self.rows)

    def add(self, user_id, match_score, liveness_score, decision):
        self.rows.append({"user_id": user_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                          "match_score": f"{match_score:.4f}" if match_score is not None else "",
                          "liveness_score": f"{liveness_score:.4f}" if liveness_score is not None else "",
                          "decision": decision})
        self._flush()

    def last_checkin(self, user_id):
        for r in reversed(self.rows):
            if r["user_id"] == user_id and r["decision"] == "checked_in":
                return datetime.fromisoformat(r["timestamp"])
        return None

    def delete(self, user_id):
        n = len(self.rows)
        self.rows = [r for r in self.rows if r["user_id"] != user_id]
        self._flush()
        return n - len(self.rows)

    def export_attendance(self, out_path):
        """First accepted check-in per person per day."""
        seen, out = set(), []
        for r in self.rows:
            if r["decision"] != "checked_in":
                continue
            day = r["timestamp"][:10]
            if (r["user_id"], day) in seen:
                continue
            seen.add((r["user_id"], day))
            out.append({"user_id": r["user_id"], "date": day, "first_checkin": r["timestamp"][11:],
                        "match_score": r["match_score"], "liveness_score": r["liveness_score"]})
        ensure_dir(Path(out_path).parent)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["user_id", "date", "first_checkin", "match_score", "liveness_score"])
            w.writeheader()
            w.writerows(out)
        return out_path

    def wipe(self):
        self.rows = []
        if self.path and self.path.exists():
            self.path.unlink()
