"""CLI (C11) with a persistent, Fernet-encrypted gallery.

    python cli.py keygen                       # then: set FVPAD_KEY=<key>   (Windows) / export FVPAD_KEY=...
    python cli.py enroll --id alice --images a1.jpg a2.jpg [--skip-liveness]
    python cli.py identify --image probe.jpg [--claim alice]
    python cli.py liveness --images spoof1.jpg spoof2.jpg
    python cli.py delete --id alice            # "delete my data": embeddings + log rows
    python cli.py export --out attendance.csv
"""
import json
import sys

from cryptography.fernet import Fernet

import _bootstrap  # noqa: F401
from fvpad.config import base_parser, load_config
from fvpad.detect import pick_main_face
from fvpad.privacy import EncryptedGallery, EventLog, get_key
from fvpad.utils import imread


def main():
    p = base_parser(__doc__)
    p.add_argument("cmd", choices=["keygen", "enroll", "identify", "liveness", "delete", "export", "list"])
    p.add_argument("--id")
    p.add_argument("--claim")
    p.add_argument("--image")
    p.add_argument("--images", nargs="*", default=[])
    p.add_argument("--out", default="attendance.csv")
    p.add_argument("--skip-liveness", action="store_true")
    a = p.parse_args()
    if a.cmd == "keygen":
        print(Fernet.generate_key().decode())
        return
    cfg = load_config(a.config, a.set)
    d = cfg["demo"]
    gallery = EncryptedGallery(get_key(False), d["gallery_path"])
    log = EventLog(d["log_path"])
    if a.cmd == "delete":
        print(json.dumps({"embeddings_deleted": gallery.delete(a.id), "log_rows_deleted": log.delete(a.id)}))
        return
    if a.cmd == "export":
        print(log.export_attendance(a.out))
        return
    if a.cmd == "list":
        print(gallery.ids())
        return
    from fvpad.pipeline import KioskPipeline
    pipe = KioskPipeline(cfg, gallery)
    if a.cmd == "enroll":
        for f in a.images:
            img = imread(f)
            face = pick_main_face(pipe.detector.detect(img), img.shape, "largest")
            if face is None:
                print(f"{f}: no face")
                continue
            if not a.skip_liveness:
                s, attack = pipe.liveness(img, face)
                if attack:
                    print(f"{f}: rejected as attack ({s:.3f})")
                    continue
            gallery.enroll(a.id, pipe.embed_face(img, face))
            print(f"{f}: enrolled as {a.id}")
    elif a.cmd == "identify":
        r = pipe.analyse(imread(a.image), claimed_id=a.claim)
        if r["status"] in ("identified", "verified"):
            log.add(r["identity"], r["match_score"], r["spoof_score"], "checked_in")
        print(json.dumps({k: r[k] for k in ("status", "identity", "match_score", "spoof_score", "timings")},
                         default=float, indent=2))
    elif a.cmd == "liveness":
        for f in a.images:
            img = imread(f)
            face = pick_main_face(pipe.detector.detect(img), img.shape, "largest")
            if face is None:
                print(f"{f}: no face")
                continue
            s, attack = pipe.liveness(img, face)
            print(f"{f}: score={s:.4f} -> {'ATTACK' if attack else 'bona fide'}")


if __name__ == "__main__":
    sys.exit(main())
