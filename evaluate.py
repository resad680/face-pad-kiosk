"""Step 3: reproduce every number in the report (C8, C10). Results -> results/*.json + results/summary.md

    python evaluate.py                                # all tasks
    python evaluate.py --tasks verification openset slices
    python evaluate.py --tasks latency                # run this one on the laptop CPU (A6)
"""
import time
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from fvpad.config import base_parser, load_config
from fvpad.data.celeba_spoof import SPOOF_TYPES
from fvpad.data.lfw import load_attributes, parse_rel
from fvpad.detect import build_detector, pick_main_face
from fvpad.embed import cosine
from fvpad.pad.fusion import all_combos, combo_name
from fvpad.pad.metrics import eer, pad_metrics
from fvpad.pad.scorer import PadScorer, available_cues
from fvpad.privacy import EncryptedGallery, get_key
from fvpad.utils import (ensure_dir, hardware_info, imread, imwrite, latency_stats, load_json, read_lines,
                         save_json, seed_everything, verify_hashes)
from fvpad.verification import (embed_lfw, global_thresholds, kfold_verification, openset_eval, slice_eval)

TASKS = ["detection", "verification", "ablation_verification", "openset", "slices", "pad", "latency", "errors"]


def R(cfg):
    return ensure_dir(cfg["paths"]["results_dir"])


def lfw_pairs(cfg):
    rows = [l.split("\t") for l in read_lines(Path(cfg["paths"]["splits_dir"]) / "lfw_view2_pairs.tsv")]
    return [(a, b, int(s), int(f)) for a, b, s, f in rows]


def pair_sims(emb, pairs):
    return np.array([float(cosine(emb[a], emb[b])) for a, b, _, _ in pairs])


# ------------------------------------------------------------------ F1
def task_detection(cfg):
    rng = np.random.RandomState(cfg["seed"])
    n = cfg["detection"]["compare_n_images"]
    sets = {}
    det = np.load(Path(cfg["paths"]["cache_dir"]) / "lfw_det.npz", allow_pickle=True)
    lfw_paths = list(det["paths"])
    sets["lfw"] = [Path(cfg["paths"]["lfw_dir"]) / lfw_paths[i]
                   for i in rng.choice(len(lfw_paths), min(n, len(lfw_paths)), replace=False)]
    cs_list = Path(cfg["paths"]["splits_dir"]) / "celeba_spoof_test.tsv"
    if cs_list.exists() and Path(cfg["paths"]["celeba_spoof_root"]).exists():
        keys = [l.split("\t")[0] for l in read_lines(cs_list)]
        sets["celeba_spoof"] = [Path(cfg["paths"]["celeba_spoof_root"]) / keys[i]
                                for i in rng.choice(len(keys), min(n, len(keys)), replace=False)]
    out = {"hardware": hardware_info()}
    for name in cfg["detection"]["compare"]:
        try:
            d = build_detector(name, cfg)
        except ImportError as e:
            out[name] = {"skipped": str(e)}
            print(f"{name}: skipped - {e}")
            continue
        out[name] = {}
        for ds, paths in sets.items():
            hits, times = 0, []
            for p in paths:
                img = imread(p)
                t0 = time.perf_counter()
                faces = d.detect(img)
                times.append((time.perf_counter() - t0) * 1000)
                hits += len(faces) > 0
            out[name][ds] = {"n": len(paths), "detection_rate": hits / len(paths), **latency_stats(times)}
        print(name, out[name])
    save_json(R(cfg) / "detection_comparison.json", out)
    return out


# ------------------------------------------------------------------ A1
def verification_run(cfg, model, align, flip):
    pairs = lfw_pairs(cfg)
    emb = embed_lfw(cfg, model, align=align, flip=flip)
    s = pair_sims(emb, pairs)
    y = np.array([p[2] for p in pairs])
    folds = np.array([p[3] for p in pairs])
    res, pred = kfold_verification(s, y, folds, cfg["verification"]["far_targets"])
    return res, pred, s, y, pairs


def task_verification(cfg):
    model = cfg["embedding"]["model"]
    res, pred, s, y, _ = verification_run(cfg, model, cfg["alignment"]["enabled"], cfg["embedding"]["flip_test"])
    th = load_json(R(cfg) / "verification_thresholds.json", {})
    th[model] = global_thresholds(s, y, cfg["verification"]["far_targets"])
    save_json(R(cfg) / "verification_thresholds.json", th)
    res["model"] = model
    res["A1_pass"] = res["accuracy_mean"] >= 0.99 and res["tar_at_far"]["0.01"]["tar_mean"] >= 0.97
    save_json(R(cfg) / "lfw_verification.json", res)
    print(res)
    return res


def task_ablation_verification(cfg):
    """C6 / F2: alignment on/off, flip-test on/off, backbone MBF vs R50."""
    rows = []
    models = [cfg["embedding"]["model"], *cfg["embedding"].get("ablation_models", [])]
    th = load_json(R(cfg) / "verification_thresholds.json", {})
    for model, align, flip in product(models, [True, False], [True, False]):
        if model != cfg["embedding"]["model"] and not (align and flip):
            continue              # backbone ablation only at the default setting
        res, _, s, y, _ = verification_run(cfg, model, align, flip)
        if align and flip:
            th[model] = global_thresholds(s, y, cfg["verification"]["far_targets"])
        rows.append({"model": model, "alignment": align, "flip_test": flip,
                     "accuracy": res["accuracy_mean"], "acc_std": res["accuracy_std"],
                     "tar@far=1%": res["tar_at_far"]["0.01"]["tar_mean"]})
        print(rows[-1])
    save_json(R(cfg) / "verification_thresholds.json", th)
    save_json(R(cfg) / "ablation_verification.json", rows)
    return rows


# ------------------------------------------------------------------ A2
def task_openset(cfg):
    sd = Path(cfg["paths"]["splits_dir"])
    g, k, u = (read_lines(sd / f"lfw_openset_{n}.txt") for n in ("gallery", "known_probes", "unknown_probes"))
    emb = embed_lfw(cfg, cfg["embedding"]["model"], cfg["alignment"]["enabled"], cfg["embedding"]["flip_test"])
    G, P, U = (np.stack([emb[p] for p in lst]) for lst in (g, k, u))
    gid = [parse_rel(p)[0] for p in g]
    pid = [parse_rel(p)[0] for p in k]
    res, _ = openset_eval(G, gid, P, pid, U, cfg["openset"]["far"], cfg["seed"])
    res["A2_pass_oracle"] = res["oracle"]["dir"] >= 0.90
    res["A2_pass_held_out"] = res["held_out"]["dir"] >= 0.90
    save_json(R(cfg) / "lfw_openset.json", res)
    print(res)
    return res


# ------------------------------------------------------------------ A5
def task_slices(cfg):
    res, pred, s, y, pairs = verification_run(cfg, cfg["embedding"]["model"], cfg["alignment"]["enabled"],
                                              cfg["embedding"]["flip_test"])
    attrs = load_attributes(cfg["paths"]["lfw_attributes"])
    a = cfg["attributes"]
    out = slice_eval(pairs, pred == y.astype(bool), attrs, a["slices"], a["threshold"], a["gap_flag_pp"])
    out["overall_accuracy"] = res["accuracy_mean"]
    save_json(R(cfg) / "lfw_attribute_slices.json", out)
    print(out)
    return out


# ------------------------------------------------------------------ A3 / A4
def read_crops(cfg, name):
    cache = Path(cfg["paths"]["cache_dir"])
    df = pd.read_csv(cache / f"{name}_crops.tsv", sep="\t", dtype={"subject": str})
    df["path"] = [str(cache / c) for c in df["crop"]]
    return df


def cached_cue_scores(cfg, scorer, df, tag):
    f = Path(cfg["paths"]["cache_dir"]) / f"padscores_{tag}.npz"
    have = dict(np.load(f)) if f.exists() else {}
    need = [c for c in scorer.cues if c not in have or len(have[c]) != len(df)]
    if need:
        have.update(scorer.cue_scores_paths(df["path"].tolist(), need))
        np.savez(f, **have)
    return have


def task_pad(cfg):
    cues = available_cues(cfg)
    scorer = PadScorer(cfg, cues=cues)
    main = combo_name(cfg["pad"]["cues"])
    te, lcc = read_crops(cfg, "celeba_spoof_test"), read_crops(cfg, "lcc_fasd_test")
    tr = read_crops(cfg, "celeba_spoof_train")
    assert not set(tr["subject"]) & set(te["subject"]), "CelebA-Spoof test subjects used in training!"
    extra = Path(cfg["paths"]["cache_dir"]) / "celeba_spoof_train_extra_crops.tsv"
    if extra.exists():
        ex = read_crops(cfg, "celeba_spoof_train_extra")
        assert not set(ex["subject"]) & set(te["subject"]), "extra training subjects overlap test!"
    S_te, S_lcc = cached_cue_scores(cfg, scorer, te, "celeba_test"), cached_cue_scores(cfg, scorer, lcc, "lcc")
    out = {"main_system": main, "systems": {}}
    for combo in cues + all_combos(cues):
        thr = scorer.threshold(combo)
        st, sl = scorer.combine(S_te, combo), scorer.combine(S_lcc, combo)
        intra = pad_metrics(st, te["label"].values, thr, te["type"].values, SPOOF_TYPES)
        cross = pad_metrics(sl, lcc["label"].values, thr)
        out["systems"][combo] = {
            "celeba_spoof_test": intra, "celeba_spoof_test_eer": eer(st, te["label"].values)[0],
            "lcc_fasd": cross,
            "lcc_fasd_oracle_eer_for_analysis_only": eer(sl, lcc["label"].values)[0],
            "acer_drop_pp": (cross["acer"] - intra["acer"]) * 100}
        print(f"{combo:15s} intra ACER {intra['acer']:.4f} (APCER_max {intra['apcer_max_pai']:.4f}, "
              f"BPCER {intra['bpcer']:.4f}) | LCC ACER {cross['acer']:.4f}")
    m = out["systems"][main]
    out["A3_pass"] = m["celeba_spoof_test"]["apcer_max_pai"] <= 0.05 and m["celeba_spoof_test"]["bpcer"] <= 0.05
    out["A3_pass_overall_apcer"] = m["celeba_spoof_test"]["apcer"] <= 0.05 and m["celeba_spoof_test"]["bpcer"] <= 0.05
    out["A4_pass"] = m["lcc_fasd"]["acer"] <= 0.30
    out["crop_detection_sources"] = {"celeba_test": te["det_source"].value_counts().to_dict(),
                                     "lcc": lcc["det_source"].value_counts().to_dict()}
    save_json(R(cfg) / "pad_results.json", out)
    return out


# ------------------------------------------------------------------ A6 / C9
def task_latency(cfg):
    from fvpad.pipeline import KioskPipeline
    rng = np.random.RandomState(cfg["seed"])
    sd = Path(cfg["paths"]["splits_dir"])
    probes = read_lines(sd / "lfw_openset_known_probes.txt")
    gallery_imgs = read_lines(sd / "lfw_openset_gallery.txt")
    gal = EncryptedGallery(get_key(True))
    pipe = KioskPipeline(cfg, gal)
    root = Path(cfg["paths"]["lfw_dir"])
    for p in [gallery_imgs[i] for i in rng.choice(len(gallery_imgs), cfg["latency"]["gallery_size"], replace=False)]:
        img = imread(root / p)
        face = pick_main_face(pipe.detector.detect(img), img.shape, "center")
        if face is not None:
            gal.enroll(parse_rel(p)[0], pipe.embed_face(img, face))
    W, H = cfg["latency"]["frame_size"]

    def frame(p):
        img = cv2.resize(imread(root / p), (240, 240))
        canvas = np.full((H, W, 3), 90, np.uint8)
        y0, x0 = (H - 240) // 2, (W - 240) // 2
        canvas[y0:y0 + 240, x0:x0 + 240] = img
        return canvas

    frames = [frame(probes[i]) for i in rng.choice(len(probes), 50, replace=False)]
    lc = cfg["latency"]
    for i in range(lc["warmup"]):
        pipe.analyse(frames[i % len(frames)], check_liveness=True, stop_on_attack=False)
    totals, stages = [], {}
    for i in range(lc["n_runs"]):
        r = pipe.analyse(frames[i % len(frames)], check_liveness=True, stop_on_attack=False)
        totals.append(r["timings"]["total_ms"])
        for k, v in r["timings"].items():
            stages.setdefault(k, []).append(v)
    out = {"hardware": hardware_info(), "frame": [W, H], "embedding_model": pipe.model_name,
           "pad_system": pipe.combo, "total": latency_stats(totals),
           "per_stage": {k: latency_stats(v) for k, v in stages.items() if k != "total_ms"},
           "note": "model loading excluded; every frame runs all stages (detect, PAD, embed, 1:N match)"}
    out["A6_pass"] = out["total"]["fps_from_mean"] >= 10
    save_json(R(cfg) / "latency.json", out)
    print(out["total"], out["A6_pass"])
    return out


# ------------------------------------------------------------------ C7
VERIF_FIXES = {
    "detection_fallback": "Higher-recall detector (SCRFD/RetinaFace) or lower score threshold for small/occluded faces.",
    "large_pose": "Landmark-based pose quality gate at the kiosk (ask user to face the camera); multi-image enrolment.",
    "eyeglasses": "Enrol one image with and one without glasses; occlusion augmentation if fine-tuning.",
    "hat": "Quality gate on forehead occlusion; multi-image enrolment.",
    "harsh_lighting": "Photometric normalisation / controlled kiosk lighting; illumination augmentation.",
    "false_reject_other": "Template update over time (ageing) and multi-image enrolment.",
    "false_accept_other": "Stricter kiosk operating point (FAR 0.1%) or second factor (ID card / PIN) for look-alikes.",
}


def _pose_ratio(lmk):
    eyes_mid = (lmk[0, 0] + lmk[1, 0]) / 2
    return abs(lmk[2, 0] - eyes_mid) / max(abs(lmk[1, 0] - lmk[0, 0]), 1e-3)


def task_errors(cfg):
    n = cfg["errors"]["n_per_group"]
    out_dir = ensure_dir(Path(cfg["paths"]["outputs_dir"]) / "failures")   # git-ignored (C14)
    groups, report = {}, {}
    _, pred, s, y, pairs = verification_run(cfg, cfg["embedding"]["model"], cfg["alignment"]["enabled"],
                                            cfg["embedding"]["flip_test"])
    det = np.load(Path(cfg["paths"]["cache_dir"]) / "lfw_det.npz", allow_pickle=True)
    idx = {p: i for i, p in enumerate(det["paths"])}
    attrs = load_attributes(cfg["paths"]["lfw_attributes"]) if Path(cfg["paths"]["lfw_attributes"]).exists() else {}
    sl = cfg["attributes"]["slices"]
    for k in np.where(pred != y.astype(bool))[0]:
        a, b, same, _ = pairs[k]
        ia, ib = idx[a], idx[b]
        at = [attrs.get(parse_rel(a), {}), attrs.get(parse_rel(b), {})]
        if not (det["detected"][ia] and det["detected"][ib]):
            g = "detection_fallback"
        elif max(_pose_ratio(det["lmk"][ia]), _pose_ratio(det["lmk"][ib])) > 0.25:
            g = "large_pose"
        else:
            g = next((key for key, col in sl.items() if any(d.get(col, -9) > cfg["attributes"]["threshold"] for d in at)),
                     "false_reject_other" if same else "false_accept_other")
        groups.setdefault(("verification", g), []).append((k, a, b, same, s[k]))
    root = Path(cfg["paths"]["lfw_dir"])
    for (task, g), items in groups.items():
        report[f"{task}/{g}"] = {"count": len(items), "proposed_fix": VERIF_FIXES[g]}
        for j, (k, a, b, same, sim) in enumerate(items[:n]):
            im = np.hstack([cv2.resize(imread(root / a), (160, 160)), cv2.resize(imread(root / b), (160, 160))])
            cv2.putText(im, f"{'same' if same else 'diff'} sim={sim:.2f}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 255), 1)
            imwrite(out_dir / task / g / f"{j:02d}_pair{k}.jpg", im)

    pr = load_json(R(cfg) / "pad_results.json")
    if pr:
        scorer_cues = available_cues(cfg)
        scorer = PadScorer(cfg, cues=scorer_cues)
        main = pr["main_system"]
        for tag, name in (("celeba_test", "celeba_spoof_test"), ("lcc", "lcc_fasd_test")):
            df = read_crops(cfg, name)
            S = cached_cue_scores(cfg, scorer, df, tag)
            sc = scorer.combine(S, main)
            attack = sc >= scorer.threshold(main)
            lab = df["label"].values.astype(bool)
            fa = np.where(lab & ~attack)[0]
            fr = np.where(~lab & attack)[0]
            pad_groups = {}
            for i in fa:
                key = f"missed_attack_{SPOOF_TYPES.get(int(df['type'].iloc[i]), 'attack')}" if tag == "celeba_test" \
                    else "missed_attack"
                pad_groups.setdefault(key, []).append(i)
            for i in fr:
                key = f"rejected_live_illum{int(df['illum'].iloc[i])}" if tag == "celeba_test" else "rejected_live"
                pad_groups.setdefault(key, []).append(i)
            for g, ids in pad_groups.items():
                fix = ("More samples of this attack type, frequency (moire) cue weight, hard-negative mining."
                       if g.startswith("missed") else
                       "Illumination augmentation; per-site threshold calibration on a small target validation set.")
                if tag == "lcc":
                    fix = "Domain generalisation (style/colour augmentation, SSDG-style training); target-domain calibration."
                report[f"pad_{tag}/{g}"] = {"count": len(ids), "proposed_fix": fix}
                for j, i in enumerate(ids[:n]):
                    im = cv2.resize(imread(df["path"].iloc[i]), (200, 200))
                    cv2.putText(im, f"score={sc[i]:.2f}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                    imwrite(out_dir / f"pad_{tag}" / g / f"{j:02d}_{i}.jpg", im)
    save_json(R(cfg) / "error_analysis.json", report)
    lines = ["# Failure cases (images are local only - not for the public repo)", "",
             "| group | count | proposed fix |", "|---|---|---|"]
    lines += [f"| {k} | {v['count']} | {v['proposed_fix']} |" for k, v in sorted(report.items())]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return report


# ------------------------------------------------------------------ summary
def write_summary(cfg):
    r = R(cfg)
    v, o, sl = load_json(r / "lfw_verification.json"), load_json(r / "lfw_openset.json"), load_json(r / "lfw_attribute_slices.json")
    p, lat = load_json(r / "pad_results.json"), load_json(r / "latency.json")
    L = ["# Acceptance summary (auto-generated by evaluate.py)", "", "| ID | criterion | measured | pass |", "|---|---|---|---|"]
    if v:
        L.append(f"| A1 | LFW acc >= 99.0%, TAR >= 97% @ FAR 1% | acc {v['accuracy_mean']*100:.2f}% , "
                 f"TAR {v['tar_at_far']['0.01']['tar_mean']*100:.2f}% | {v['A1_pass']} |")
    if o:
        L.append(f"| A2 | open-set DIR >= 90% @ FAR 1% | oracle {o['oracle']['dir']*100:.2f}% / held-out "
                 f"{o['held_out']['dir']*100:.2f}% (FAR {o['held_out']['far']*100:.2f}%) | {o['A2_pass_held_out']} |")
    if p:
        m = p["systems"][p["main_system"]]
        c = m["celeba_spoof_test"]
        L.append(f"| A3 | APCER <= 5%, BPCER <= 5% ({p['main_system']}) | APCER(max PAI) {c['apcer_max_pai']*100:.2f}%, "
                 f"APCER(all) {c['apcer']*100:.2f}%, BPCER {c['bpcer']*100:.2f}% | {p['A3_pass']} |")
        L.append(f"| A4 | LCC-FASD ACER <= 30% | {m['lcc_fasd']['acer']*100:.2f}% (drop {m['acer_drop_pp']:.1f} pp) | {p['A4_pass']} |")
    if sl:
        gaps = ", ".join(f"{k} {d['gap_pp']:.2f} pp" for k, d in sl.items() if isinstance(d, dict) and "gap_pp" in d)
        flag = [k for k, d in sl.items() if isinstance(d, dict) and d.get("needs_analysis")]
        L.append(f"| A5 | slice gaps (> 3 pp analysed) | {gaps} | analyse: {flag or 'none'} |")
    if lat:
        L.append(f"| A6 | >= 10 FPS @ 640x480 laptop CPU | {lat['total']['fps_from_mean']:.1f} FPS "
                 f"(mean {lat['total']['mean_ms']:.1f} ms, p95 {lat['total']['p95_ms']:.1f} ms) | {lat['A6_pass']} |")
    if p:
        L += ["", "## PAD systems (CelebA-Spoof test / LCC-FASD)", "", "| system | ACER intra | APCER max | BPCER | ACER LCC | drop (pp) |",
              "|---|---|---|---|---|---|"]
        for k, s in p["systems"].items():
            c = s["celeba_spoof_test"]
            L.append(f"| {k} | {c['acer']*100:.2f} | {c['apcer_max_pai']*100:.2f} | {c['bpcer']*100:.2f} | "
                     f"{s['lcc_fasd']['acer']*100:.2f} | {s['acer_drop_pp']:.1f} |")
        L += ["", "### Per spoof type (main system, intra-dataset)", "", "| type | n | APCER |", "|---|---|---|"]
        for t, d in p["systems"][p["main_system"]]["celeba_spoof_test"]["apcer_per_type"].items():
            L.append(f"| {t} | {d['n']} | {d['apcer']*100:.2f}% |")
    ab = load_json(r / "ablation_verification.json")
    if ab:
        L += ["", "## Verification ablations", "", "| model | align | flip | acc | TAR@1% |", "|---|---|---|---|---|"]
        L += [f"| {a['model']} | {a['alignment']} | {a['flip_test']} | {a['accuracy']*100:.2f} | {a['tar@far=1%']*100:.2f} |"
              for a in ab]
    (r / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    p = base_parser(__doc__)
    p.add_argument("--tasks", nargs="*", default=TASKS, choices=TASKS)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    verify_hashes(cfg["paths"]["splits_dir"])
    fns = {"detection": task_detection, "verification": task_verification,
           "ablation_verification": task_ablation_verification, "openset": task_openset, "slices": task_slices,
           "pad": task_pad, "latency": task_latency, "errors": task_errors}
    for t in TASKS:
        if t in a.tasks:
            print(f"\n===== {t} =====")
            fns[t](cfg)
    write_summary(cfg)


if __name__ == "__main__":
    main()
