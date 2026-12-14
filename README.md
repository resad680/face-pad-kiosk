# Face Verification with Presentation-Attack (Liveness) Detection
CSE437 Computer Vision — Project 4 (DIU). Face module of an attendance / eKYC kiosk:
detection → liveness (PAD) → 5-point alignment → ArcFace embedding → 1:1 verification or 1:N identification
with rejection of unknown people, plus a privacy-by-design Gradio kiosk.

## 1. Requirement → code map
| Req | What | Where |
|---|---|---|
| F1 | Haar / HOG (classical) vs YuNet (deep): detection rate + speed on LFW and CelebA-Spoof | `src/fvpad/detect.py`, `evaluate.py --tasks detection` |
| F2 | 5-point similarity alignment (Umeyama) + with/without ablation | `src/fvpad/align.py`, `--tasks ablation_verification` |
| F3 | InsightFace ArcFace (w600k MBF / R50, ONNX), cosine, thresholds by 10-fold CV | `src/fvpad/embed.py`, `src/fvpad/verification.py` |
| F4a | LBP histograms in HSV + YCbCr → χ² map + linear SVM (classical baseline, C5) | `src/fvpad/pad/features.py`, `pad/classical.py` |
| F4b | MobileNetV3 fine-tuned on CelebA-Spoof | `src/fvpad/pad/cnn.py` |
| F4 opt | FFT radial spectrum / moiré cue | `pad/features.py` |
| F4 | Score-level fusion (logistic regression, out-of-fold threshold) | `pad/fusion.py`, `train.py --stage fusion` |
| F5 | Webcam kiosk, attendance CSV, encrypted embeddings, "delete my data", minimal log | `demo.py`, `cli.py`, `src/fvpad/privacy.py` |
| A1 | LFW View 2 accuracy, TAR@FAR=1% (10-fold) | `--tasks verification` |
| A2 | LFW open-set DIR@FAR=1% (oracle + held-out-threshold variant) | `--tasks openset` |
| A3 | CelebA-Spoof APCER/BPCER per spoof type (ISO/IEC 30107-3) | `--tasks pad` |
| A4 | LCC-FASD cross-dataset ACER, drop analysis | `--tasks pad` |
| A5 | Eyeglasses / hat / harsh-lighting slices, >3 pp flagged | `--tasks slices` |
| A6, C9 | Full pipeline FPS at 640×480, mean + p95 over ≥100 runs after warm-up | `--tasks latency` |
| C4 | Split lists + `splits/SHA256SUMS`, verified before train/eval | `prepare.py`, `utils.verify_hashes` |
| C6 | Ablations: alignment, flip-test, backbone, PAD cue combinations | `results/summary.md` |
| C7 | Failure cases grouped by cause, with a proposed fix per group | `--tasks errors` → `outputs/failures/` |

## 2. Setup
```bash
python -m venv .venv && .venv\Scripts\activate          # Windows  (Linux/mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q tests                                 # 10 quick unit tests, no data needed
```
Kaggle (GPU T4, Internet ON): `pip install -r requirements-kaggle.txt`, then pass paths with `--set`
(Kaggle inputs are read-only, so keep `cache_dir`, `models_dir`, `results_dir` under `/kaggle/working`).

## 3. Data (C2 — fill in the download date and version you actually used)
| Dataset | URL | Version / date | Licence |
|---|---|---|---|
| LFW + View 2 `pairs.txt` | https://vis-www.cs.umass.edu/lfw/ | ____ | research |
| LFW attributes (Kumar et al.) | linked from the LFW page (`lfw_attributes.txt`) | ____ | research |
| CelebA-Spoof | https://github.com/Davidzhangyuanhan/CelebA-Spoof | ____ | non-commercial research only |
| LCC-FASD | https://www.kaggle.com/datasets/faber24/lcc-fasd | ____ | see Kaggle page |

Expected layout (change in `configs/default.yaml` or with `--set`):
```
data/lfw/lfw/<Name>/<Name>_0001.jpg   data/lfw/pairs.txt   data/lfw/lfw_attributes.txt
data/CelebA_Spoof/Data/{train,test}/...   data/CelebA_Spoof/metas/intra_test/{train,test}_label.json
data/LCC_FASD/LCC_FASD_{training,development,evaluation}/{real,spoof}/...
```
`python prepare.py --download-lfw --only models lfw` downloads LFW automatically (if the UMass server is down,
use the Kaggle LFW copy; its `pairs.csv` is accepted as `paths.lfw_pairs`).

Pretrained models (downloaded on first use into `models/`): OpenCV Zoo YuNet (MIT) and InsightFace
`buffalo_s` / `buffalo_l` (non-commercial research licence — fine for this course, not for a product).
ImageNet weights for MobileNetV3 come from torchvision.

## 4. Commands (C10: one command each)
```bash
# 1) splits (+ hashes), LFW detections, PAD face crops          [laptop or Kaggle CPU]
python prepare.py
git add splits && git commit -m "freeze splits"                 # BEFORE any tuning (C4)

# 2) training                                                   [CNN on Kaggle GPU]
python train.py --stage all          # or: classical | cnn | fusion

# 3) evaluation -> results/*.json and results/summary.md
python evaluate.py
python evaluate.py --tasks latency   # A6 must be run on the laptop CPU

# 4) demo
python demo.py                       # Gradio kiosk at http://127.0.0.1:7860
python cli.py liveness --images a.jpg b.jpg
```

### Kaggle (recommended): `kaggle/face_pad_kiosk_kaggle.ipynb`
Upload the notebook, attach CelebA-Spoof, LCC-FASD, LFW, this repo (as a private dataset) and `lfw_attributes.txt`.
It finds every input by itself (no paths to type) and skips steps that are already done.
1. **Run 1 — GPU off, "Save Version → Save & Run All":** smoke test, prepare, classical cues, all LFW evaluations.
2. Download `splits_for_git.zip` and commit `splits/` (C4).
3. **Run 2 — add Run 1's output as an input, Accelerator = GPU T4:** CNN (≤80 min), fusion, PAD evaluation, error analysis.
4. Download `export.zip` (models + results) and unzip it next to the repo on the laptop.

**Liveness v2 (after error analysis of v1).** v1's test error analysis showed most missed attacks were
PC-screen replays. v2 (`PAD_VERSION = 'v2'` in the notebook) keeps the *same* val/test files and adds:
30k extra training images from unused training subjects (`celeba_spoof_train_extra.tsv`, hashed),
spoof-type-balanced sampling, mirror test-time augmentation, and a validation threshold at BPCER ≈ 3%.
v1 models/results are kept in `models/pad_v1/` and `results_v1/`; `results/pad_v1_vs_v2.md` compares them.
Because the change was motivated by v1 *test* errors, report v1 as the pre-registered result and v2 as a
documented follow-up (C8).

**Liveness v3 (after v2 analysis; result pending).** v2 still missed PC-screen replays (CNN-only worst-type
APCER 25.78%, fused 40.54%), and live webcam faces in low light were rejected because CNN scores were
saturated near 0/1 (validation threshold 0.000382). v3 (`PAD_VERSION = 'v3'`; run with v2's output as input)
keeps the *same* split files and adds on top of v2: extra sampling weight for screen replay
(`pad.cnn.type_weights`, pc ×3, A4 and upper-body mask ×1.5), webcam simulation on live **and** attack crops
(`pad.cnn.webcam_aug`: low light, colour cast, low-res, noise, JPEG), label smoothing 0.05, and checkpoint
selection by validation (worst-type APCER + BPCER)/2 (`pad.cnn.select_by: acer_iso`). The A3 main system is
the deployed CNN (`pad.cues: [cnn]`); every fusion is still evaluated. CNN time is capped at 36 GPU-min
(total liveness training v1+v2+v3 stays under 1.5 GPU-h). v2 is kept in `models/pad_v2/` and `results_v2/`;
`results/pad_versions.md` compares versions. As with v2, v3 is a documented follow-up motivated by test
errors, reported alongside v1 and v2 (C8). All new options default to off, so v1/v2 remain reproducible.

### Manual laptop + Kaggle split
1. Kaggle notebook: clone repo, attach CelebA-Spoof, LCC-FASD and LFW datasets, then
   `python prepare.py --set paths.celeba_spoof_root=/kaggle/input/... paths.cache_dir=/kaggle/working/cache ...`,
   `python train.py`, `python evaluate.py --tasks detection verification ablation_verification openset slices pad errors`.
2. Download `models/` and `results/` from `/kaggle/working`, put them in the repo folder on the laptop.
3. Laptop: download LFW only (`prepare.py --download-lfw --only models lfw`), then
   `python evaluate.py --tasks latency` and `python demo.py`.

Set `compute.cpu_threads` to the number of physical cores of the laptop before the latency run.

## 5. Protocols
* **LFW View 2:** 10 folds; for each fold the accuracy threshold and the FAR=1% threshold are chosen on the other
  9 folds. Thresholds used by the demo are fitted on all pairs at `verification.kiosk_far` (0.1%) and saved to
  `results/verification_thresholds.json`.
* **LFW open-set (defined in the brief):** gallery = one seeded image per identity with ≥2 images; known probes = the
  rest; unknown probes = all single-image identities. DIR@FAR=1% reported with the threshold set on all unknowns
  (standard curve point) and, honestly, with the threshold set on half of the unknowns and tested on the other half.
* **CelebA-Spoof:** official intra-dataset lists; subject-disjoint subset (30k train / 10k test, ≤24 images per
  subject, balanced live/spoof per subject); validation = 10% of *training* subjects. Test subjects are never used for
  training — `evaluate.py` asserts it.
* **Thresholds:** PAD thresholds are chosen on validation (EER rule by default, or `threshold_rule: bpcer`);
  fusion thresholds on out-of-fold validation scores (StratifiedGroupKFold by subject).
* **LCC-FASD:** used only for testing, with the CelebA-Spoof validation threshold (no fine-tuning, no re-thresholding).
  Its EER is reported only for analysis and labelled as oracle.
* **Metrics:** APCER per PAI species, APCER = max over species (ISO) and overall, BPCER, ACER (both variants).

## 6. Live viva change
* **Enrol two LFW identities:** Gradio *Enrol* tab → type the ID, upload that person's images, tick
  "Skip liveness check" (they are dataset photos), then test another image of the same person in *Verify / identify*.
  CLI: `python cli.py enroll --id George_W_Bush --images ... --skip-liveness`.
* **Unseen spoofs:** *Liveness test* tab → upload the instructor's images; the table shows each cue's score and the fused
  decision. To prepare a genuinely held-out CelebA-Spoof type, train with e.g.
  `--set celeba_spoof.exclude_train_types=[3]` (A4 paper prints) — the type stays in the test split only.

## 7. Compute budget (C3)
`pad.cnn.max_gpu_minutes: 80` hard-stops CNN training; actual minutes are written to `results/compute_log.json`.
The face embedding model is pretrained and not trained (0 GPU-h). Classical cues train on CPU.

## 8. Privacy and ethics (F5, C14)
* Only 512-d embeddings + an ID are stored, Fernet-encrypted at rest; no face images are ever saved by the kiosk.
* Default `demo.session_only: true`: ephemeral key, in-memory gallery, log wiped on exit.
* "Delete my data" removes the person's embeddings **and** their log rows.
* Log fields: `user_id, timestamp, match_score, liveness_score, decision` — nothing else.
* `data/`, `cache/`, `models/`, `outputs/` are git-ignored: never push dataset images (C14). Use only a few small
  figures in the report. Webcam demo only with consenting team members.

## 9. Known risks (write the gap analysis honestly if a threshold is missed — C8)
* **A4** is the hard one: CelebA-Spoof → LCC-FASD shifts camera, resolution and attack material; the LBP cue usually
  degrades most. Compare per-cue drops in `results/summary.md`.
* **A6:** the R50 backbone is slow on CPU; the default MBF backbone + MobileNetV3 PAD is the CPU configuration.
  If still <10 FPS, use `pad.cues=[cnn]` or `pad.cnn.backbone=mobilenet_v3_small` and report the trade-off.
* **A3** uses the strict ISO worst-species APCER; tiny species (few test samples) make it noisy — see per-type counts.

## 10. AI-usage log (C13)
Code scaffold generated with an LLM assistant; the team must review, run and be able to explain every line,
and record in the report appendix what was changed and what failed.

## 11. Results (final run — v2, Kaggle GPU T4)

All numbers below are taken from `results/*.json` / `results/summary.md` of the final v2 run
(executed notebook: `kaggle/runs/v2_final_run.ipynb`; first run: `kaggle/runs/v1_first_run.ipynb`).
Nothing was re-run or adjusted for this write-up.

### 11.1 Acceptance criteria (A1–A6)

| ID | Criterion | Measured | Verdict |
|---|---|---|---|
| A1 | LFW View 2 accuracy ≥ 99.0%, TAR ≥ 97% @ FAR 1% | accuracy 99.53% ± 0.31, TAR 99.53% @ FAR 1% (buffalo_s / MBF) | **PASS** |
| A2 | Open-set DIR ≥ 90% @ FAR 1% | DIR 98.26% (oracle threshold, FAR 1.01%); DIR 98.26% (held-out threshold, FAR 0.84%) | **PASS** |
| A3 | CelebA-Spoof APCER ≤ 5% and BPCER ≤ 5% | Main fused system (cnn+fft+lbp): APCER (overall) 4.96%, BPCER 4.48% → passes under the overall-APCER reading. Strict ISO reading (worst PAI species): APCER 40.54% ("pc" screen replay) → **fails** under that reading. Both readings are reported; see §11.3. | **PASS (overall) / FAIL (ISO worst-type)** |
| A4 | LCC-FASD cross-dataset ACER ≤ 30% | 23.33% (fused), 17.35% (CNN-only) | **PASS** |
| A5 | Attribute-slice accuracy gaps > 3 pp analysed | eyeglasses +0.04 pp, hat −0.14 pp, harsh lighting −0.30 pp — all < 3 pp, no gap triggered analysis | **PASS (no gap)** |
| A6 | Full-pipeline FPS at 640×480 on laptop CPU | **pending — measured on laptop CPU** (see §11.6) | pending |

### 11.2 Datasets and protocol

| Dataset | Source used | Version / download date (C2) | Licence |
|---|---|---|---|
| LFW (deep-funneled) + View 2 pairs (`pairs.csv`) | Kaggle mirror `jessicali9530/lfw-dataset` | 2026-12-04 | research |
| LFW attributes (Kumar et al. v1.2) | `lfw_attributes.txt`, linked from the LFW page | 2026-12-04 | research |
| CelebA-Spoof | Kaggle mirror `attentionlayer241/celeba-spoof-for-face-antispoofing` | 2026-12-04 | non-commercial research only |
| LCC-FASD | Kaggle `faber24/lcc-fasd` | 2026-12-04 | see Kaggle page |

* **CelebA-Spoof:** official intra_test lists; subject-disjoint subset — train 29,981 images / 1,261 subjects,
  validation 3,360 / 140, test 10,006 / 449 (frozen in `splits/`, SHA-256 verified, C4).
* 3 subject IDs (5028, 7332, 9735) appeared in **both** the official train and test folders; they were removed
  from the training pool, the test set was kept official.
* **v2 extra training data:** +30,020 images / 1,260 new subjects (`celeba_spoof_train_extra.tsv`);
  validation and test files unchanged.
* **LCC-FASD:** 18,827 images, ~90% attacks — cross-dataset **test only**, scored with the CelebA-Spoof
  validation threshold, no tuning on it. Reported as **ACER**, not accuracy (accuracy is misleading at 90% attacks).
* **LFW:** deep-funneled images, View 2 pairs, Kumar et al. attributes v1.2 for the A5 slices.

### 11.3 PAD story — v1, error analysis, v2 (C8 honesty)

**v1 (pre-registered).** Main system = cnn+fft+lbp score fusion, EER threshold on validation.
CelebA-Spoof test: **ACER 4.47%**, APCER (overall) 7.97%, APCER (worst type, "pc" screen replay) 54.68%,
BPCER 0.97% → **A3 FAILED**. Per-type misses: pc 54.68%, upper_body_mask 13.61%, A4-print 10.31%, all other
types < 1.7%. v1 LCC-FASD ACER 14.02%. v1 CNN: 30k training images, 14.3 GPU-min, best validation EER 0.42%.

**Error analysis.** ~73% of the missed attacks were "pc" (PC-screen replay) — one attack type dominated the failures.

**v2 (documented follow-up, motivated by v1 TEST errors — stated explicitly, per C8).** Same validation/test
files; changes were training-side only: +30k extra training images from unused subjects, spoof-type-balanced
sampling, mirror test-time augmentation, and the threshold set at BPCER ≈ 3% on validation. CNN training:
60,001 images, 27.8 GPU-min (Tesla T4).

**v2 — all 7 cue combinations (CelebA-Spoof test / LCC-FASD):**

| system | ACER intra | APCER worst type | BPCER | ACER LCC-FASD | drop (pp) |
|---|---|---|---|---|---|
| cnn | 3.30 | 25.78 | 3.74 | 17.35 | 14.1 |
| fft | 42.54 | 94.39 | 2.78 | 42.45 | −0.1 |
| lbp | 15.03 | 65.70 | 4.57 | 38.71 | 23.7 |
| cnn+fft | 4.32 | 52.60 | 1.55 | 13.19 | 8.9 |
| cnn+lbp | 4.66 | 39.92 | 4.38 | 22.70 | 18.0 |
| fft+lbp | 14.87 | 66.11 | 4.57 | 38.24 | 23.4 |
| cnn+fft+lbp (main) | 4.72 | 40.54 | 4.48 | 23.33 | 18.6 |

**Per-type APCER, main fused system (v2 test):** photo 0.00%, poster 0.00%, A4 3.44%, face_mask 0.19%,
upper_body_mask 4.73%, region_mask 0.00%, **pc 40.54%**, pad 0.38%, phone 0.00%, 3d_mask 0.00%.

**Model selection (validation only).** The deployed kiosk system is the one with the lowest **validation EER**:
cnn 0.33%, cnn+fft 0.39%, cnn+fft+lbp 0.60% → **deployed system = CNN only**
(test: ACER 3.30%, BPCER 3.74%, worst-type APCER 25.78%, LCC-FASD ACER 17.35%). See §11.6 / `configs/kiosk.yaml`.

**Trade-off.** v2 improved intra-dataset per-type errors (pc 54.7% → 40.5%, A4 10.3% → 3.4%,
upper-body mask 13.6% → 4.7%) but cross-dataset ACER got **worse** (14.0% → 23.3% fused; 17.4% CNN-only).
A4 still passes (≤ 30%).

### 11.4 Verification ablations (LFW View 2)

| model | alignment | flip-test | accuracy | TAR @ FAR 1% |
|---|---|---|---|---|
| buffalo_s (MBF) | on | on | 99.53% | 99.53% |
| buffalo_s (MBF) | on | off | 99.53% | 99.57% |
| buffalo_s (MBF) | off | on | 96.00% | 91.30% |
| buffalo_s (MBF) | off | off | 95.70% | 90.13% |
| buffalo_l (R50) | on | on | 99.82% | 99.80% |

Alignment is worth ~+3.5 pp accuracy and ~+8 pp TAR; flip-test is within noise; R50 beats MBF by ~+0.3 pp
at much higher CPU cost (the kiosk default stays MBF).

### 11.5 F1 — detector comparison (500 images per dataset)

| detector | LFW detection | LFW speed | CelebA-Spoof detection | CelebA-Spoof speed |
|---|---|---|---|---|
| Haar | 98.2% | 21.4 ms (46.8 FPS) | 87.0% | 62.7 ms (15.9 FPS) |
| HOG | 99.0% | 10.5 ms (94.8 FPS) | 87.4% | 35.5 ms (28.1 FPS) |
| YuNet | 100.0% | 4.1 ms (241.8 FPS) | 99.4% | 12.2 ms (82.0 FPS) |

### 11.6 Kiosk default and A6 latency (pending)

The kiosk runs the deployed CNN-only liveness system via `configs/kiosk.yaml` (identical to
`configs/default.yaml` except `pad.cues: [cnn]`):

```bash
python demo.py --config configs/kiosk.yaml
python evaluate.py --config configs/kiosk.yaml --tasks latency   # A6 — laptop CPU only
```

A6 must be measured on a **laptop CPU** at 640×480, mean + p95 over ≥ 100 runs after warm-up.
It needs `models/` (from the Kaggle `export.zip`, **not** in git), `splits/`, and the LFW images path
set in the config (`paths.lfw_dir`). Result: **pending — measured on laptop CPU**.

### 11.7 Compute (C3)

| item | device | amount |
|---|---|---|
| PAD CNN v1 | Kaggle Tesla T4 | 14.3 GPU-min (30k images) |
| PAD CNN v2 | Kaggle Tesla T4 | 27.8 GPU-min (60,001 images, 8 epochs) — `results/compute_log.json` |
| Classical cues (LBP / FFT) | CPU | trained on CPU, no GPU time |
| Face embedding (ArcFace) | — | pretrained, not trained (0 GPU-h) |

## 12. Kiosk demo — v2 interface, sound and visual feedback

```bash
python demo.py --config configs/kiosk.yaml   # CNN-only liveness (deployed system), http://127.0.0.1:7860
python demo.py --config configs/kiosk.yaml --share
                                             # + a public gradio.live URL for remote testing
                                             # (or set demo.share: true; share is OFF by default)
```

The kiosk uses the v2 dark-glass interface. The webcam tab gives live
feedback while a person uses the kiosk. This is a **demo-only** layer
(`src/fvpad/kiosk_ui.py`): it consumes the pipeline's own scores, changes no
threshold, and does not affect any reported number (A1–A6).

* **Layout:** a top bar shows live status pills (detector, embedding model,
  PAD combo, stream FPS measured from the handler's own frame timing — never
  a hard-coded number — and the sound state). The result panel shows the
  status banner, two **circular gauges** (Liveness = 1 − smoothed attack
  score, and Similarity, each with its threshold noted), step lights
  (Detection → Liveness → Verification) and the identity/liveness rows.
  Below are the live **session counters** (total scans / granted / spoof
  rejected / unknown — this session's event counts, not model metrics) and
  the **attendance log** view (IDs, timestamps, scores, decision only).
* **Smoothing:** the liveness decision uses the mean attack score of the last
  `demo.smoothing_frames` frames (default 5) of the same presence; before the
  buffer fills, the state is "scanning". If no face is seen for
  `demo.reset_after_s` (default 1 s) the buffer resets. A spoof decision
  always wins over identity. Banner and box colours: green = Access Granted,
  red = Access Denied (spoof), amber = Unknown person, blue = Scanning…;
  the result frame draws the face guide oval, corner brackets and the face
  box in the state colour, so detection is visible on every frame.
* **Enrol feedback:** the Enrol button reports every step in its status box
  (ID received → images loaded → face detected → embedding saved →
  ✅ Enrolled) and refreshes the Enrolled IDs list; an empty ID, a photo
  with no face, or a liveness rejection each produce a clear ❌ message —
  a click is never a silent no-op.
* **Sounds** (synthesised in the browser with the Web Audio API — no audio
  files): a soft ding when a face first appears (≥ `demo.ding_cooldown_s`
  apart), an ascending two-tone for verified, a low buzzer for spoof, a
  descending two-tone for unknown, and one soft prompt tone after
  `demo.prompt_after_s` with no face. One sound per state change. Browsers
  only allow audio after a user gesture: the AudioContext resumes on the
  first click anywhere, and the **🔊 Test sound** button next to the
  **Sound On/Off** toggle plays the verified chime on click so you can
  confirm audio works before the demo.
* **Settings** live under `demo:` in `configs/kiosk.yaml`; every key has a
  default in code, so `python demo.py` (default.yaml) works unchanged.

**Try it by hand:** (1) enrol yourself in the Enrol tab and watch the steps
complete, (2) look at the camera → green banner, "Verified" sound, check-in
logged, (3) hold your own photo up on a phone → red banner, buzzer, spoof
logged, (4) a person who is not enrolled → amber banner, warning tone,
unknown logged.
