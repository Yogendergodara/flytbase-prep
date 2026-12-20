# Aerial Anomaly Intelligence: real-time anomaly detection in drone and CCTV video

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO11-detector-111F68)
![Qwen2.5-VL](https://img.shields.io/badge/Qwen2.5--VL--3B-VLM_judge-615CED)
![LoRA](https://img.shields.io/badge/QLoRA-fine--tuned-orange)
![Tests](https://img.shields.io/badge/tests-37_passing-brightgreen)

Built for the **FlytBase Visual Intelligence Hackathon** (Pune, 5 September 2026), which asked:
*"Can a small vision-language model detect anomalies in live drone video, in real time?"*

The system watches long drone or CCTV footage, finds unusual events (accidents, stalled
vehicles, wrong-way driving, fire, smoke, floods, loitering and more), says **what** happened,
**when** it happened, and **why** it thinks so, in one plain sentence.

## The key idea: don't run the expensive model on every frame

A 3B-parameter VLM takes about **1-3 seconds per frame** on a single GPU. Ten minutes of 30 fps
video is **18,000 frames**, which would be roughly **10 GPU-hours** to watch 10 minutes of footage.

So the pipeline is a **cascade**: cheap stages throw away the boring frames, and the VLM only
looks at the few moments that are actually suspicious.

```
18,000 frames  ──sample to 3 fps──▶  1,800 frames
               ──YOLO + tracker───▶  ~40 tracked objects
               ──event arithmetic─▶  ~8 candidate events
               ──VLM judge─────────▶  alerts with a reason
```

That is about **2,000x fewer VLM calls** (design estimate for 10 minutes of footage), and it
turns the VLM's job into the one thing it is good at: deciding whether a flagged moment is really
unusual, and explaining why.

## Architecture

```mermaid
flowchart LR
    V[Video<br/>hours, 30 fps] --> S[Sample<br/>to 3 fps]
    S --> D[Detect<br/>YOLO11, aerial-tuned]
    D --> T[Track<br/>ByteTrack / BoT-SORT]
    T --> E[Event rules<br/>dwell, speed z-score,<br/>zones, crowd density]
    F[fit.py<br/>learns what 'normal'<br/>looks like in this scene] -.-> E
    E -->|only suspicious<br/>moments| J[VLM judge<br/>Qwen2.5-VL-3B<br/>4-bit + LoRA]
    J --> FU[Fuse and suppress<br/>scores, hysteresis,<br/>cooldown]
    FU --> A[alerts.json]
    A --> UI[demo.py<br/>operator timeline]
    A --> EV[eval_run.py<br/>AUC, FP/hour,<br/>time to detect]
    A --> FO[forensic.py<br/>summary of a<br/>time window]
```

| Stage | What it does | Code |
|---|---|---|
| **Scene fitting** | Measures this camera's normal speed and crowd density, and stores embeddings of quiet frames. No training, just measurement, in seconds. | `fit.py` |
| **Detect + track** | YOLO11 (fine-tuned on aerial VisDrone images, with a night variant) plus a multi-object tracker and optional re-identification across occlusions. CLAHE contrast boost for night footage. | `pipeline/tracks.py`, `pipeline/reid.py` |
| **Event rules** | Plain arithmetic on tracks: loitering, abandoned objects, unusual speed, restricted zones, unusual crowd density. | `pipeline/events.py`, `zones.py` |
| **Novelty score** | How different a frame looks from the stored "normal" frames (cosine distance). | `pipeline/retrieve.py` |
| **VLM judge** | Qwen2.5-VL-3B in 4-bit (about 2.5 GB instead of 7 GB) with a fine-tuned LoRA adapter. Returns strict JSON: class, is-anomaly, one-sentence reason. | `pipeline/vlm_judge.py`, `pipeline/ahc_lora.py` |
| **Fuse** | Combines geometry, novelty and VLM scores, with raise/clear thresholds so alerts don't flicker. | `pipeline/fuse.py` |
| **Live mode** | Emits alerts during the video instead of after it ends, and reports the time to the first alert. | `pipeline/stream.py` |

## Hackathon task: 12-class video classification

On the day, the scored task was to label each test video with one of 12 classes and, at higher
levels, the start and end time of the event:

`normal` · `traffic_accident` · `traffic_congestion` · `stalled_or_broken_down_vehicle` ·
`vehicle_blocking_traffic` · `wrong_way_driving` · `road_spill_or_debris` · `waterlogging_or_flood` ·
`fire` · `smoke` · `fighting_or_violence` · `loitering_or_suspicious_presence`

`predict_ahc.py` turns a folder of videos into the submission file:

```mermaid
flowchart LR
    V[Test videos] --> H[Hazard screen<br/>YOLO11n-cls<br/>fire / smoke / flood<br/>~1.2 ms per image]
    V --> W[Frames or<br/>sliding windows]
    W --> Q[Qwen2.5-VL-3B<br/>+ AHC LoRA]
    H --> M[Merge]
    Q --> M
    M --> O[submission.csv / .json<br/>class, is_anomaly,<br/>start, end, description]
```

- **Level 1:** one call per video gives the class and whether it is an anomaly.
- **Levels 2-3 (`--localize`):** the video is split into overlapping windows, and the longest run
  of same-class anomalous windows becomes the event's start and end time.
- The small hazard classifier never overrules the VLM. It is used as a second opinion, and to
  catch the case where the VLM says `normal` but the classifier is very sure there is fire,
  smoke or flooding.
- It degrades instead of crashing: an unreadable video becomes one `normal` row with a note,
  and a missing adapter falls back to the base model **and says so** in the log.

## Quick start

```bash
git clone https://github.com/Yogendergodara/flytbase-prep.git
cd flytbase-prep
pip install -r requirements.txt
```

**Run the cascade on a video** (a short `data/sample.mp4` is included):

```bash
python fit.py --video data/sample.mp4 --fit-seconds 120     # learn this scene's "normal"
python run.py --video data/sample.mp4 --preset fast          # CPU, geometry only, no VLM
python run.py --video data/sample.mp4 --preset day           # with the VLM judge (GPU)
python run.py --video data/sample.mp4 --preset live          # alerts as they happen
python demo.py --alerts out/alerts.json --out out/demo.html  # clickable alert timeline
```

Presets: `day`, `night`, `fast`, `accurate`, `live`, `visdrone`. Any setting in `config.yaml`
can be overridden with `--set key=value`.

**Ask the footage a question in words** (uses the index built by `fit.py`):

```bash
python query.py "vehicle stopped on the footpath" --top-k 3
python forensic.py --alerts out/alerts.json --window 0 300   # summary of the first 5 minutes
```

**Hackathon submission** (GPU, e.g. a Kaggle T4/P100). The LoRA adapter downloads automatically on first use:

```bash
python scripts/download_ahc_lora.py        # optional: fetch the adapter ahead of time
python predict_ahc.py --videos <test/videos> --localize --out out/submission.csv
python submit_ahc.py  --manifest <manifest.json> --videos <test/videos> --out out/submission.json
```

**Evaluate the fine-tuned VLM against the zero-shot base model** on held-out data:

```bash
python train/eval_ahc_vlm.py --manifest train/ahc_manifest.jsonl
```

## Training

All training runs on Kaggle GPUs (see [`KAGGLE_RUN.md`](KAGGLE_RUN.md) and [`RUN_ALL_KAGGLE.py`](RUN_ALL_KAGGLE.py)).

| Model | Data | Script |
|---|---|---|
| Aerial object detector (YOLO11s), day and night | VisDrone + a sample of UIT-ADrone, aerial only | `train/build_aerial_dataset.py`, `train/train_aerial.py`, `train/make_night.py` |
| Fire / smoke / flood classifier (YOLO11n-cls) | FloodNet, FASDD-UAV, D-Fire | `train/build_scene_classifier_dataset.py` |
| VLM LoRA for the 12 hackathon classes (QLoRA on Qwen2.5-VL-3B) | Hackathon AHC dataset, 8 frames per event | `train/extract_ahc_frames.py`, `train/finetune_ahc_vlm.py` |

Every fine-tuned model has a mandatory A/B check against the stock model (`scripts/ab_weights.py`,
`train/eval_ahc_vlm.py`), and the result is kept only if it wins on held-out data.
The dataset strategy is explained in [`DATASET_PLAN.md`](DATASET_PLAN.md).

## Results and honest status

- **37 unit tests pass**, and CI also checks that every Python file parses (`.github/workflows/ci.yml`).
- The fire/smoke/flood screen runs at about **1.2 ms per image** (measured during its training run).
- The LoRA checkpoint used here (`ckpt400`) was trained by teammate **Neeraj Gupta**. In his
  evaluation on the hackathon test set it scored **macro-F1 0.437** on its own, and the team's
  combined submission reached **macro-F1 0.61**.
- **Not yet measured in this repo:** end-to-end accuracy, speed and time-to-first-alert of the full
  cascade on real footage. The targets and how to measure them are in
  [`docs/DESIGN.md`](docs/DESIGN.md) §3 and §15.

## Design decisions worth knowing

- **It refuses rather than guesses.** A 2-frame blip gets no verdict; speed anomalies need at least
  20 samples for a baseline; if the VLM gives no score, the fused score is labelled
  `geometric_only` instead of silently becoming 0; AUC is not reported when labels have one class.
- **Day and night are evaluated separately**, so a good day score can't hide a bad night score.
- **Every alert carries the measured facts** (speed, dwell time, zone) next to the VLM's sentence,
  so an operator can check the reasoning.

## Project layout

```
run.py, fit.py            main cascade and scene fitting
predict_ahc.py            hackathon predictions (CSV)   submit_ahc.py  submission JSON
demo.py, query.py,        operator timeline, text search, window summary
forensic.py, eval_run.py  and full evaluation sweep
zones.py                  draw restricted zones by clicking on a frame
config.yaml               every setting in one place
pipeline/                 tracking, events, VLM judge, LoRA loader, fusion, streaming, re-ID, retrieval
train/                    dataset builders and fine-tuning scripts
scripts/                  A/B weights, TensorRT export, economics, small-object recall, face redaction
tests/                    pytest suite (runs without a GPU)
docs/DESIGN.md            full system design (HLD + LLD)
```

## Team and credits

Built for the FlytBase hackathon. Cascade, pipeline, training scripts and submission tooling by
**Yogender Godara**. The fine-tuned AHC LoRA checkpoint
([`hackiit-neeraj/qwen25vl-ahc-lora-ckpt400`](https://huggingface.co/hackiit-neeraj/qwen25vl-ahc-lora-ckpt400))
by **Neeraj Gupta**. Datasets and papers used are listed in [`REFERENCES.md`](REFERENCES.md).
