"""Write the AHC upload JSON (schema 1.0) from manifest.json + test videos.

Kaggle GPU (this is the real run):

    python submit_ahc.py --manifest /kaggle/input/<slug>/manifest.json \\
        --videos /kaggle/input/<slug>/datasets/AHC_full/test/videos \\
        --out /kaggle/working/submission.json

Local CPU smoke (AMD Radeon is NOT used by the CPU PyTorch wheel):

    python submit_ahc.py --manifest ../manifest.json \\
        --videos ../datasets/AHC_full/test/videos \\
        --out ../out/submission.json --ids T001 --max-pixels 100352
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))

from predict_ahc import (
    AHCPredictor, HazardScreen, _as_bool, _coerce_class, predict_video, video_duration,
)


def _pct(xs, p):
    if not xs:
        return 0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return int(round(s[i]))


def _runtime(times_ms, frames, chunks, e2e_ms, model_name="vision-language-model"):
    n = len(times_ms)
    total = int(round(sum(times_ms))) if times_ms else 0
    return {
        "frames_processed": int(frames),
        "chunks_processed": int(chunks),
        "end_to_end_internal_time_ms": int(round(e2e_ms)),
        "model_runtimes": [{
            "model_name": model_name,
            "call_count": n,
            "total_time_ms": total,
            "average_time_ms": int(round(total / n)) if n else 0,
            "p50_time_ms": _pct(times_ms, 50),
            "p95_time_ms": _pct(times_ms, 95),
            "max_time_ms": int(round(max(times_ms))) if times_ms else 0,
        }],
    }


def _n_windows(duration, level, window_sec):
    if level <= 1:
        return 1
    return max(4, min(30, int(round(duration / window_sec))))


def _hardware():
    try:
        import torch
        if torch.cuda.is_available():
            return f"1x {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU (PyTorch has no CUDA; AMD Radeon is not used)"


def _wrap_timed(pred):
    times = []
    inner = pred.predict_window

    def predict_window(video_path, t0, t1):
        t = time.perf_counter()
        out = inner(video_path, t0, t1)
        times.append((time.perf_counter() - t) * 1000.0)
        return out

    pred.predict_window = predict_window
    return times


def load_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    videos = data.get("videos")
    if not videos:
        raise SystemExit(f"[submit] no videos[] in {path}")
    return data.get("schema_version", "1.0"), videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="../manifest.json")
    ap.add_argument("--videos", default="../datasets/AHC_full/test/videos")
    ap.add_argument("--out", default="../out/submission.json")
    ap.add_argument("--base", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--adapter", default="weights/qwen25vl-ahc-lora-ckpt400")
    ap.add_argument("--max-pixels", type=int, default=401408)
    ap.add_argument("--max-frames", type=int, default=3)
    ap.add_argument("--window-sec", type=float, default=8.0,
                    help="Level 2/3 chunk length; ~30 chunks on a 240s clip")
    ap.add_argument("--ids", default="",
                    help="comma-separated video_ids to run (smoke). Empty = all")
    ap.add_argument("--check-only", action="store_true",
                    help="list videos vs manifest, do not load the VLM")
    ap.add_argument("--submission-id", default="my-run-01")
    ap.add_argument("--model-name", default="my-near-real-time-vad")
    ap.add_argument("--hazard-weights", default="weights/scene_hazard/weights/best.pt")
    a = ap.parse_args()

    schema, rows = load_manifest(a.manifest)
    want = {x.strip() for x in a.ids.split(",") if x.strip()}
    if want:
        rows = [r for r in rows if r["video_id"] in want]
    vdir = Path(a.videos)

    missing = [r["video_id"] for r in rows if not (vdir / f"{r['video_id']}.mp4").exists()]
    print(f"[submit] {len(rows)} videos in manifest slice, "
          f"{len(rows) - len(missing)} files present, missing={missing or 'none'}")
    if a.check_only:
        return

    import torch
    use_4bit = torch.cuda.is_available()
    if not use_4bit:
        print("[submit] no CUDA - 4-bit bitsandbytes is NVIDIA-only. "
              "Loading on CPU (slow, high RAM). AMD Radeon is not attached.")
        if a.max_pixels > 200704:
            a.max_pixels = 200704
            print(f"[submit] dropped max_pixels to {a.max_pixels} for CPU RAM")

    wall0 = time.perf_counter()
    pred = AHCPredictor(a.base, a.adapter, a.max_pixels, a.max_frames,
                        load_4bit=use_4bit)
    vlm_times = _wrap_timed(pred)

    screen = None
    hz = Path(a.hazard_weights)
    if hz.exists():
        screen = HazardScreen(str(hz), 0.80)
        print(f"[submit] hazard screen {hz}")

    predictions = []
    for i, row in enumerate(rows, 1):
        vid = row["video_id"]
        level = int(row.get("level") or 1)
        path = vdir / f"{vid}.mp4"
        vlm_times.clear()
        t_vid = time.perf_counter()
        events = []
        frames = chunks = 0

        if not path.exists():
            print(f"[submit] {vid}: MISSING FILE")
            predictions.append({
                "video_id": vid,
                "events": [],
                "runtime_metadata": _runtime([], 0, 0, (time.perf_counter() - t_vid) * 1000),
            })
            continue

        duration = video_duration(path)
        localize = level >= 2
        n_win = _n_windows(duration, level, a.window_sec)
        try:
            result, span = predict_video(pred, path, localize, n_win)
        except Exception as e:
            print(f"[submit] {vid}: FAILED {type(e).__name__}: {e}")
            result, span = None, None

        if result is None:
            predictions.append({
                "video_id": vid,
                "events": [],
                "runtime_metadata": _runtime(
                    list(vlm_times), 0, 0, (time.perf_counter() - t_vid) * 1000),
            })
            continue

        raw, duration = result
        cls = _coerce_class((raw or {}).get("class_name")) or "normal"
        if screen is not None and cls == "normal":
            hz_name, p = screen.screen(path, 0.0, duration, a.max_frames)
            if hz_name:
                print(f"[submit] {vid}: hazard screen {cls} -> {hz_name} p={p:.2f}")
                cls = hz_name
                raw = dict(raw or {})
                raw["description"] = raw.get("description") or f"{hz_name} detected by hazard screen"

        is_anom = cls != "normal"
        desc = str((raw or {}).get("description") or "").strip() \
            or ("no target anomaly observed" if not is_anom else f"{cls} observed")
        if is_anom:
            t0 = t1 = None
            if level >= 2:
                if span:
                    t0, t1 = float(span[0]), float(span[1])
                else:
                    t0, t1 = 0.0, float(duration)
            events = [{
                "class_name": cls,
                "start_time_sec": t0,
                "end_time_sec": t1,
                "explanation": desc.replace("\n", " "),
            }]

        chunks = max(1, len(vlm_times))
        frames = chunks * a.max_frames
        e2e = (time.perf_counter() - t_vid) * 1000
        predictions.append({
            "video_id": vid,
            "events": events,
            "runtime_metadata": _runtime(list(vlm_times), frames, chunks, e2e),
        })
        print(f"[submit] {i}/{len(rows)} {vid} L{level}: "
              f"{events[0]['class_name'] if events else 'normal'} "
              f"({e2e:.0f} ms, {len(vlm_times)} VLM calls)", flush=True)

    wall_ms = int(round((time.perf_counter() - wall0) * 1000))
    out = {
        "schema_version": "1.0",
        "submission_id": a.submission_id,
        "model_name": a.model_name,
        "run_metadata": {
            "total_wall_time_ms": wall_ms,
            "max_parallel_videos": 1,
            "hardware": _hardware(),
        },
        "predictions": predictions,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[submit] wrote {out_path} ({wall_ms} ms wall, schema {schema})")
    if pred.zero_shot:
        print("[submit] REMINDER: zero-shot base, adapter did not attach")


if __name__ == "__main__":
    main()
