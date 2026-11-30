# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Goal

Action recognition trained as small classifiers on short keypoint sequences (hands, body pose), TensorRT engines on the GPU; each folder is one task and doubles as a recipe for the next. Moved out of ModelTemplate (`ActionClassifier/`) on 2026-11-30 with its history. One folder per task, each with its own README (results, options, limits); read it before changing one.

- `handwash/` — WHO hand-washing step and washing time from MediaPipe hand landmarks. `hands.py` rebuilds MediaPipe HandLandmarker (palm detector, fixed-shape 2-hand NMS, GridSample rotated crop, landmarks, tracking state in/out) as one TensorRT graph; `train.py` (TCN, `Window` = filling + normalization + TCN exported as the classifier engine), `run.py` (video -> both engines -> step per frame + washing time, alerts), `pskus_eval.py` (whole PSKUS, the settled scoring: frames +-1 s, 40 s rule), `seg.py` (whole-video MS-TCN, train/eval by DataSet split, the default model of `run.py`). METC data in `data/handwash/metc`, PSKUS in `data/handwash/pskus`.
- Planned: posture / falls (2 s windows of body pose) and stillness events; plan in the root README.

## Commands

No build or test suite. Scripts run **from inside their folder** (they import siblings and use relative `data/`, `cache/`, `weight/`, all git-ignored). Venv: `.venv` -> `~/.dev/venvs/ActionRecognition` (inherits the shared env: torch, TensorRT 11, onnx, onnxruntime, opencv). Needs an NVIDIA GPU and `trtexec` on `PATH`; `hands.py` converts MediaPipe's TFLite once with `uv run --with tf2onnx`.

```bash
cd handwash && python seg.py eval weight/seg-v2-s0 weight/seg-v2-s1 --set test --tta --soft --penalty 5 --alert 2   # default ensemble on the landmark caches (no videos needed)
cd handwash && python run.py video.mp4 --out out/video.mp4
cd handwash && python extract.py --mode engine --conf 0.3   # landmarks from videos -> cache/kpt-engine-0.3
cd handwash && python train.py --kpt cache/kpt-engine-0.3 --head tcn --fill copy --rate 10 --seconds 1 --anchor center --name tcn-r10-s1-center-v2
```

The landmark caches `handwash/cache/kpt-engine-0.3` and `cache/kpt-pskus` are the only copy of the PSKUS/METC landmarks since `~/.dev/data` was wiped (2026-11-28): never delete them.

## Rules

- Every model must allow commercial use (weights and, where known, training data).
- Stillness is an event for staff to check (suspected loss of consciousness), never a diagnosis.
- Report frame accuracy at +-0.5 s and +-1 s; judge on test, tune on val only.
- Videos written by scripts are H264; inputs/outputs stay in the project. No AI trailers in commits; AI disclosure is in the README.

## Lessons (handwash)

- MediaPipe Hands beats every YOLO hand model on top-down sinks (YOLO models found 22-52% of hands).
- Rebuilding MediaPipe as one TensorRT graph with fixed-shape NMS works. Removing duplicate hands by landmarks (box IoU cannot, washing hands overlap) let the detection threshold drop to 0.3: hand recall 52% -> 67-69%. Replaying a CUDA graph cut the Python launch cost from 4.5 to 0.01 ms per frame.
- For the missing hand, copying the other one beats zeros by about 2 points, and hand dropout 0.3 helps. Interpolating missing hands and 20 fps (repeated frames) did not help.
- Window length follows step duration: hospital staff switch every ~2.6 s, so 10 fps x 1 s labelled at the window middle. Judge on hospital-like footage, not METC.
- A camera that does not see the palms (PSKUS DataSet5 camera105) finds no hands at all.
- Whole-video MS-TCN (`seg.py`) + Viterbi beats the window model and stops the flicker. Split PSKUS by DataSet (val 10 + 11, test 2 + 7, never random videos). Crop training videos to 300 s (a 45 min one runs the 4 GB GPU out of memory). Judge "step done" by expected seconds (sum of probabilities >= 2 s), not by the Viterbi path, which erases short steps.
- Only 38% of step frames have both hands; improving that needs the videos again (the caches hold the old detections).
