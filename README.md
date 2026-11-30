# HealthcareModel

Models for care settings (hospital wards, waiting rooms, homes), built as small classifiers on **short sequences of keypoints** instead of video models: a pose or hand model per frame removes background, clothing and lighting, so the classifier only sees motion and stays tiny. Engines are TensorRT, everything runs on the GPU. Moved out of [ModelTemplate](https://github.com/tuan2k33/ModelTemplate) (`ActionClassifier/`) on 2026-11-30 with its history.

```
video -> keypoint model per frame (each person or hand, tracked)
      -> short window stacked: [T frames, K keypoints, (x, y, conf)], normalized per person (centre, scale)
      -> small classifier -> label per frame -> rules -> events
```

| Folder | Task | Keypoints | Status |
|---|---|---|---|
| [handwash](handwash/README.md) | WHO hand-washing steps and the 40 s rule, camera above the sink | MediaPipe Hands as one TensorRT engine, 2 x 21 | test videos: 87.6% of frames (+-1 s), short or incomplete washes caught 80% with 0.8% false alarms |
| posture (planned) | walking, sitting down, standing still, lying, falling (sudden change, e.g. standing -> lying -> sitting up) from 2 s windows | body pose | to build |
| stillness (planned) | event when a person stays still too long (suspected loss of consciousness), so staff take a look; not a diagnosis | body pose + motion | to build |

## Plan: posture, falls, stillness

- Cameras: waiting areas of a clinic, or a home.
- People: detector -> tracker -> body pose on each person's crop (top-down), because single-person pose models are out of scope for crowded frames.
- Posture and falls: a 2 s window classifier, like the 1 s window of handwash, then a whole-video model with Viterbi if the labels flicker.
- Stillness: a rule on top (no keypoint or pixel motion for N seconds); it raises an event for a person to check, it does not claim a medical condition.
- Candidates checked for commercial use (2026-11-30): MediaPipe Pose Landmarker (Apache-2.0, Google's own data), RF-DETR Keypoint (Apache-2.0, COCO, preview); fall data that allows commercial use: CAUCAFall (CC BY 4.0) and GMDCSA24 (MIT), about 260 clips in all, so own recordings are likely needed. UR Fall, Le2i, OOPS, NTU RGB+D and OmniFall are non-commercial.

## License

Code: [GNU AGPL-3.0](LICENSE), as in ModelTemplate where it was written. Models keep their own licenses: MediaPipe Hands is Apache-2.0. Every model used here must allow commercial use.

## AI Disclosure

Written with Claude Code (Anthropic) under the author's direction: the author chooses what to build and which approaches to keep or drop, and reviews the results. The measurements quoted in the READMEs come from runs on the author's machine.
