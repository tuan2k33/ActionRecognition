# SPRINT (2026-11-30)

## Goal

(nháp, chờ user xác nhận)

Posture / falls from 2 s windows of body pose (walking, sitting down, standing still, lying, falling), and a stillness event for staff to check.

## Done when

(chờ user điền)

## Doing: nothing open

Repo created 2026-11-30 from ModelTemplate `ActionClassifier/` (history kept), pushed to github.com/tuan2k33/ActionRecognition (public, Apache-2.0). `seg.py eval` on test gives the same numbers (87.6 / 86.0, either rule 0.8% FA / 80.4% caught).

## Next
- Posture / falls (user's design): 2 s windows of body pose -> walking, sitting down, standing still, lying, falling (sudden change such as standing -> lying -> sitting up). Pose model: MediaPipe Pose Landmarker or RF-DETR Keypoint (both Apache-2.0) on person crops (top-down). Data: CAUCAFall (CC BY 4.0) + GMDCSA24 (MIT), ~260 clips; the rest of the public fall sets are non-commercial, so own recordings are likely needed. Cameras: clinic waiting areas or homes.
- Stillness event: no motion for N s -> event for staff to check (suspected loss of consciousness, not a diagnosis).
- Person detector + tracker for those (no YOLO: license).
- Handwash hand recall (only 38% of step frames have both hands): try a palm search on a fixed sink crop and around the tracked hand; needs PSKUS videos again (DataSet 7 is enough to compare).
- Handwash: `run.py` end to end on a real video (none left); the top of `handwash/README.md` still describes the window model as default, refresh it.

## Stuck
- `~/.dev/data` was wiped on 2026-11-28 (METC, PSKUS videos). Training and evaluation run on the landmark caches in `handwash/cache/`; anything that changes hand detection needs the videos re-downloaded (links in handwash/README.md).
