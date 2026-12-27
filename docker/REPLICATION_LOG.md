---
venue: RAL
year: 2022
repo: wangxiyang2022__DeepFusionMOT
url: https://github.com/wangxiyang2022/DeepFusionMOT
commit: 8f4e2d7
paper: "DeepFusionMOT: A 3D Multi-Object Tracking Framework Based on Camera-LiDAR Fusion With Deep Association"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/run_paper_version.py, docker/check_clear.py, docker/requirements.txt, docker/suggested_fixes.patch
base_image: python:3.8-slim
gpu_required: "no"
data: "detections (RRC, PointRCNN) and KITTI training labels bundled; downloaded: KITTI tracking calib and oxts, 8.4 MB, public server"
demo: "main.py twice on the 21 KITTI tracking training sequences (car), official TrackEval and an own CLEAR count, compared with the README and paper Table IV"
run_command: "docker build -t osrr/wangxiyang2022__deepfusionmot:demo . && docker run --rm --init --cpus=2 --memory=6g osrr/wangxiyang2022__deepfusionmot:demo"
result: partial
result_detail: "HEAD: HOTA 77.86, MOTA 87.44, IDSW 68 (README and paper 77.45, 87.28, 83): slightly better, but AssA (+0.75) and IDSW (-15) are outside the tolerances set beforehand, so the comparison line of the demo prints FAIL; the commit before the April 2023 refactoring (d76eb1c) gives all six README numbers exactly; KITTI test table not evaluated"
fixes: "easydict, PyYAML and tqdm added (missing in requirements.txt; matplotlib is pinned, it otherwise comes with filterpy); versions pinned for Python 3.8; empty files in place of the images, which are only counted; dataset_path set in a temporary copy; for the old commit: Windows path separators replaced and folder lists sorted"
image_size: 1.52 GB
build_minutes: 2
work_minutes: 88
date: "2026-12-27"
---

## Summary

DeepFusionMOT tracks cars in 3D from published 2D and 3D detections, with Kalman filters and four association levels, without a network at run
time. The current code gives slightly better results than the README on the KITTI training set. The README numbers are those of the paper
(Table IV) and were never updated after the refactoring of April 2023: the last commit before it, on the same data, gives all six of them to the
printed digit. The result is `partial` because the current code misses two tolerances written before the first run, and because the
main table of the paper (KITTI test set) can only be scored by the KITTI server.

## Repository

- `main.py`, `config/kitti.yaml`, `tracking/`, `datasets/`; `evaluation/KITTI` has a modified TrackEval copy, the training labels (identical to KITTI's official
  file) and the seqmaps. RRC and PointRCNN detections for training and testing are in `data/detections`.
- The README announces that the 2023 refactoring improved the performance, but its table is unchanged since the first commit (beda751, 2022-02-25).
- The paper uses the training set (sequences 0000-0020) for Tables III and IV and the test set for Table II.

## Steps

1. Criterion written before the first run: HOTA, DetA, AssA, MOTP and MOTA within 0.5 points of the README training row, IDSW within 10; HOTA and MOTA
   within 0.5 of Table IV; two runs byte-identical; own count equal to TrackEval. Sequences: all 21 (8008 frames), as the paper states.
   Running the pre-refactoring commit was foreseen there as an explanation, not as a replacement of the main number.
2. Data: `data_tracking_calib.zip` and `data_tracking_oxts.zip` from KITTI's public S3 address, no login. The README lists a `pose` folder, but the code reads `oxts`.
3. Images (15 GB) not downloaded: `main.py` uses them to count the frames and passes each one to a drawing call that is commented out. Empty files
   `000000.png`, ... stand in for them. The number per sequence was checked against the directory of the official image archive: equal for all 21.
4. `requirements.txt` lacks `easydict`, `PyYAML` and `tqdm`. `matplotlib`, needed by the evaluation, is not listed either, but `filterpy` installs it. `lap` is not listed either, so
   the SciPy assignment is used; `lap` was not tried.
5. The first attempt was stopped by hand, without a result, because the run needs about 10 minutes and its time limit was too short. The two runs now go in parallel.
6. The current code: AssA and IDSW outside the tolerance, both better than the README. The criterion was kept.
7. The commit d76eb1c: needs `numba`; paths are written with `\\` (Windows), replaced by `/`; it pairs files by the order of `os.listdir`, so
   the order is sorted. Nothing else changed.

## Result

KITTI tracking training set, car, RRC + PointRCNN, TrackEval 12c8791, 21 sequences:

| | HOTA | DetA | AssA | MOTA | MOTP | IDSW | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| README, training row | 77.45 | 75.35 | 79.85 | 87.28 | 86.60 | 83 | - | - | - |
| Paper, Table IV | 77.45 | - | - | 87.28 | - | - | - | - | - |
| Current code (8f4e2d7) | 77.86 | 75.44 | 80.60 | 87.44 | 86.61 | 68 | 21804 | 688 | 2266 |
| Before the refactoring (d76eb1c) | 77.45 | 75.35 | 79.85 | 87.28 | 86.60 | 83 | 21733 | 643 | 2337 |

Both versions: two runs byte-identical; TP, FP, FN, IDSW, MOTA and MOTP of the own script equal TrackEval. The bundled TrackEval copy gives the same
numbers for the current code. For information, the 11 sequences of `evaluate_tracking.seqmap`: HOTA 79.88, MOTA 90.30, IDSW 20 (current code).

```
[demo] 21 sequences, 8008 frames
[demo] run1: tracker speed 15.059561264541827 frames/s, load (3.08251953125, 2.9912109375, 2.4296875)
[demo] run2: tracker speed 14.991572796919634 frames/s, load (2.99560546875, 2.974609375, 2.42724609375)
[demo] TrackEval, 21 sequences: HOTA 77.861  DetA 75.442  AssA 80.598  MOTA 87.445  MOTP 86.605  TP 21804  FP 688  FN 2266  IDSW 68
[demo] own check, 21 sequences: TP 21804  FP 688  FN 2266  IDSW 68  MOTA 87.445  MOTP 86.605
[demo] TrackEval, 11 val sequences (information): HOTA 79.876  DetA 77.522  AssA 82.613  MOTA 90.297  MOTP 86.235  TP 7871  FP 285  FN 508  IDSW 20
[demo] metric   ours     README   diff    limit
[demo] HOTA     77.86    77.45   +0.41  0.5  ok
[demo] DetA     75.44    75.35   +0.09  0.5  ok
[demo] AssA     80.60    79.85   +0.75  0.5  OUT
[demo] MOTP     86.61    86.60   +0.01  0.5  ok
[demo] MOTA     87.44    87.28   +0.16  0.5  ok
[demo] IDSW     68.00    83.00  -15.00  10  OUT
[demo] paper Table IV (HOTA 77.45, MOTA 87.28) within 0.5: True
[demo] runs byte-identical: True; own check equals TrackEval: True
[demo] RESULT: FAIL
```

`run_paper_version.py`:

```
[paper version] TrackEval, 21 sequences: HOTA 77.450  DetA 75.349  AssA 79.854  MOTA 87.275  MOTP 86.602  TP 21733  FP 643  FN 2337  IDSW 83
[paper version] own check: TP 21733  FP 643  FN 2337  IDSW 83  MOTA 87.275  MOTP 86.602
[paper version] all six README numbers within 0.01: True
```

Speed, on a shared machine with load 2 to 4: about 14 frames/s for the current code (two runs in parallel) and 137 to 150 for the old one; paper 104. The current
code reads and converts the whole OXTS file of the sequence in every frame, inside the timed part (`DeepFusionMOT.update`); this explains only a part of the difference (see "Test of this branch").

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/wangxiyang2022__DeepFusionMOT.git
cd wangxiyang2022__DeepFusionMOT
docker build -t osrr/wangxiyang2022__deepfusionmot:demo .
docker run --rm --init osrr/wangxiyang2022__deepfusionmot:demo                                  # current code, about 11 min
docker run --rm --init osrr/wangxiyang2022__deepfusionmot:demo python run_paper_version.py      # code of the paper, about 2 min
```

The first command prints `COMPARISON ... FAIL` because of the tolerances above, and `INSTALLATION ... PASS`. The container needs network for 8.4 MB. To keep the track files add
`-u $(id -u):$(id -g) -v <out>:/out`, with `<out>` an existing folder.

## Limitations / notes

- Not evaluated: Table II (test set; labels are secret, the server needs an account), Table I (nuScenes, no code here), and Table III with appearance
  features and the other detector pairs of Table IV
  (YOLOv3 detections were in the repository at commit 832ab54; not tried).
- The README and paper differ by 0.01 for the test row (AssA 80.05 and 80.06, MOTA 84.63 and 84.64).
- The refactored code adds ego-motion compensation from OXTS, which the paper names as future work; thus the current code is not exactly the method of the paper.
  Other changes were not listed, and the gain was not attributed to a single one.
- `main.py --cfg <file>` ends with an error in the evaluation, whose argument parser does not know `--cfg` (confirmed in "Test of this branch"): edit `config/kitti.yaml`.

## Reviewer note (2026-12-27)

`run_paper_version.py` was run again on the final image: the same six README numbers. The label stays `partial` because the criterion, written beforehand, is about the current code; for the KITTI training row of the paper itself, the code of the time reproduces it exactly.

## Test of this branch

Everything was built and run again on a second computer (CPU only, 2 cores, shared, load 8 to 21), from the files of this branch.

- `run_demo.py` and `run_paper_version.py` give the same numbers as above, to the last printed digit. The demo now ends with two lines,
  `INSTALLATION` (PASS) and `COMPARISON` (FAIL: AssA and IDSW, both better than the README). The limits are unchanged.
- **3D metric.** `cost_calculate` in `tracking/matching.py` calls `giou_3d(det, trk, cost_func)`, but the third parameter of `giou_3d` is
  `reactivate_track`. `metric` thus keeps its default, and `metric_3d: iou_3d` computes GIoU, with the threshold of `iou_3d` (0.01).
  With `metric=cost_func` (OXTS file read once in all three rows):

  | `metric_3d` (threshold) | code | HOTA | DetA | AssA | MOTA | MOTP | IDSW | TP | FP | FN |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `iou_3d` (0.01) | released | 77.86 | 75.44 | 80.60 | 87.44 | 86.61 | 68 | 21804 | 688 | 2266 |
  | `iou_3d` (0.01) | corrected | 77.94 | 75.48 | 80.72 | 87.53 | 86.59 | 49 | 21829 | 712 | 2241 |
  | `giou_3d` (-0.2) | released and corrected, identical files | 77.85 | 75.46 | 80.55 | 87.48 | 86.60 | 54 | 21821 | 710 | 2249 |

- **Speed** of the timed part, all 21 sequences, frames per second of CPU time (wall time is within 1 %):

  | Code | frames/s |
  | --- | --- |
  | Released | 25.4 |
  | OXTS file read once per sequence | 40.0 |
  | The same, and the calibration file read once | 43.6 |
  | OXTS file read once, and the metric corrected | 93.5 |
  | Before the refactoring (d76eb1c) | 267.7 |

  The first two changes leave the 21 track files byte-identical. One run each; the speed of the computer varies with its load.
- `main.py --cfg config/kitti.yaml` runs the whole tracking and then ends with exit code 2: `error: unrecognized arguments: --cfg config/kitti.yaml`.
  With `parse_known_args()` in `run_kitti.py` it ends normally.
- `tracking_seqs: [5, 6]` runs the sequences 0000 and 0001, because `main.py` uses the position in the list, not the number. The default list is not affected.
- In a clean Python 3.8 with `requirements.txt` (with the CPU version of torchvision and the headless OpenCV), `main.py` stops at `tqdm`, then at
  `easydict`, then at `yaml`. With these three packages all imports work, also those of the evaluation. Only the imports were tested with these unpinned versions.
- `docker/suggested_fixes.patch` contains the metric, OXTS, `--cfg` and `requirements.txt` changes. It is not applied in the image.
