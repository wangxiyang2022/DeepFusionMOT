"""Run DeepFusionMOT on the KITTI tracking training set and compare with the README.

The authors' main.py runs unchanged in a temporary copy of the repository; only
dataset_path in the copied config is set. main.py uses the images just to count
the frames, so empty files with the right names stand in for them.

Environment: OUT_DIR (default /out), RUNS (default 2), REPO (default: this one).
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import check_clear

sys.path.insert(0, "/opt/TrackEval")
import trackeval  # noqa: E402

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parent.parent))
OUT = Path(os.environ.get("OUT_DIR", "/out"))
URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_%s.zip"
SHA = {"calib": "281b8824e82a0710685d0ab641d3f243cffb7af05aebfda550ecfa225742c463",
       "oxts": "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de"}
README = {"HOTA": 77.45, "DetA": 75.35, "AssA": 79.85,
          "MOTP": 86.60, "MOTA": 87.28, "IDSW": 83}
PAPER = {"HOTA": 77.45, "MOTA": 87.28}  # Table IV, PointRCNN + RRC
TOL = {"IDSW": 10}  # all others 0.5 points
GT = REPO / "evaluation/KITTI/data/gt"


def seqmap(name):
    lengths = {}
    for line in (GT / name).read_text().splitlines():
        f = line.split()
        if len(f) == 4:
            lengths[f[0]] = int(f[3])
    return lengths


def prepare(root, lengths):
    zips = OUT / "kitti_zips"
    zips.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA.items():
        path = zips / f"{name}.zip"
        if not path.exists():
            with urllib.request.urlopen(URL % name, timeout=60) as src:
                path.write_bytes(src.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"[demo] checksum of {path} is wrong")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(root)
    for seq, n in lengths.items():
        folder = root / "training/image_02" / seq
        folder.mkdir(parents=True)
        for i in range(n):
            (folder / f"{i:06d}.png").touch()


def track(root, tag):
    work = root / tag
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git"))
    cfg = work / "config/kitti.yaml"
    cfg.write_text(re.sub(r"(?m)^dataset_path:.*$", f"dataset_path: '{root}'",
                          cfg.read_text()))
    with open(OUT / f"{tag}.log", "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "main.py"], cwd=work, check=True,
                       stdout=log, stderr=subprocess.STDOUT, timeout=3000)
    dest = OUT / tag / "data"
    shutil.rmtree(OUT / tag, ignore_errors=True)
    shutil.copytree(work / "results/KITTI/data", dest)
    text = (OUT / f"{tag}.log").read_text(encoding="utf-8")
    print(f"[demo] {tag}: tracker speed", re.search(r"FPS = ([\d.]+)", text)[1],
          "frames/s, load", os.getloadavg())
    return dest


def official(tag, lengths, root):
    gt = root / f"gt_{len(lengths)}"
    if not gt.exists():
        shutil.copytree(GT / "label_02", gt / "label_02")
        (gt / "evaluate_tracking.seqmap.training").write_text(
            "\n".join(f"{s} empty 000000 {n:06d}" for s, n in lengths.items()) + "\n")
    quiet = {"PRINT_CONFIG": False, "PRINT_RESULTS": False, "TIME_PROGRESS": False,
             "PLOT_CURVES": False, "OUTPUT_SUMMARY": False,
             "OUTPUT_DETAILED": False, "OUTPUT_EMPTY_CLASSES": False}
    data = trackeval.datasets.Kitti2DBox({
        "GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(OUT), "TRACKERS_TO_EVAL": [tag],
        "CLASSES_TO_EVAL": ["car"], "SPLIT_TO_EVAL": "training", "PRINT_CONFIG": False})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False})]
    res, _ = trackeval.Evaluator(quiet).evaluate([data], metrics)
    car = res["Kitti2DBox"][tag]["COMBINED_SEQ"]["car"]
    out = {k: 100 * float(car["HOTA"][k].mean()) for k in ("HOTA", "DetA", "AssA")}
    out.update({k: 100 * float(car["CLEAR"][k]) for k in ("MOTA", "MOTP")})
    out.update({k: int(car["CLEAR"][n]) for k, n in (
        ("TP", "CLR_TP"), ("FP", "CLR_FP"), ("FN", "CLR_FN"), ("IDSW", "IDSW"))})
    return out


def show(title, values):
    print(title, "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                           for k, v in values.items()))


def main():
    full = seqmap("evaluate_tracking.seqmap.training")
    part = seqmap("evaluate_tracking.seqmap")
    print(f"[demo] {len(full)} sequences, {sum(full.values())} frames")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root, full)
        tags = [f"run{i + 1}" for i in range(int(os.environ.get("RUNS", "2")))]
        with ThreadPoolExecutor(2) as pool:  # two processes, one core each
            runs = list(pool.map(lambda tag: track(root, tag), tags))
        same = all((runs[0] / f"{s}.txt").read_bytes() == (r / f"{s}.txt").read_bytes()
                   for r in runs[1:] for s in full)
        got = official("run1", full, root)
        val = official("run1", part, root)
    own = check_clear.evaluate(GT / "label_02", runs[0], full)
    show("[demo] TrackEval, 21 sequences:", got)
    show("[demo] own check, 21 sequences:", own)
    show(f"[demo] TrackEval, {len(part)} val sequences (information):", val)
    print("[demo] metric   ours     README   diff    limit")
    outside = []
    for key, ref in README.items():
        diff, limit = got[key] - ref, TOL.get(key, 0.5)
        better = diff < 0 if key == "IDSW" else diff > 0
        verdict = "ok"
        if abs(diff) > limit:
            verdict = "OUT, better than the README" if better else "OUT, worse than the README"
            outside.append(key)
        print(f"[demo] {key:5s} {got[key]:8.2f} {ref:8.2f} {diff:+7.2f}  {limit}  {verdict}")
    paper = all(abs(got[k] - v) <= 0.5 for k, v in PAPER.items())
    agree = all(abs(own[k] - got[k]) < 1e-6 for k in own)
    print(f"[demo] paper Table IV (HOTA 77.45, MOTA 87.28) within 0.5: {paper}")
    print(f"[demo] runs byte-identical: {same}; own check equals TrackEval: {agree}")
    print("[demo] INSTALLATION (runs identical, both evaluations agree):",
          "PASS" if same and agree else "FAIL")
    print("[demo] COMPARISON (all differences within the limits):",
          "PASS" if paper and not outside else f"FAIL ({', '.join(outside) or 'Table IV'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
