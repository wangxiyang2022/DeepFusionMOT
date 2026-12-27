"""Run the code as it was before the refactoring of April 2023 (commit d76eb1c).

Same data and evaluators as run_demo.py. The copy in the image differs from the
commit only in the path separator (the authors used Windows: "\\\\" -> "/"), and
os.listdir is sorted, because main.py pairs files by their order in the folder.
"""
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OLD = Path("/opt/deepfusion_old")


def inner():
    listdir = os.listdir
    os.listdir = lambda *args: sorted(listdir(*args))
    sys.path[0] = os.getcwd()
    runpy.run_path("main.py", run_name="__main__")


def main():
    import check_clear
    import run_demo as demo

    full = demo.seqmap("evaluate_tracking.seqmap.training")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        demo.prepare(root, full)
        work = root / "work"
        shutil.copytree(OLD, work)
        train = work / "datasets/kitti/train"
        (train / "calib_train").symlink_to(root / "training/calib")
        (train / "image_02_train").symlink_to(root / "training/image_02")
        with open(demo.OUT / "paper_version.log", "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "inner"], cwd=work, check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=1500)
        dest = demo.OUT / "paper_version/data"
        shutil.rmtree(dest.parent, ignore_errors=True)
        shutil.copytree(work / "results/train/data", dest)
        got = demo.official("paper_version", full, root)
    own = check_clear.evaluate(demo.GT / "label_02", dest, full)
    demo.show("[paper version] TrackEval, 21 sequences:", got)
    demo.show("[paper version] own check:", own)
    equal = all(abs(got[k] - v) <= 0.01 for k, v in demo.README.items())
    print("[paper version] all six README numbers within 0.01:", equal)


if __name__ == "__main__":
    if sys.argv[1:] == ["inner"]:
        inner()
    else:
        main()
