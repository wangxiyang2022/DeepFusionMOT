"""Independent CLEAR count (KITTI rules, class car), without TrackEval code."""
import collections

import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    frames = collections.defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            f = line.split()
            if f:
                frames[int(f[0])].append(
                    (int(f[1]), f[2].lower(), float(f[3]), float(f[4]),
                     np.array(f[6:10], dtype=float)))
    return frames


def overlap(a, b, over_first=False):
    out = np.zeros((len(a), len(b)))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            w = min(p[2], q[2]) - max(p[0], q[0])
            h = min(p[3], q[3]) - max(p[1], q[1])
            if w > 0 and h > 0:
                area = (p[2] - p[0]) * (p[3] - p[1])
                total = area if over_first else (
                    area + (q[2] - q[0]) * (q[3] - q[1]) - w * h)
                out[i, j] = w * h / total
    return out


def match(score, valid):
    """Best assignment by score, limited to the valid pairs."""
    score = np.where(valid, score, 0)
    rows, cols = linear_sum_assignment(-score)
    return [(r, c) for r, c in zip(rows, cols) if score[r, c] > 0]


def sequence(gt_file, trk_file, n_frames):
    gt_all, trk_all = read(gt_file), read(trk_file)
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    last_id, prev = {}, {}
    for t in range(n_frames):
        rows = gt_all.get(t, [])
        gt = [g for g in rows if g[1] in ("car", "van")]
        care = [g[4] for g in rows if g[1] == "dontcare"]
        trk = [k for k in trk_all.get(t, []) if k[1] == "car"]
        iou = overlap([g[4] for g in gt], [k[4] for k in trk])
        good = [g[1] == "car" and g[2] <= 0 and g[3] <= 2 for g in gt]
        drop, matched = set(), set()
        for r, c in match(iou, iou >= 0.5):
            matched.add(c)
            if not good[r]:
                drop.add(c)
        inside = overlap([k[4] for k in trk], care, over_first=True)
        for c, k in enumerate(trk):
            small = k[4][3] - k[4][1] <= 25
            if c not in matched and (small or (inside[c] > 0.5).any()):
                drop.add(c)
        g_keep = [i for i, ok in enumerate(good) if ok]
        k_keep = [c for c in range(len(trk)) if c not in drop]
        sub = iou[np.ix_(g_keep, k_keep)]
        g_ids = [gt[i][0] for i in g_keep]
        k_ids = [trk[c][0] for c in k_keep]
        bonus = np.array([[1000.0 * (prev.get(g) == k) for k in k_ids]
                          for g in g_ids]).reshape(sub.shape)
        pairs = match(sub + bonus, sub >= 0.5) if sub.size else []
        now = {}
        for r, c in pairs:
            g, k = g_ids[r], k_ids[c]
            idsw += g in last_id and last_id[g] != k
            last_id[g] = now[g] = k
            iou_sum += sub[r, c]
        if g_ids and k_ids:
            prev = now
        tp += len(pairs)
        fn += len(g_ids) - len(pairs)
        fp += len(k_ids) - len(pairs)
    return np.array([tp, fp, fn, idsw, iou_sum])


def evaluate(gt_dir, trk_dir, lengths):
    tp, fp, fn, idsw, iou_sum = sum(
        sequence(f"{gt_dir}/{s}.txt", f"{trk_dir}/{s}.txt", n)
        for s, n in lengths.items())
    return {"TP": int(tp), "FP": int(fp), "FN": int(fn), "IDSW": int(idsw),
            "MOTA": 100 * (tp - fp - idsw) / (tp + fn),
            "MOTP": 100 * iou_sum / tp}
