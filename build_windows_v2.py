"""
build_windows_v2.py  (memory-safe revision)
============================================
Builds the windowed dataset without loading everything into RAM at once.

Key fix over the killed version
--------------------------------
- Caps windows per trace (--max-per-trace, default 400).
- Saves each trace's windows to a temp .npy, then concatenates at the end.
- Result: peak RAM ~ ONE trace at a time (~400 MB), not 14 GB.

Usage
-----
python build_windows_v2.py \
    --h5 /home/bytewizard-018/chameleon_segmentation/data/BASE/chameleon_base_chunk_1.h5

# Quick test with fewer traces/windows
python build_windows_v2.py --h5 /path/to/file.h5 --max-per-trace 200 --n-train-traces 5
"""

import argparse, os
import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

WINDOW_SIZE = 10_000
STRIDE      = 50_000   # wide stride → fewer windows/trace → manageable RAM
FS          = 125e6
HP_CUTOFF   = 125_000


def design_hp():
    return butter(4, HP_CUTOFF / (0.5 * FS), btype='high', output='sos')


def preprocess(trace, sos):
    t = sosfiltfilt(sos, trace.astype(np.float64))
    return ((t - t.mean()) / (t.std() + 1e-8)).astype(np.float32)


def label_window(left, right, co_mask, co_starts):
    if co_mask[left:right].mean() == 0:
        return 0           # noise
    for s in co_starts:
        if left <= int(s) < right:
            return 1       # AES start
    return 2               # AES middle


def process_one_trace(raw, starts, ends, sos, max_per_class, rng):
    """Extract windows from ONE trace. Returns (X, y) balanced to max_per_class."""
    trace = preprocess(raw, sos)
    T     = len(trace)

    co_mask = np.zeros(T, dtype=bool)
    for s, e in zip(starts, ends):
        co_mask[max(0, int(s)): min(T, int(e))] = True

    by_class = {0: [], 1: [], 2: []}
    for left in range(0, T - WINDOW_SIZE + 1, STRIDE):
        right = left + WINDOW_SIZE
        lbl   = label_window(left, right, co_mask, starts)
        by_class[lbl].append(trace[left:right].copy())

    X, y = [], []
    for c, windows in by_class.items():
        if not windows:
            continue
        arr = np.stack(windows)
        if len(arr) > max_per_class:
            idx = rng.choice(len(arr), size=max_per_class, replace=False)
            arr = arr[idx]
        X.append(arr)
        y.append(np.full(len(arr), c, dtype=np.int64))

    if not X:
        return np.empty((0, WINDOW_SIZE), np.float32), np.empty(0, np.int64)
    return np.concatenate(X), np.concatenate(y)


def build_split(h5_path, trace_keys, pp_keys, sos,
                max_per_class, rng, split_name, out_dir):
    """Process traces one at a time, temp-save each, then merge."""
    tmp_files = []

    with h5py.File(h5_path, 'r') as f:
        for tk, pk in zip(trace_keys, pp_keys):
            print(f"  {tk} …", end=' ', flush=True)
            raw = f['data']['traces'][tk][:]
            pp  = np.array(f['metadata']['pinpoints'][pk])

            if pp.ndim == 1:          # 1-D array of pairs
                starts = np.array([p[0] for p in pp])
                ends   = np.array([p[1] for p in pp])
            else:                     # 2-D array
                starts, ends = pp[:, 0], pp[:, 1]

            X, y = process_one_trace(raw, starts, ends, sos, max_per_class, rng)
            c = {i: (y == i).sum() for i in [0, 1, 2]}
            print(f"{len(y)} windows (noise={c[0]}, start={c[1]}, mid={c[2]})")

            tx = os.path.join(out_dir, f"_tmp_{split_name}_{tk}_X.npy")
            ty = os.path.join(out_dir, f"_tmp_{split_name}_{tk}_y.npy")
            np.save(tx, X); np.save(ty, y)
            tmp_files.append((tx, ty))
            del raw, X, y   # free immediately

    print(f"  Merging {len(tmp_files)} temp files …", end=' ', flush=True)
    all_X = np.concatenate([np.load(tx) for tx, _ in tmp_files])
    all_y = np.concatenate([np.load(ty) for _, ty in tmp_files])

    # Balance across the whole split
    classes, counts = np.unique(all_y, return_counts=True)
    min_c = counts.min()
    idx = np.concatenate([
        rng.choice(np.where(all_y == c)[0], size=min_c, replace=False)
        for c in classes
    ])
    idx = rng.permutation(idx)
    all_X, all_y = all_X[idx], all_y[idx]
    print("done.")

    out_X = os.path.join(out_dir, f"X_{split_name}.npy")
    out_y = os.path.join(out_dir, f"y_{split_name}.npy")
    np.save(out_X, all_X)
    np.save(out_y, all_y)

    for tx, ty in tmp_files:
        os.remove(tx); os.remove(ty)

    print(f"[{split_name}] {len(all_y)} windows  "
          f"({min_c}/class × {len(classes)} classes)  "
          f"→ {all_X.nbytes/1e6:.0f} MB on disk\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5',              required=True)
    ap.add_argument('--out',             default='.')
    ap.add_argument('--max-per-trace',   type=int,   default=400,
                    help='Max windows per class per trace (RAM control).')
    ap.add_argument('--test-frac',       type=float, default=0.20)
    ap.add_argument('--n-train-traces',  type=int,   default=None,
                    help='Use only N training traces (quick test).')
    ap.add_argument('--seed',            type=int,   default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sos = design_hp()

    print(f"Opening {args.h5} …")
    with h5py.File(args.h5, 'r') as f:
        trace_keys = sorted(f['data']['traces'].keys())
        pp_keys    = sorted(f['metadata']['pinpoints'].keys())

    n_total = len(trace_keys)
    n_test  = max(1, int(n_total * args.test_frac))
    n_train = n_total - n_test
    if args.n_train_traces:
        n_train = min(n_train, args.n_train_traces)

    train_keys = trace_keys[:n_train];  train_pps = pp_keys[:n_train]
    test_keys  = trace_keys[-n_test:];  test_pps  = pp_keys[-n_test:]

    print(f"Total traces: {n_total}  →  train: {n_train}, test: {n_test}")
    print(f"Max windows/class/trace: {args.max_per_trace}\n")

    print("── TRAIN split ───────────────────────────────────")
    build_split(args.h5, train_keys, train_pps, sos,
                args.max_per_trace, rng, 'train', args.out)

    print("── TEST split ────────────────────────────────────")
    build_split(args.h5, test_keys, test_pps, sos,
                args.max_per_trace, rng, 'test', args.out)

    print("Done.")


if __name__ == '__main__':
    main()