"""
evaluate_v2.py
==============
Run the full segmentation pipeline on held-out traces and report
the paper's Table 3 metrics: IoU, FNR, FPR.

This is what the project is really about — not just window classification.

Pipeline (paper §4, Figure 5)
-------------------------------
  raw trace
    ↓  highpass filter + standardise
    ↓  sliding-window CNN classification  (stride from paper Table 2)
    ↓  majority-vote smoothing  (screening filter)
    ↓  extract (start, end) spans
    ↓  FP heuristic: remove too-short spans
    ↓  FN heuristic: split too-long spans
    ↓  compare to pinpoints metadata → IoU / FNR / FPR

Usage
-----
python evaluate_v2.py \\
    --h5      /path/to/chameleon_base_chunk_1.h5 \\
    --model   best_model.pth
"""

import argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.signal import butter, sosfiltfilt

# ── Reuse the model definition ────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=64, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      padding='same', bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
    def forward(self, x): return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=64, dropout=0.30):
        super().__init__()
        self.c1   = ConvBlock(in_ch,  out_ch, kernel, dropout)
        self.c2   = ConvBlock(out_ch, out_ch, kernel, dropout=0.0)
        self.skip = (nn.Sequential(
                         nn.Conv1d(in_ch, out_ch, 1, bias=False),
                         nn.BatchNorm1d(out_ch))
                     if in_ch != out_ch else nn.Identity())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.c2(self.c1(x)) + self.skip(x))


class ChameleonCNN(nn.Module):
    def __init__(self, num_classes=3, dropout=0.30):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(1,  16, 64, dropout),
            ResBlock (16, 16, 64, dropout),
            ResBlock (16, 32, 64, dropout),
        )
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 128), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.head(self.gap(self.backbone(x)))


# ── Signal pre-processing ─────────────────────────────────────────────────

def design_hp(cutoff=125_000, fs=125e6, order=4):
    return butter(order, cutoff / (0.5 * fs), btype='high', output='sos')

def preprocess(trace, sos):
    t = sosfiltfilt(sos, trace.astype(np.float64))
    return ((t - t.mean()) / (t.std() + 1e-8)).astype(np.float32)


# ── Stage 1: Sliding-window classify ─────────────────────────────────────

def classify_windows(model, trace, window_size, stride, device,
                     batch_size=512):
    """Return (window_starts, predicted_labels)."""
    model.eval()
    T = len(trace)
    starts = np.arange(0, T - window_size + 1, stride, dtype=np.int64)
    preds  = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch = np.stack([trace[s:s+window_size]
                               for s in starts[i:i+batch_size]])
            x = torch.tensor(batch).unsqueeze(1).to(device)
            p = model(x).argmax(1).cpu().numpy()
            preds.append(p)
    return starts, np.concatenate(preds)


# ── Stage 2a: Majority-vote smoothing ────────────────────────────────────

def smooth(preds, kernel):
    K, half = len(preds), kernel // 2
    out = np.empty(K, dtype=preds.dtype)
    for i in range(K):
        lo, hi = max(0, i-half), min(K, i+half+1)
        out[i] = np.bincount(preds[lo:hi], minlength=3).argmax()
    return out


# ── Stage 2b: Extract spans ───────────────────────────────────────────────

def extract_spans(window_starts, preds, window_size):
    """Transition from noise→CO marks a start; CO→noise marks an end."""
    spans, in_co, co_start = [], False, 0
    for ws, p in zip(window_starts, preds):
        is_co = (p == 1 or p == 2)
        if is_co and not in_co:
            co_start = int(ws);  in_co = True
        elif not is_co and in_co:
            spans.append((co_start, int(ws)));  in_co = False
    if in_co:
        spans.append((co_start, int(window_starts[-1]) + window_size))
    return spans


# ── Stage 2c: Heuristics ─────────────────────────────────────────────────

def apply_heuristics(spans, expected_len,
                     fp_min_ratio=0.20, fn_ratio=1.80):
    # FP: remove spans shorter than 20 % of expected length
    min_len = int(expected_len * fp_min_ratio)
    spans   = [(s, e) for s, e in spans if (e - s) >= min_len]
    # FN: split spans longer than 180 % of expected length
    fixed = []
    for s, e in spans:
        if (e - s) > fn_ratio * expected_len:
            mid = s + (e - s) // 2
            fixed += [(s, mid), (mid, e)]
        else:
            fixed.append((s, e))
    return sorted(fixed)


# ── Metrics ───────────────────────────────────────────────────────────────

def iou_span(a, b):
    inter = max(0, min(a[1],b[1]) - max(a[0],b[0]))
    union = (a[1]-a[0]) + (b[1]-b[0]) - inter
    return inter / union if union else 0.0

def match(pred_spans, gt_spans, iou_thresh=0.10):
    used = [False] * len(pred_spans)
    matched_p, matched_g = [], []
    for g in gt_spans:
        best, best_j = -1.0, -1
        for j, p in enumerate(pred_spans):
            if used[j]: continue
            iou = iou_span(p, g)
            if iou > best: best, best_j = iou, j
        if best_j >= 0 and best >= iou_thresh:
            matched_p.append(pred_spans[best_j])
            matched_g.append(g)
            used[best_j] = True
    unmatched_p = [p for j,p in enumerate(pred_spans) if not used[j]]
    return matched_p, matched_g, unmatched_p

def compute_metrics(pred_spans, gt_spans, iou_thresh=0.10):
    if not gt_spans and not pred_spans: return 1.0, 0.0, 0.0
    if not gt_spans or not pred_spans:  return 0.0, float(not gt_spans), float(not pred_spans)
    mp, mg, up = match(pred_spans, gt_spans, iou_thresh)
    mean_iou = np.mean([iou_span(p,g) for p,g in zip(mp,mg)]) if mp else 0.0
    fnr = (len(gt_spans)   - len(mg)) / len(gt_spans)
    fpr = (len(pred_spans) - len(mp)) / len(pred_spans)
    return float(mean_iou), float(fnr), float(fpr)


# ── Main ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--h5',    required=True)
    p.add_argument('--model', default='best_model.pth')
    p.add_argument('--test-trace-frac', type=float, default=0.20,
                   help='Same fraction used in build_windows_v2.py')
    p.add_argument('--window-size',   type=int, default=10_000)
    p.add_argument('--stride',        type=int, default=50,
                   help='Inference stride (paper Table 2 BASE=50)')
    p.add_argument('--screening-filter', type=int, default=150,
                   help='Majority-vote kernel (paper Table 2 BASE=150)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--plot-n', type=int, default=2,
                   help='Number of traces to plot segmentation for')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    sos    = design_hp()

    # Load model
    model = ChameleonCNN().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    print(f"Loaded model from {args.model}")

    # Identify test traces (same split as build_windows_v2.py)
    with h5py.File(args.h5, 'r') as f:
        trace_keys = sorted(f['data']['traces'].keys())
        pp_keys    = sorted(f['metadata']['pinpoints'].keys())

    n_total = len(trace_keys)
    n_test  = max(1, int(n_total * args.test_trace_frac))
    test_trace_keys = trace_keys[-n_test:]
    test_pp_keys    = pp_keys[-n_test:]
    print(f"Evaluating on {n_test} held-out test traces …\n")

    # Accumulate metrics across traces
    all_iou, all_fnr, all_fpr = [], [], []
    plots_done = 0

    with h5py.File(args.h5, 'r') as f:
        for tk, pk in zip(test_trace_keys, test_pp_keys):
            raw   = f['data']['traces'][tk][:]
            pp    = f['metadata']['pinpoints'][pk][:]
            gt_starts = np.array([p[0] for p in pp])
            gt_ends   = np.array([p[1] for p in pp])
            gt_spans = list(zip(gt_starts.tolist(), gt_ends.tolist()))
            expected_len = int(np.median(gt_ends - gt_starts))

            # Pre-process
            trace = preprocess(raw, sos)

            # Stage 1
            ws, preds = classify_windows(
                model, trace, args.window_size, args.stride, device)

            # Stage 2a
            preds = smooth(preds, args.screening_filter)

            # Stage 2b
            pred_spans = extract_spans(ws, preds, args.window_size)

            # Stage 2c
            pred_spans = apply_heuristics(pred_spans, expected_len)

            iou, fnr, fpr = compute_metrics(pred_spans, gt_spans)
            all_iou.append(iou);  all_fnr.append(fnr);  all_fpr.append(fpr)

            print(f"  {tk}: "
                  f"GT={len(gt_spans)} COs  "
                  f"Pred={len(pred_spans)} COs  "
                  f"IoU={iou*100:.1f}%  "
                  f"FNR={fnr*100:.1f}%  "
                  f"FPR={fpr*100:.1f}%")

            # Plot first N traces
            if plots_done < args.plot_n:
                SL = min(500_000, len(trace))
                fig, axes = plt.subplots(2, 1, figsize=(14, 5),
                                         gridspec_kw={'height_ratios':[2,1]})
                axes[0].plot(trace[:SL], linewidth=0.4, color='steelblue')
                for s, e in gt_spans:
                    if s < SL: axes[0].axvline(s, color='red',    lw=0.8, alpha=0.7)
                    if e < SL: axes[0].axvline(e, color='green',  lw=0.8, alpha=0.5)
                for s, e in pred_spans:
                    if s < SL: axes[0].axvline(s, color='orange', lw=0.8,
                                               linestyle='--', alpha=0.9)
                axes[0].set_title(f'{tk} | IoU={iou*100:.1f}%  '
                                  f'FNR={fnr*100:.1f}%  FPR={fpr*100:.1f}%')
                axes[0].set_ylabel('Power')

                in_window = ws < SL
                axes[1].step(ws[in_window], preds[in_window],
                             where='post', linewidth=0.7, color='purple')
                axes[1].set_yticks([0,1,2])
                axes[1].set_yticklabels(['Noise','Start','Middle'])
                axes[1].set_ylabel('Class')
                axes[1].set_xlabel('Sample')

                plt.tight_layout()
                plt.savefig(f'segmentation_{tk}.png', dpi=150)
                plt.close()
                plots_done += 1

    # ── Summary table ──────────────────────────────────────────────────────
    mean_iou = np.mean(all_iou)
    mean_fnr = np.mean(all_fnr)
    mean_fpr = np.mean(all_fpr)

    print("\n" + "="*50)
    print("SEGMENTATION RESULTS  (paper Table 3 format)")
    print("="*50)
    print(f"  {'Metric':<12}  {'This run':>10}  {'Paper (BASE)':>12}")
    print(f"  {'-'*36}")
    print(f"  {'IoU (%)':12}  {mean_iou*100:>10.2f}  {'89.47':>12}")
    print(f"  {'FNR (%)':12}  {mean_fnr*100:>10.2f}  {'0.00':>12}")
    print(f"  {'FPR (%)':12}  {mean_fpr*100:>10.2f}  {'0.00':>12}")
    print("="*50)
    print(f"\n  Traces evaluated: {len(all_iou)}")
    print(f"  Segmentation plots saved as segmentation_trace_N.png")

    # Brief interpretation
    print("\n── Interpretation ─────────────────────────────────────────")
    if mean_iou >= 0.80:
        print("  ✓ IoU ≥ 80% — good overlap between predicted and real COs")
    else:
        print("  ✗ IoU < 80% — try more training data or more epochs")
    if mean_fnr < 0.02:
        print("  ✓ FNR < 2% — nearly all AES executions are detected")
    else:
        print("  ✗ FNR high — model misses some AES executions")
    if mean_fpr < 0.02:
        print("  ✓ FPR < 2% — very few false alarms")
    else:
        print("  ✗ FPR high — model hallucinates AES where there is none")


if __name__ == '__main__':
    main()