"""
Score CORTEG and our decoder on identical time points (reviewer 1, point 3, stage 3 of 3).

Both methods predict the same held-out final 20 percent of each recording, but on different
grids: CORTEG emits one prediction per 25 Hz analysis window, ours emits a 100 Hz continuous
trace. Correlating each on its own grid and comparing the two numbers would leave a gap for the
same objection the reviewer raised. So every prediction is placed on ABSOLUTE RECORDING TIME
(raw 1 kHz sample index) and ours is read at exactly the sample CORTEG scores, which makes the
two correlations sums over the same instants.

  CORTEG window k of the test segment targets raw sample  b2 + k * STEP.
  Our frame  i  of the test slice targets raw sample      (test_offset + i) * (FS / DS).

Reads CORTEG's saved y_true.npy / y_pred.npy, recomputes our prediction for the same subject, and
writes results/ward_corteg_headtohead.csv with both methods scored on the shared grid, plus each
method scored on its own grid so the alignment can be audited rather than trusted.

Run: python3 -m experiments.run_corteg_score <corteg_pred_root> [subject ...]
"""
import sys, os, csv, json
import numpy as np
from scipy.stats import pearsonr

from core.run_xsubject_hd import load, spatial_filters, SUBJECTS, FS
from core.seq_decoder import aligned_seq, split, xsub_finetune_ens, mcorr
from core.bttn_finger import set_preset
from core.corteg_prep import STEP, WINDOW, VAL_END
import core.run_xsubject_hd as H

PRESET, R, WIDTH, N_ENS = 'full', 4, 128, 3
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def corteg_target_samples(n_raw, n_pred):
    """raw-sample index of each CORTEG test-window target, in emission order.

    Their extractor skips every window whose 1 s history would start before the segment, so the
    first scored window is k = WINDOW // STEP; n_pred fixes the rest.
    """
    b2 = int(VAL_END * n_raw)
    k0 = WINDOW // STEP
    return b2 + (np.arange(n_pred) + k0) * STEP


def build_aligned(subjects):
    """Alignment filters and aligned sequences for every subject, built ONCE. The filterbank is the
    expensive step, so rebuilding it per leave-one-out target would cost 7 times what it should."""
    al = {}
    for c in subjects:
        x, y = load(c); te = int(0.8 * len(x))
        Wf = spatial_filters(x[:te], y[:te], R)
        al[c] = aligned_seq(c, Wf)
        print(f"  built alignment for {c}", flush=True)
    return al


def our_prediction(tgt, subjects, al):
    """our minimal-calibration prediction for one target, with the raw-sample time of each frame."""
    (Xf, Yf), (Xv, Yv), (Xt, Yt) = split(*al[tgt])
    donors = [c for c in subjects if c != tgt]
    pred = xsub_finetune_ens([al[d][0] for d in donors], [al[d][1] for d in donors],
                             Xf, Yf, Xv, Yv, Xt, n_ens=N_ENS, width=WIDTH)
    T = al[tgt][0].shape[1]
    offset = int(0.8 * T)
    step = FS // H.DS
    times = (offset + np.arange(pred.shape[0])) * step
    return pred, Yt.T, times


def score_shared(y_true_c, y_pred_c, t_c, y_true_o, y_pred_o, t_o):
    """both methods read at the CORTEG target instants that our trace also covers."""
    idx_o = np.searchsorted(t_o, t_c)
    keep = (idx_o > 0) & (idx_o < len(t_o))
    idx_o = idx_o[keep]
    # nearest of the two bracketing frames
    left = np.abs(t_o[idx_o - 1] - t_c[keep]); right = np.abs(t_o[idx_o] - t_c[keep])
    idx_o = np.where(left <= right, idx_o - 1, idx_o)
    yc_t, yc_p = y_true_c[keep], y_pred_c[keep]
    yo_t, yo_p = y_true_o[idx_o], y_pred_o[idx_o]
    r_c = float(np.mean([pearsonr(yc_t[:, f], yc_p[:, f])[0] for f in range(5)]))
    r_o = float(np.mean([pearsonr(yo_t[:, f], yo_p[:, f])[0] for f in range(5)]))
    return r_c, r_o, int(keep.sum())


def main():
    pred_root = sys.argv[1]
    subjects = sys.argv[2:] or list(SUBJECTS)
    set_preset(PRESET)
    manifest_path = os.path.join(os.path.expanduser(
        os.environ.get("CORTEG_DATA_ROOT", "~/data/corteg_stanford_ourprotocol")),
        "split_manifest.json")
    manifest = {m['subject']: m for m in json.load(open(manifest_path))['subjects']}

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "ward_corteg_headtohead.csv"); rows = []
    al = build_aligned(subjects)
    for tgt in subjects:
        # their runner writes <save_root>/predictions/<subject>/, and our job copies stage 2 under
        # <root>/<held-out>/, so the arrays sit two levels in. Accept either layout.
        cand = [os.path.join(pred_root, tgt, "predictions", tgt),
                os.path.join(pred_root, tgt, "predictions"),
                os.path.join(pred_root, tgt)]
        d = next((c for c in cand if os.path.exists(os.path.join(c, "y_true.npy"))), None)
        if d is None:
            raise FileNotFoundError(
                f"no y_true.npy for {tgt}; looked in:\n  " + "\n  ".join(cand))
        y_true_c = np.load(os.path.join(d, "y_true.npy"))
        y_pred_c = np.load(os.path.join(d, "y_pred.npy"))
        t_c = corteg_target_samples(manifest[tgt]['raw_samples'], len(y_pred_c))
        y_pred_o, y_true_o, t_o = our_prediction(tgt, subjects, al)

        own_c = float(np.mean([pearsonr(y_true_c[:, f], y_pred_c[:, f])[0] for f in range(5)]))
        own_o = mcorr(y_true_o, y_pred_o)
        r_c, r_o, n = score_shared(y_true_c, y_pred_c, t_c, y_true_o, y_pred_o, t_o)
        rows.append(dict(target=tgt, n_shared=n,
                         corteg_shared=round(r_c, 4), ours_shared=round(r_o, 4),
                         corteg_own_grid=round(own_c, 4), ours_own_grid=round(own_o, 4),
                         delta=round(r_o - r_c, 4)))
        print(f"  {tgt}: CORTEG={r_c:.4f}  ours={r_o:.4f}  (delta {r_o-r_c:+.4f}, "
              f"{n} shared instants; own-grid {own_c:.4f} / {own_o:.4f})", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    mc = np.mean([r['corteg_shared'] for r in rows]); mo = np.mean([r['ours_shared'] for r in rows])
    print(f"# MEAN over {len(rows)} subjects, identical split and identical instants: "
          f"CORTEG={mc:.4f}  ours={mo:.4f}  delta={mo-mc:+.4f}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
