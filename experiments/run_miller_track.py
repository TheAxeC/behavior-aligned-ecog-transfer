"""
Cross-subject transfer on the Miller cursor-tracking cohort: the independent second cohort
(reviewers 1.2, 3.1).

Four patients, fp gf rh rr, none of whom appear in the nine fingerflex subjects. Continuous
two-dimensional cursor trajectory, clinically placed grids that differ across patients, same
amplifiers and electrode registration as the main experiment. Two tasks, mouse and joystick.

Modes, and the order is not optional:

    within    per-subject ceiling. Run this FIRST and read it before anything else. AJILE12 cost a
              full cross-subject campaign because a transfer number was computed before anyone had
              checked that a within-subject decoder works on the same data and splits.
    aligned   leave-one-subject-out with behaviour-supervised alignment.
    firstk    the same with no cross-subject correspondence, taking the first k channels by index.
              This is a valid control here in a way it was not on the EEG cohort: these are
              clinically placed subdural grids, so channel index carries no cross-subject meaning.

The split is the paper's own, 65 / 15 / 20 by time within each recording, and the metric is the mean
over the two cursor coordinates of the Pearson correlation on the held-out final fifth. With four
subjects the donor pool is three, so read the numbers with that in mind.

Writes results/ward_miller_<task>_<mode>.csv.

Run: python3 -m experiments.run_miller_track <task> <mode>     e.g. mouse within
"""
import sys, os, csv, time
import numpy as np

from core.miller_track import SUBJECTS, TASKS, load, aligned_seq, first_k_seq
from core.run_xsubject_hd import spatial_filters
from core.seq_decoder import split, train_predict, train_predict_ens, xsub_finetune_ens, mcorr
from core.bttn_finger import set_preset
import core.seq_decoder as S

PRESET, R, WIDTH, N_ENS = 'full', 4, 128, 3
FIRST_K = 48                       # at or below every patient's channel count in both tasks
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def build(task, cond):
    seqs = {}
    for c in SUBJECTS:
        x, y, locs = load(c, task)
        te = int(0.8 * len(x))
        if cond == 'firstk':
            seqs[c] = first_k_seq(x, y, keep=FIRST_K)
            note = f"first {FIRST_K} of {x.shape[1]} channels"
        else:
            Wf = spatial_filters(x[:te], y[:te], R)
            seqs[c] = aligned_seq(x, y, Wf)
            note = f"{x.shape[1]} channels -> D={Wf.shape[1]}"
        print(f"  {c}: {len(x)/1000:.0f} s, {note}, sequence {seqs[c][0].shape}", flush=True)
    return seqs


def run(task, mode):
    if task not in TASKS:
        raise SystemExit(f"unknown task {task!r}; expected one of {sorted(TASKS)}")
    set_preset(PRESET)
    cond = 'firstk' if mode == 'firstk' else 'aligned'
    print(f"# Miller {TASKS[task]} [{mode}] R={R} D={2*R} width={WIDTH} dev={S.DEV}", flush=True)
    print(f"# cohort ({len(SUBJECTS)}): {' '.join(SUBJECTS)}  (none of them are fingerflex subjects)",
          flush=True)
    seqs = build(task, cond)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ward_miller_{task}_{mode}.csv"); rows = []
    for tgt in SUBJECTS:
        (Xf, Yf), (Xv, Yv), (Xt, Yt) = split(*seqs[tgt])
        t0 = time.time()
        if mode == 'within':
            p, _ = train_predict_ens([Xf], [Yf], Xv, Yv, Xt, n_ens=N_ENS, width=WIDTH)
            r = mcorr(Yt.T, p)
            rows.append(dict(task=task, mode=mode, target=tgt, within=round(r, 4)))
            print(f"  {tgt}: within={r:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
        else:
            donors = [c for c in SUBJECTS if c != tgt]
            Xd = [seqs[d][0] for d in donors]; Yd = [seqs[d][1] for d in donors]
            pz, _ = train_predict_ens(Xd, Yd, Xv, Yv, Xt, n_ens=N_ENS, width=WIDTH)
            zs = mcorr(Yt.T, pz)
            pf = xsub_finetune_ens(Xd, Yd, Xf, Yf, Xv, Yv, Xt, n_ens=N_ENS, width=WIDTH)
            ft = mcorr(Yt.T, pf)
            rows.append(dict(task=task, mode=mode, target=tgt,
                             xsub_zs=round(zs, 4), xsub_ft=round(ft, 4)))
            print(f"  {tgt}: frozen-decoder={zs:+.4f}  minimal-calibration={ft:+.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    key = 'within' if mode == 'within' else 'xsub_ft'
    v = np.array([r[key] for r in rows])
    print(f"# [{task} {mode}] MEAN {key} = {v.mean():+.4f} (SD {v.std(ddof=1):.4f}, n={len(v)})  "
          f"-> {out}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else 'mouse',
        sys.argv[2] if len(sys.argv) > 2 else 'within')
