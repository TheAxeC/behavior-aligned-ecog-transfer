"""
Hyperparameter sensitivity for the ward paper (reviewer 1, point 4): how do the filter rank R,
the component dimension D, and the TCN dilation range affect cross-subject accuracy AND the
calibration cost? Factorised sweep around the reference config (R=4, width=128, dilations 1-64):
one axis moves at a time, so each curve is readable on its own.

NOTE on R vs D: they are not independent knobs in this method. The alignment builds R filters per
finger over 5 fingers, so the component dimension is D = 5R exactly. Sweeping R therefore IS the
D sweep (R=1..8 -> D=5..40); there is no way to set D without setting R.

Per config, full LOSO over the 7 subjects (within / frozen-decoder / minimal-calibration), plus
the deployment cost: decoder parameter count, donor-pretrain wall-clock, and the fine-tune
wall-clock that IS the calibration cost. Writes results/ward_hparam_<task>.csv.

Run: python3 -m experiments.run_hparam_grid <task_id>   (from ~/projects/ward/code)
"""
import sys, os, time, csv
import numpy as np

from core.run_xsubject_hd import load, spatial_filters, SUBJECTS
from core.seq_decoder import aligned_seq, split, train_predict, train_predict_ens, mcorr, DILATIONS
from core.bttn_finger import set_preset
import core.run_xsubject_hd as H
import core.seq_decoder as S

PRESET, N_ENS = 'full', 3
REF_R, REF_WIDTH, REF_MAXD = 4, 128, 64


def dil_upto(max_d):
    """(1, 2, 4, ..., max_d) - the reference stack truncated or extended."""
    return tuple(d for d in (1, 2, 4, 8, 16, 32, 64, 128, 256) if d <= max_d)


def build_grid():
    """factorised sweep: the reference config once, then one axis at a time."""
    g = [dict(axis='ref', R=REF_R, width=REF_WIDTH, max_d=REF_MAXD)]
    g += [dict(axis='R', R=r, width=REF_WIDTH, max_d=REF_MAXD) for r in (1, 2, 3, 6, 8)]
    g += [dict(axis='width', R=REF_R, width=w, max_d=REF_MAXD) for w in (64, 96, 192)]
    g += [dict(axis='dilation', R=REF_R, width=REF_WIDTH, max_d=d) for d in (8, 16, 32, 128)]
    return g


GRID = build_grid()
RESULTS = os.environ.get("WARD_RESULTS",
                        os.path.join(os.path.dirname(__file__), "..", "results"))


def n_params(c_in, width, dilations):
    from core.seq_decoder import build_model
    m = build_model(c_in, width=width, dilations=dilations)
    return int(sum(p.numel() for p in m.parameters()))


def run(task):
    cfg = GRID[task]
    R, width, dils = cfg['R'], cfg['width'], dil_upto(cfg['max_d'])
    set_preset(PRESET); dt = 1.0 / H.DS
    print(f"# ward-hparam task={task} axis={cfg['axis']} R={R} D={5*R} width={width} "
          f"dilations={dils} dev={S.DEV}", flush=True)
    al = {}
    for c in SUBJECTS:
        x, y = load(c); te = int(0.8 * len(x)); Wf = spatial_filters(x[:te], y[:te], R)
        al[c] = aligned_seq(c, Wf)
    c_in = al[SUBJECTS[0]][0].shape[0]
    npar = n_params(c_in, width, dils)
    print(f"# c_in={c_in}  decoder params={npar:,}", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ward_hparam_{task}.csv"); rows = []
    for tgt in SUBJECTS:
        (Xf, Yf), (Xv, Yv), (Xt, Yt) = split(*al[tgt])
        donors = [c for c in SUBJECTS if c != tgt]
        Xd = [al[d][0] for d in donors]; Yd = [al[d][1] for d in donors]

        t0 = time.time()
        pw, _ = train_predict_ens([Xf], [Yf], Xv, Yv, Xt, n_ens=N_ENS, width=width, dilations=dils)
        win = mcorr(Yt.T, pw)

        t1 = time.time()
        pz, _ = train_predict_ens(Xd, Yd, Xv, Yv, Xt, n_ens=N_ENS, width=width, dilations=dils)
        zs = mcorr(Yt.T, pz)
        pre_s = (time.time() - t1) / N_ENS

        # donor-pretrain -> target fine-tune, timing the FINE-TUNE separately: that is the
        # per-patient calibration cost a clinic actually pays.
        preds, ft_s = [], 0.0
        for sd in range(N_ENS):
            _, _, st = train_predict(Xd, Yd, Xv, Yv, Xt, seed=sd, width=width, dilations=dils)
            t2 = time.time()
            p, _, _ = train_predict([Xf], [Yf], Xv, Yv, Xt, seed=sd, width=width, init_state=st,
                                    epochs=40, lr=5e-4, dilations=dils)
            ft_s += time.time() - t2
            preds.append(p)
        ft = mcorr(Yt.T, np.mean(preds, axis=0))
        ft_s /= N_ENS
        calib_min = Xf.shape[1] * dt / 60.0

        rows.append(dict(task=task, axis=cfg['axis'], R=R, D=5 * R, width=width,
                         max_dilation=cfg['max_d'], params=npar, target=tgt,
                         within=round(win, 4), xsub_zs=round(zs, 4), xsub_ft=round(ft, 4),
                         calib_min=round(calib_min, 2), pretrain_s=round(pre_s, 1),
                         finetune_s=round(ft_s, 1)))
        print(f"  {tgt}: within={win:.4f} zs={zs:.4f} ft={ft:.4f}  "
              f"[pretrain {pre_s:.0f}s, finetune {ft_s:.0f}s, {time.time()-t0:.0f}s total]", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"# MEAN within={np.mean([r['within'] for r in rows]):.4f}  "
          f"zs={np.mean([r['xsub_zs'] for r in rows]):.4f}  "
          f"ft={np.mean([r['xsub_ft'] for r in rows]):.4f}  "
          f"finetune={np.mean([r['finetune_s'] for r in rows]):.0f}s  -> {out}", flush=True)


if __name__ == "__main__":
    task = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    run(task)
