"""
Cross-subject transfer on AJILE12: the second cohort the reviewers asked for (1.2, 3.1).

Same question as the Stanford experiment, different patients, different grids, different behaviour.
Leave one subject out; the shared decoder is trained on the donors in the component space; the held
out subject is scored frozen-decoder and after minimal calibration. The alignment arm is compared
against the same no-correspondence baseline the Stanford ablation uses, so the claim being tested is
the same one: that behaviour-supervised correspondence, not the decoder, is what crosses the gap.

Scored as mean over the two wrist coordinates of the Pearson correlation on held-out SEGMENTS,
predicted one segment at a time. Writes results/ward_ajile_<cond>.csv.

Run: python3 -m experiments.run_ajile_transfer <cond>   (cond: aligned | first43)
"""
import sys, os, csv, json, time
import numpy as np
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter1d

from core.ajile_align import (load_subject, band_edges, split_segments, spatial_filters,
                              project, first43_seq, CACHE, DILATIONS)
from core.ajile_prep import MIN_MINUTES, MIN_SEGMENTS
from core.seq_decoder import train_predict, SMOOTH
import core.seq_decoder as S

R, WIDTH, N_ENS = 4, 128, 3
SEG_AJILE = 128        # about 4 s at 30 Hz; reach segments run a few hundred frames
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def mcorr2(yt, yp):
    """mean Pearson over the target's dimensions."""
    return float(np.mean([pearsonr(yt[:, d], yp[:, d])[0] for d in range(yt.shape[1])]))


def build(name, cond, cache):
    X, Y, seg_lens, xyz = load_subject(name, cache)
    tr, va, te = split_segments(seg_lens)
    bands = band_edges(X.shape[2])
    rows = lambda spans: np.concatenate([np.arange(a, b) for a, b in spans])
    i_tr = rows(tr)
    if cond == 'aligned':
        W = spatial_filters(X[i_tr], Y[i_tr], bands, r=R)
        _, stats = project(X[i_tr], W)
        seq = lambda span: project(X[span[0]:span[1]], W, stats)[0]
    else:
        _, stats = first43_seq(X[i_tr])
        seq = lambda span: first43_seq(X[span[0]:span[1]], stats=stats)[0]
    ymu, ysd = Y[i_tr].mean(0, keepdims=True), Y[i_tr].std(0, keepdims=True) + 1e-6
    tgt = lambda span: ((Y[span[0]:span[1]] - ymu) / ysd).T.astype(np.float32)
    keep = lambda spans: [s for s in spans if s[1] - s[0] >= SEG_AJILE]
    pack = lambda spans: ([seq(s) for s in spans], [tgt(s) for s in spans])
    dropped = sum(len(s) - len(keep(s)) for s in (tr, va, te))
    return pack(keep(tr)), pack(keep(va)), pack(keep(te)), X.shape[1], dropped


def run(cond, cache=None):
    cache = cache or CACHE
    man = json.load(open(os.path.join(cache, "manifest.json")))
    # Select on the movement data that survived extraction rather than on the manifest's flag, so a
    # cache built under an older criterion still yields the right cohort.
    subjects = [m['subject'] for m in man['subjects']
                if m['minutes'] >= MIN_MINUTES and m['n_segments'] >= MIN_SEGMENTS]
    print(f"# ward AJILE12 transfer [{cond}] R={R} D={2*R} width={WIDTH} dil={DILATIONS} "
          f"dev={S.DEV}", flush=True)
    print(f"# cohort ({len(subjects)}): {' '.join(subjects)}", flush=True)

    data = {}
    for c in subjects:
        data[c] = build(c, cond, cache)
        (Xtr, _), (Xva, _), (Xte, _), n_ch, dropped = data[c]
        print(f"  {c}: {n_ch} ch -> c_in={Xtr[0].shape[0]}, "
              f"{len(Xtr)}/{len(Xva)}/{len(Xte)} segments"
              + (f" ({dropped} dropped as shorter than {SEG_AJILE} frames)" if dropped else ""),
              flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ward_ajile_{cond}.csv"); rows = []
    for tgt in subjects:
        (Xf, Yf), (Xv, Yv), (Xt, Yt), _, _ = data[tgt]
        donors = [c for c in subjects if c != tgt]
        # donor grids differ in size, so each donor contributes its own sequences; the shared
        # decoder only ever sees the component space, which is the same width for everyone
        Xd = [s for c in donors for s in data[c][0][0]]
        Yd = [s for c in donors for s in data[c][0][1]]
        Xva_cat = np.concatenate(Xv, axis=1); Yva_cat = np.concatenate(Yv, axis=1)
        t0 = time.time()

        zs_p, ft_p = [], []
        for sd in range(N_ENS):
            _, _, st = train_predict(Xd, Yd, Xva_cat, Yva_cat, Xt[0], seed=sd, width=WIDTH,
                                     dilations=DILATIONS, seg=SEG_AJILE)
            zs_p.append(_predict_all(st, Xt, WIDTH, DILATIONS))
            _, _, st2 = train_predict(Xf, Yf, Xva_cat, Yva_cat, Xt[0], seed=sd, width=WIDTH,
                                      init_state=st, epochs=40, lr=5e-4,
                                      dilations=DILATIONS, seg=SEG_AJILE)
            ft_p.append(_predict_all(st2, Xt, WIDTH, DILATIONS))
        # train_predict rescales its output by the training set's per-dimension mean and spread;
        # _predict_all does not invert that, which is harmless because Pearson correlation is
        # invariant to a per-dimension affine transform.
        Ycat = np.concatenate(Yt, axis=1).T
        zs = mcorr2(Ycat, np.mean(zs_p, axis=0))
        ft = mcorr2(Ycat, np.mean(ft_p, axis=0))
        rows.append(dict(cond=cond, target=tgt, n_test_seg=len(Xt),
                         xsub_zs=round(zs, 4), xsub_ft=round(ft, 4)))
        print(f"  {tgt}: frozen-decoder={zs:.4f}  minimal-calibration={ft:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"# [{cond}] MEAN frozen-decoder={np.mean([r['xsub_zs'] for r in rows]):.4f}  "
          f"minimal-calibration={np.mean([r['xsub_ft'] for r in rows]):.4f}  -> {out}", flush=True)


def _predict_all(state, Xte, width, dilations):
    """predict each test segment on its own, then concatenate. Never predict across a boundary:
    two adjacent segments can be hours apart."""
    import torch
    from core.seq_decoder import build_model
    from core.bttn_finger import DEV
    m = build_model(Xte[0].shape[0], width=width, dilations=dilations, n_out=2).to(DEV)
    m.load_state_dict(state); m.eval()
    outs = []
    with torch.no_grad():
        for x in Xte:
            p = m(torch.tensor(x[None], device=DEV))[0].cpu().numpy().T
            outs.append(gaussian_filter1d(p, SMOOTH, axis=0))
    del m
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


if __name__ == "__main__":
    cond = sys.argv[1] if len(sys.argv) > 1 else 'aligned'
    run(cond)
