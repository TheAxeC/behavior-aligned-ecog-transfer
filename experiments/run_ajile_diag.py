"""
Within-subject ceiling on AJILE12, and the target definition (diagnostic, not a paper result).

The first cross-subject run on this cohort returned near zero for BOTH the aligned arm and the
no-correspondence baseline. When two arms sit at r = 0.09 and 0.13 the difference between them says
nothing, and the missing control is the obvious one: can ANY decoder read this target from this data
within a single subject? Without that number there is no way to tell a transfer failure from a task
that was specified wrong.

The prime suspect is the target itself. The behavioural trace here is markerless video pose in pixel
coordinates, and absolute wrist POSITION in a camera frame is dominated by where the patient is
sitting rather than by what motor cortex is doing. Motor cortex is far better described as encoding
movement kinematics, so this compares three targets on identical data and identical splits:

    pos     the two wrist coordinates, as used in the first run
    vel     their time derivative, smoothed before differencing because video pose is noisy
    speed   the magnitude of that derivative, one dimension

Within-subject only. If every target is near zero the problem is the data or the segmentation; if
velocity or speed lifts clear of it, the first run measured a mis-specified target and the transfer
experiment needs rerunning on the right one.

Run: python3 -m experiments.run_ajile_diag [target ...]
"""
import sys, os, csv, json, time
import numpy as np
from scipy.ndimage import gaussian_filter1d

from core.ajile_align import (load_subject, band_edges, split_segments, spatial_filters,
                              project, CACHE, DILATIONS)
from core.ajile_prep import MIN_MINUTES, MIN_SEGMENTS
from core.seq_decoder import train_predict, mcorr
import core.seq_decoder as S

R, WIDTH, SEG_AJILE, N_ENS = 4, 128, 128, 2
POSE_SMOOTH = 2.0                  # frames; video pose is noisy and differencing amplifies it
TARGETS = ('pos', 'vel', 'speed')
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def make_target(Y_span, mode):
    """Per SEGMENT, so a derivative never crosses a boundary between moments hours apart."""
    Ys = gaussian_filter1d(Y_span, POSE_SMOOTH, axis=0)
    if mode == 'pos':
        return Ys
    V = np.gradient(Ys, axis=0)
    if mode == 'vel':
        return V
    return np.linalg.norm(V, axis=1, keepdims=True)


def build(name, mode, cache):
    X, Y, seg_lens, xyz = load_subject(name, cache)
    tr, va, te = split_segments(seg_lens)
    keep = lambda spans: [s for s in spans if s[1] - s[0] >= SEG_AJILE]
    tr, va, te = keep(tr), keep(va), keep(te)
    bands = band_edges(X.shape[2])
    itr = np.concatenate([np.arange(a, b) for a, b in tr])

    # target statistics come from training segments only
    Ttr = np.concatenate([make_target(Y[a:b], mode) for a, b in tr])
    mu, sd = Ttr.mean(0, keepdims=True), Ttr.std(0, keepdims=True) + 1e-6
    W = spatial_filters(X[itr], Y[itr], bands, r=R)
    _, stats = project(X[itr], W)
    seq = lambda s: project(X[s[0]:s[1]], W, stats)[0]
    tgt = lambda s: ((make_target(Y[s[0]:s[1]], mode) - mu) / sd).T.astype(np.float32)
    pack = lambda spans: ([seq(s) for s in spans], [tgt(s) for s in spans])
    return pack(tr), pack(va), pack(te)


def run(targets):
    cache = CACHE
    man = json.load(open(os.path.join(cache, "manifest.json")))
    subs = [m['subject'] for m in man['subjects']
            if m['minutes'] >= MIN_MINUTES and m['n_segments'] >= MIN_SEGMENTS]
    print(f"# AJILE12 WITHIN-SUBJECT ceiling, targets={targets} dev={S.DEV}", flush=True)
    print(f"# cohort ({len(subs)}): {' '.join(subs)}", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "ward_ajile_diag.csv"); rows = []
    for mode in targets:
        vals = []
        for c in subs:
            (Xf, Yf), (Xv, Yv), (Xt, Yt) = build(c, mode, cache)
            if not Xf or not Xv or not Xt:
                print(f"  [{mode}] {c}: too few long segments, skipped", flush=True); continue
            Xva = np.concatenate(Xv, axis=1); Yva = np.concatenate(Yv, axis=1)
            t0 = time.time(); preds = []
            for sd in range(N_ENS):
                _, _, st = train_predict(Xf, Yf, Xva, Yva, Xt[0], seed=sd, width=WIDTH,
                                         dilations=DILATIONS, seg=SEG_AJILE)
                preds.append(_predict_all(st, Xt, WIDTH, DILATIONS, Yt[0].shape[0]))
            r = mcorr(np.concatenate(Yt, axis=1).T, np.mean(preds, axis=0))
            vals.append(r)
            rows.append(dict(target_mode=mode, subject=c, within=round(r, 4)))
            print(f"  [{mode}] {c}: within={r:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if vals:
            print(f"# [{mode}] MEAN within-subject = {np.mean(vals):+.4f} "
                  f"(SD {np.std(vals, ddof=1):.4f}, n={len(vals)})", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"# -> {out}", flush=True)


def _predict_all(state, Xte, width, dilations, n_out):
    import torch
    from core.seq_decoder import build_model
    from core.bttn_finger import DEV
    m = build_model(Xte[0].shape[0], width=width, dilations=dilations, n_out=n_out).to(DEV)
    m.load_state_dict(state); m.eval()
    outs = []
    with torch.no_grad():
        for x in Xte:
            outs.append(m(torch.tensor(x[None], device=DEV))[0].cpu().numpy().T)
    del m
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


if __name__ == "__main__":
    run(tuple(sys.argv[1:]) or TARGETS)
