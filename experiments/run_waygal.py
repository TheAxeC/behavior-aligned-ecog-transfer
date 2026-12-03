"""
WAY-EEG-GAL: the second cohort (reviewers 1.2, 3.1).

Three modes, and the order matters. AJILE12 taught the lesson the expensive way: a cross-subject
number is uninterpretable until you know a within-subject decoder works at all on the same data and
the same splits.

    within     per-participant ceiling. Run this FIRST. If it is near zero, stop and diagnose.
    trialmean  the control that makes `within` interpretable. Grasp-and-lift trials are cue-locked
               and highly stereotyped, so the hand trajectory is partly predictable from position
               WITHIN the trial with no neural data at all. This arm predicts the training-set mean
               trajectory at each within-trial time index and scores it the same way. Whatever it
               reaches is the floor; only the margin above it is decoding.
    aligned    leave-one-participant-out with behaviour-supervised alignment.
    permuted   the same, with the cross-subject correspondence destroyed. Note this is NOT the
               ECoG first-43 control: on EEG every participant's channel indices refer to the same
               shared montage, so selecting the first k by index preserves correspondence and would
               act as a second aligned arm rather than a baseline. Each participant's channels are
               therefore permuted with a different seed before the first k are taken.

Trials are the natural segments here, so the split is by trial in recording order and test
predictions are made per trial and only then concatenated. Target is 3D hand position, so D = 3R.

Run: python3 -m experiments.run_waygal <mode>
"""
import sys, os, csv, json, time
import numpy as np

from core.ajile_align import split_segments, project, first43_seq
from core.ajile_align import spatial_filters as _filters
from core.waygal_prep import CACHE, LOW_BAND_HZ, F_LO, F_HI, N_BANDS, MIN_TRIALS
from core.seq_decoder import train_predict, mcorr
import core.seq_decoder as S

R, WIDTH, N_ENS = 4, 128, 3
SEG_WG = 256                       # about 2.6 s at 100 Hz; trials run roughly 9 s
DILATIONS = (1, 2, 4, 8, 16, 32)   # about 1.3 s of context at 100 Hz
FIRST_K = 18                       # the smallest grid any participant has, so the arm is defined
PERM_SEED = 20260825               # per-participant channel permutation for the baseline
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def band_edges():
    e = np.logspace(np.log10(F_LO), np.log10(F_HI), N_BANDS + 1)
    return np.stack([e[:-1], e[1:]], 1)


def load(pid, cache):
    d = np.load(os.path.join(cache, f"{pid}.npz"), allow_pickle=True)
    return d['X'], d['Y'], d['seg_lens']


def build(pid, cond, cache):
    X, Y, seg_lens = load(pid, cache)
    tr, va, te = split_segments(seg_lens)
    keep = lambda spans: [s for s in spans if s[1] - s[0] >= SEG_WG]
    tr, va, te = keep(tr), keep(va), keep(te)
    itr = np.concatenate([np.arange(a, b) for a, b in tr])
    bands = band_edges()
    if cond == 'permuted':
        rng = np.random.default_rng(PERM_SEED + int(pid[1:]))
        order = rng.permutation(X.shape[1])[:FIRST_K]
        Xp = X[:, order, :]
        _, stats = first43_seq(Xp[itr], keep=FIRST_K)
        seq = lambda s: first43_seq(Xp[s[0]:s[1]], keep=FIRST_K, stats=stats)[0]
    else:
        W = _filters(X[itr], Y[itr], bands, r=R, band_lo=F_LO, band_hi=LOW_BAND_HZ)
        _, stats = project(X[itr], W)
        seq = lambda s: project(X[s[0]:s[1]], W, stats)[0]
    mu, sd = Y[itr].mean(0, keepdims=True), Y[itr].std(0, keepdims=True) + 1e-6
    tgt = lambda s: ((Y[s[0]:s[1]] - mu) / sd).T.astype(np.float32)
    pack = lambda spans: ([seq(s) for s in spans], [tgt(s) for s in spans])
    return pack(tr), pack(va), pack(te)


def residual_score(Yt, pred, Yf):
    """Correlation after the training trial template is removed from BOTH truth and prediction.

    Grasp-and-lift trials are cue-locked, so a constant per-time-index template already reaches
    about 0.80. Raw correlation therefore measures mostly trial stereotypy and is nearly identical
    for every arm. Subtracting the template leaves the trial-to-trial variation, which is the part
    a decoder can actually claim."""
    L = min(min(y.shape[1] for y in Yf), min(y.shape[1] for y in Yt))
    proto = np.mean([y[:, :L] for y in Yf], axis=0)                      # (n_out, L)
    def tile(y):
        return (proto[:, :y.shape[1]] if y.shape[1] <= L
                else np.pad(proto, ((0, 0), (0, y.shape[1] - L)), mode='edge'))
    tmpl = np.concatenate([tile(y) for y in Yt], axis=1).T
    truth = np.concatenate(Yt, axis=1).T
    return mcorr(truth - tmpl, pred - tmpl)


def _predict_all(state, Xte, n_out):
    import torch
    from core.seq_decoder import build_model
    from core.bttn_finger import DEV
    m = build_model(Xte[0].shape[0], width=WIDTH, dilations=DILATIONS, n_out=n_out).to(DEV)
    m.load_state_dict(state); m.eval()
    outs = []
    with torch.no_grad():
        for x in Xte:
            outs.append(m(torch.tensor(x[None], device=DEV))[0].cpu().numpy().T)
    del m
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def run(mode):
    cache = CACHE
    man = json.load(open(os.path.join(cache, "manifest.json")))
    pids = [m['participant'] for m in man['participants'] if m['n_segments'] >= MIN_TRIALS]
    cond = 'permuted' if mode == 'permuted' else 'aligned'
    print(f"# WAY-EEG-GAL [{mode}] R={R} D={3*R} width={WIDTH} dil={DILATIONS} dev={S.DEV}", flush=True)
    print(f"# cohort ({len(pids)}): {' '.join(pids)}", flush=True)

    data = {}
    for p in pids:
        data[p] = build(p, cond, cache)
        (Xf, _), (Xv, _), (Xt, _) = data[p]
        print(f"  {p}: c_in={Xf[0].shape[0]}, {len(Xf)}/{len(Xv)}/{len(Xt)} trials", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ward_waygal_{mode}.csv"); rows = []
    for tgt in pids:
        (Xf, Yf), (Xv, Yv), (Xt, Yt) = data[tgt]
        Xva = np.concatenate(Xv, axis=1); Yva = np.concatenate(Yv, axis=1)
        n_out = Yt[0].shape[0]
        t0 = time.time()
        if mode == 'trialmean':
            # mean training trajectory per within-trial time index, held to the shortest trial
            L = min(min(y.shape[1] for y in Yf), min(y.shape[1] for y in Yt))
            proto = np.mean([y[:, :L] for y in Yf], axis=0)                # (n_out, L)
            pred = np.concatenate([proto[:, :y.shape[1]] if y.shape[1] <= L
                                   else np.pad(proto, ((0, 0), (0, y.shape[1] - L)), mode='edge')
                                   for y in Yt], axis=1).T
            r = mcorr(np.concatenate(Yt, axis=1).T, pred)
            rows.append(dict(mode=mode, participant=tgt, within=round(r, 4)))
            print(f"  {tgt}: trial-mean floor={r:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
        elif mode == 'within':
            preds = []
            for sd in range(N_ENS):
                _, _, st = train_predict(Xf, Yf, Xva, Yva, Xt[0], seed=sd, width=WIDTH,
                                         dilations=DILATIONS, seg=SEG_WG)
                preds.append(_predict_all(st, Xt, n_out))
            pw = np.mean(preds, axis=0)
            r = mcorr(np.concatenate(Yt, axis=1).T, pw)
            r_res = residual_score(Yt, pw, Yf)
            rows.append(dict(mode=mode, participant=tgt, within=round(r, 4),
                             within_resid=round(r_res, 4)))
            print(f"  {tgt}: within={r:+.4f}  residual={r_res:+.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        else:
            donors = [p for p in pids if p != tgt]
            Xd = [s for p in donors for s in data[p][0][0]]
            Yd = [s for p in donors for s in data[p][0][1]]
            zs_p, ft_p = [], []
            for sd in range(N_ENS):
                _, _, st = train_predict(Xd, Yd, Xva, Yva, Xt[0], seed=sd, width=WIDTH,
                                         dilations=DILATIONS, seg=SEG_WG)
                zs_p.append(_predict_all(st, Xt, n_out))
                _, _, st2 = train_predict(Xf, Yf, Xva, Yva, Xt[0], seed=sd, width=WIDTH,
                                          init_state=st, epochs=40, lr=5e-4,
                                          dilations=DILATIONS, seg=SEG_WG)
                ft_p.append(_predict_all(st2, Xt, n_out))
            Yc = np.concatenate(Yt, axis=1).T
            pz, pf = np.mean(zs_p, axis=0), np.mean(ft_p, axis=0)
            zs, ft = mcorr(Yc, pz), mcorr(Yc, pf)
            zs_r, ft_r = residual_score(Yt, pz, Yf), residual_score(Yt, pf, Yf)
            rows.append(dict(mode=mode, participant=tgt,
                             xsub_zs=round(zs, 4), xsub_ft=round(ft, 4),
                             xsub_zs_resid=round(zs_r, 4), xsub_ft_resid=round(ft_r, 4)))
            print(f"  {tgt}: frozen-decoder={zs:+.4f}  minimal-calibration={ft:+.4f}   "
                  f"residual {zs_r:+.4f} / {ft_r:+.4f}  ({time.time()-t0:.0f}s)", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    key = 'within' if mode in ('within', 'trialmean') else 'xsub_ft'
    vals = [r[key] for r in rows]
    print(f"# [{mode}] MEAN {key} = {np.mean(vals):+.4f} (SD {np.std(vals, ddof=1):.4f}, "
          f"n={len(vals)})  -> {out}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else 'within')
