"""
Behaviour-supervised alignment on AJILE12, where the behaviour is a wrist trajectory rather than
five finger flexions (reviewers 1.2, 3.1).

The method does not change. Each subject gets a private filter that maps that subject's own
electrodes onto components defined by the decode target, and a single shared decoder reads the
component space. Only two things differ from the Stanford pipeline, both forced by the dataset:

  the target has two dimensions, not five, so the component space is D = 2R rather than 5R;
  the data is discontinuous. Stanford is one continuous recording per subject; AJILE12 movement is
  a few hundred separated reaches inside a day of mostly-still monitoring. Every sequence here is
  therefore ONE reach segment, the split is BY SEGMENT rather than by time within a trace, and test
  predictions are made per segment and only then concatenated. Concatenating first would let the
  decoder's receptive field read across a boundary between moments hours apart.

The dilation stack is also shorter here, because the features are at 30 Hz rather than 100 Hz. The
Stanford stack reaches about one second of context; matching that at 30 Hz means stopping at 16.
"""
import os
import numpy as np
from scipy.stats import zscore

CACHE = os.path.expanduser(os.environ.get("AJILE_CACHE", "~/data/ajile12_cache"))
HG_LO = 70.0                        # high-gamma lower edge, for the correlation filter
TRAIN_F, VAL_F = 0.65, 0.80
DILATIONS = (1, 2, 4, 8, 16)        # about one second of context at 30 Hz


def load_subject(name, cache=None):
    """(X, Y, seg_lens, xyz) with X as (T, ch, bands) band power and Y as (T, 2) wrist position."""
    d = np.load(os.path.join(cache or CACHE, f"{name}.npz"), allow_pickle=True)
    return d['X'], d['Y'], d['seg_lens'], d['xyz']


def band_edges(n_bands, f_lo=2.0, f_hi=200.0):
    e = np.logspace(np.log10(f_lo), np.log10(f_hi), n_bands + 1)
    return np.stack([e[:-1], e[1:]], 1)


def split_segments(seg_lens):
    """Index arrays for train / validation / test, split BY SEGMENT in recording order."""
    n = len(seg_lens)
    a, b = int(TRAIN_F * n), int(VAL_F * n)
    a, b = max(1, a), max(2, b)
    ends = np.cumsum(seg_lens)
    starts = ends - seg_lens
    idx = lambda lo, hi: [(int(starts[i]), int(ends[i])) for i in range(lo, hi)]
    return idx(0, a), idx(a, b), idx(b, n)


def spatial_filters(X_tr, Y_tr, bands, r=4, band_lo=None, band_hi=None):
    """(ch, 2r) behaviour-supervised filters, the same construction as the Stanford pipeline.

    For each target dimension the first filter is the normalised correlation between each channel's
    high-gamma power and that dimension, which is a forward pattern and stays interpretable. The
    remaining r-1 are leading singular vectors of the correlation-reweighted covariance, sign-locked
    to the correlation pattern so the component's polarity means the same thing for every subject.
    Estimated on TRAINING segments only.
    """
    # Which bands drive the correlation filter. High gamma for ECoG by default; scalp EEG has none,
    # so the WAY-EEG-GAL path passes a low-frequency window instead.
    lo = HG_LO if band_lo is None else band_lo
    hg = bands[:, 0] >= lo if band_hi is None else (bands[:, 0] >= lo) & (bands[:, 1] <= band_hi)
    if not hg.any():
        hg = bands[:, 0] >= bands[:, 0].max() * 0.5
    P = zscore(X_tr[:, :, hg].mean(2), axis=0)                  # (T, ch) high-gamma power
    P = np.nan_to_num(P)
    Y = np.nan_to_num(zscore(Y_tr, axis=0))
    cols = []
    for d in range(Y.shape[1]):
        w = P.T @ Y[:, d] / len(Y)
        cols.append(w / (np.linalg.norm(w) + 1e-9))
        if r >= 2:
            Pw = P * np.abs(w)
            C = Pw.T @ Pw / len(Y)
            U = np.linalg.svd(C)[0][:, :r - 1]
            for k in range(r - 1):
                u = U[:, k] * np.sign(U[:, k] @ w + 1e-12)
                cols.append(u / (np.linalg.norm(u) + 1e-9))
    return np.stack(cols, 1).astype(np.float32)


def project(X, W, stats=None):
    """(T, ch, bands) -> (D*bands, T), z-scored with TRAIN statistics."""
    F = np.einsum('ck,tcf->tkf', W, X, optimize=True).astype(np.float32)
    T = F.shape[0]
    Z = F.reshape(T, -1)
    if stats is None:
        stats = (Z.mean(0, keepdims=True), Z.std(0, keepdims=True) + 1e-6)
    Z = (Z - stats[0]) / stats[1]
    return Z.T.astype(np.float32), stats


def first43_seq(X, keep=43, stats=None):
    """Baseline with no alignment: the first `keep` channels by index, which carries no
    cross-subject correspondence. The Stanford ablation's first-43 arm, ported."""
    F = X[:, :keep, :]
    T = F.shape[0]
    Z = F.reshape(T, -1)
    if stats is None:
        stats = (Z.mean(0, keepdims=True), Z.std(0, keepdims=True) + 1e-6)
    Z = (Z - stats[0]) / stats[1]
    return Z.T.astype(np.float32), stats
