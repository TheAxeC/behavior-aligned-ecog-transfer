"""
Build CORTEG-format inputs from the raw Stanford recordings under OUR time split, so the two
methods can be compared head to head on identical data (reviewer 1, point 3).

The comparison in the submitted paper quoted CORTEG's published number against ours across
different subject counts, splits and calibration budgets, which the reviewer is right to reject.
What is held identical here is the part that decides the number: the RECORDING SPLIT (the same
65 / 15 / 20 train-validation-test boundaries in wall-clock time, per subject) and the METRIC (mean
over the five fingers of the Pearson correlation on the same held-out final 20 percent). What is
NOT forced identical is each method's own front end: CORTEG's published preprocessing and feature
extraction are part of CORTEG, and replacing them with ours would test a model nobody proposed.

Their pipeline has two documented stages. The first is MATLAB (FieldTrip) and includes one
interactive step, so it cannot be run unattended; it is reimplemented here from the operations the
script performs, in this order:
  scale by 0.0298; band-stop 60, 120 and 180 Hz (Butterworth order 3, one-pass, 1 Hz wide);
  drop the bad channels their script records in its comments ('mv' ch40; 'jp' ch31, ch32, ch37);
  common average reference.
The second stage is pure Python and is IMPORTED AND CALLED UNMODIFIED from their repository
(HGALFS_feature_extractor), so the high-gamma and low-frequency streams, the 40 ms delay and the
window geometry are theirs, not a reimplementation.

Their feature extractor is called once per split segment, exactly as their own preparation script
does for its train and test segments. No analysis window can then straddle a boundary, so the split
is leakage-free by construction rather than by assertion.
"""
import os, json, pickle
import numpy as np
import scipy.io as sio
from scipy.signal import butter, lfilter

FS = 1000
SCALE = 0.0298
NOTCHES = [(59.5, 60.5), (119.5, 120.5), (179.5, 180.5)]
NOTCH_ORDER = 3
# The bad channels their MATLAB script names in its comments, as 1-based 'chN' labels.
BAD_CHANNELS = {'mv': [40], 'jp': [31, 32, 37]}
# Their extractor's geometry, from their preparation script (fs_dg = 25 Hz -> step 40 samples).
WINDOW = 1000
STEP = 40
T_OUT = 200
DELAY = 40
# Our split, in fractions of each recording.
TRAIN_END, VAL_END = 0.65, 0.80
# CORTEG's own split, from their preparation script: the first 400 s of a recording of at least
# 600 s, otherwise the first two thirds. Used ONLY by the reproduction control, which checks that
# this harness recovers their published number before any head-to-head is believed.
SPLIT_MODE = os.environ.get("CORTEG_SPLIT", "ours")     # "ours" | "theirs"
THEIR_TRAIN_S, THEIR_LONG_S = 400.0, 600.0

RAW = os.path.expanduser(os.environ.get("WARD_DATA", "~/data/stanford_fingerflex"))


def _bandstop(x, lo, hi):
    """one-pass Butterworth band-stop, matching ft_preproc_bandstopfilter(..., 'but', 'onepass')."""
    b, a = butter(NOTCH_ORDER, [lo / (FS / 2), hi / (FS / 2)], btype='bandstop')
    return lfilter(b, a, x, axis=0)


def clean(subject):
    """The MATLAB stage: scaled, notch-filtered, bad-channel-dropped, common-average-referenced.
    Returns (T, ch) signal, (T, 5) flexion, (ch, 3) electrode coordinates in mm."""
    d = sio.loadmat(os.path.join(RAW, subject, f"{subject}_fingerflex.mat"))
    x = np.asarray(d['data'], np.float64) * SCALE
    y = np.asarray(d['flex'], np.float64)
    locs = np.asarray(d['locs'], np.float64)
    n = min(len(x), len(y)); x, y = x[:n], y[:n]
    for lo, hi in NOTCHES:
        x = _bandstop(x, lo, hi)
    bad = [c - 1 for c in BAD_CHANNELS.get(subject, [])]
    if bad:
        keep = [c for c in range(x.shape[1]) if c not in bad]
        x = x[:, keep]; locs = locs[keep]
    x = x - x.mean(axis=1, keepdims=True)                  # CAR
    return x.astype(np.float64), y.astype(np.float64), locs.astype(np.float32)


def _extractor():
    """CORTEG's own feature extractor, imported from the cloned repository (never vendored)."""
    import importlib.util
    root = os.environ.get("CORTEG_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external", "CORTEG"))
    path = os.path.join(root, "data", "stanford_preprocessing",
                        "prepare_taskFormatedData_Stanford.py")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CORTEG repository not found at {root}. Clone it first:\n"
            f"  git clone https://github.com/LiuyinYang1101/CORTEG.git {root}\n"
            f"and set CORTEG_REPO if you put it elsewhere.")
    spec = importlib.util.spec_from_file_location("corteg_prepare", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.HGALFS_feature_extractor


def build_subject(subject, out_dir, extractor=None):
    """Write <subject>_features.pkl and <subject>_electrode_loc.mat under our split."""
    extractor = extractor or _extractor()
    x, y, locs = clean(subject)
    n = len(x)
    if SPLIT_MODE == "theirs":
        # their split has no separate validation window; their tail split carves it from train
        b1 = int(THEIR_TRAIN_S * FS) if n / FS >= THEIR_LONG_S else (n // 3) * 2
        b2 = b1
    else:
        b1, b2 = int(TRAIN_END * n), int(VAL_END * n)
    segs = {'train': (x[:b1], y[:b1]), 'val': (x[b1:b2], y[b1:b2]), 'test': (x[b2:], y[b2:])}

    built = {}
    for name, (xs, ys) in segs.items():
        if len(xs) < WINDOW + STEP:                       # empty validation under their split
            built[name] = (np.zeros((0, 0, 0, 0), np.float32), np.zeros((0, 5), np.float32),
                           np.zeros((0, 0, 0), np.float32))
            print(f"    {subject} {name}: 0 windows", flush=True)
            continue
        X, Y, X0 = extractor(xs, ys, FS, window_size=WINDOW, step_size=STEP, T=T_OUT, delay=DELAY)
        built[name] = (np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(X0, np.float32))
        print(f"    {subject} {name}: {X.shape[0]} windows, {X.shape[1]} channels", flush=True)

    # their contract: train arrays carry train THEN validation, so their tail split reproduces ours
    parts = [built['train']] + ([built['val']] if len(built['val'][0]) else [])
    Xtr = np.concatenate([p[0] for p in parts])
    Ytr = np.concatenate([p[1] for p in parts])
    X0tr = np.concatenate([p[2] for p in parts])
    Xte, Yte, X0te = built['test']
    n_val = len(built['val'][0])
    val_ratio = (n_val / len(Xtr)) if n_val else 0.1        # their default when we use their split

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{subject}_features.pkl"), "wb") as f:
        pickle.dump([Xtr, Ytr, Xte, Yte, X0tr, X0te], f, protocol=4)
    sio.savemat(os.path.join(out_dir, f"{subject}_electrode_loc.mat"), {'electrodes': locs})
    return dict(subject=subject, n_channels=int(x.shape[1]), n_train=int(len(Xtr) - n_val),
                n_val=int(n_val), n_test=int(len(Xte)), val_ratio=round(float(val_ratio), 6),
                raw_samples=int(n), split_samples=[int(b1), int(b2)])


def build_all(subjects, out_dir):
    extractor = _extractor()
    meta = [build_subject(c, out_dir, extractor) for c in subjects]
    with open(os.path.join(out_dir, "split_manifest.json"), "w") as f:
        json.dump(dict(split_mode=SPLIT_MODE, train_end=TRAIN_END, val_end=VAL_END,
                       window=WINDOW, step=STEP, delay=DELAY, subjects=meta), f, indent=2)
    return meta
