"""
Build per-participant caches from WAY-EEG-GAL, the second cohort (reviewers 1.2, 3.1).

Why this dataset, after AJILE12. AJILE12 turned out to fail a precondition rather than a claim: only
6 of 12 subjects show any reach-locked motor response, and only 3 of those strongly, because it is
opportunistic epilepsy coverage rather than motor-targeted implantation. WAY-EEG-GAL is the opposite: purpose-built for
decoding movement, twelve participants, around 294 cued grasp-and-lift trials each of roughly 9.4 s,
with EEG and hand kinematics already co-sampled at 500 Hz. That is about 46 minutes of structured
movement per participant against AJILE12's 6 to 18.

Reviewer 1 explicitly offered non-invasive EEG or MEG as an acceptable second modality, which is
what makes this admissible. Two adaptations are forced by the modality and both are stated rather
than hidden:

  bands        scalp EEG has no usable high gamma. Movement-related scalp signal lives in the
               low-frequency motor potential and in mu and beta desynchronisation, so the filterbank
               spans 0.5 to 45 Hz and the alignment's correlation filter is built on a low-frequency
               band instead of high gamma. The construction is otherwise identical.
  grids        EEG uses a shared montage, so unlike ECoG the electrodes DO correspond across
               participants. Testing the paper's claim therefore requires inducing the mismatch: each
               participant is assigned a different subset of the 32 electrodes, of a different size,
               drawn from a fixed seed. This is a controlled simulation of non-correspondence, not a
               naturally occurring one, and the response letter must say so plainly.

Target is the 3D position of the hand sensor, so the component space is D = 3R.
"""
import os, json, glob, zipfile, tempfile
import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 500
DS = 100                            # analysis rate, matching the Stanford pipeline
N_BANDS = 12
F_LO, F_HI = 0.5, 45.0
LOW_BAND_HZ = 8.0                   # the alignment's correlation filter uses bands below this
HAND_SENSOR = 3                     # sensors are thumb, index, hand dorsum, object (Luciw 2014)
MIN_TRIALS = 100
SUBSET_SEED = 20260822
SUBSET_RANGE = (18, 28)             # electrodes kept per participant, out of 32

RAW = os.path.expanduser(os.environ.get("WAYGAL_RAW", "~/data/way-eeg-gal"))
CACHE = os.path.expanduser(os.environ.get("WAYGAL_CACHE", "~/data/way-eeg-gal_cache"))


def _bands():
    e = np.logspace(np.log10(F_LO), np.log10(F_HI), N_BANDS + 1)
    return [[e[i], e[i + 1]] for i in range(N_BANDS)]


def electrode_subset(pid, n_ch=32):
    """A DIFFERENT electrode subset per participant, so the montage stops corresponding.
    Deterministic in the participant id, so the cohort is identical on every rebuild."""
    rng = np.random.default_rng(SUBSET_SEED + pid)
    k = int(rng.integers(SUBSET_RANGE[0], SUBSET_RANGE[1] + 1))
    return np.sort(rng.choice(n_ch, size=k, replace=False))


def kin_columns(names):
    """column indices of the hand sensor's x, y and z position."""
    want = [f"P{ax}{HAND_SENSOR} " for ax in ("x", "y", "z")]
    idx = []
    for w in want:
        hit = [i for i, n in enumerate(names) if n.startswith(w)]
        if not hit:
            raise KeyError(f"no kinematics column starting {w!r}; have {names[:6]}...")
        idx.append(hit[0])
    return idx


def _series_files(work, pid):
    return sorted(glob.glob(os.path.join(work, f"WS_P{pid}_S*.mat")),
                  key=lambda p: int(p.rsplit("_S", 1)[1].split(".")[0]))


def build_participant(pid, out_dir, work_root):
    """Unpack one participant, band-power the EEG, and cache trials as segments."""
    zpath = os.path.join(RAW, f"P{pid}.zip")
    work = os.path.join(work_root, f"P{pid}")
    os.makedirs(work, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(work)

    keep = electrode_subset(pid)
    sos = [butter(4, b, btype='bandpass', fs=FS, output='sos') for b in _bands()]
    step = FS // DS
    feats, targs, lens = [], [], []
    kin_idx = None

    for f in _series_files(work, pid):
        ws = sio.loadmat(f)['ws']
        if kin_idx is None:
            names = [str(np.asarray(x).item()) for x in ws['names'][0, 0]['kin'][0, 0].ravel()]
            kin_idx = kin_columns(names)
        win = ws['win'][0, 0]
        for t in range(win.shape[1]):
            eeg = np.asarray(win['eeg'][0, t], np.float64)[:, keep]
            kin = np.asarray(win['kin'][0, t], np.float64)[:, kin_idx]
            n = min(len(eeg), len(kin))
            eeg, kin = eeg[:n], kin[:n]
            if n < 2 * FS or not (np.isfinite(eeg).all() and np.isfinite(kin).all()):
                continue
            eeg = eeg - eeg.mean(axis=1, keepdims=True)      # common average reference
            F = np.empty((len(range(0, n, step)), eeg.shape[1], N_BANDS), np.float32)
            for bi, s in enumerate(sos):
                env = np.abs(hilbert(sosfiltfilt(s, eeg, axis=0), axis=0))
                F[:, :, bi] = env[::step]
            Y = kin[::step][:len(F)]
            F = F[:len(Y)]
            feats.append(F.astype(np.float32)); targs.append(Y.astype(np.float32))
            lens.append(len(F))

    if len(lens) < MIN_TRIALS:
        raise ValueError(f"P{pid}: only {len(lens)} usable trials")
    X = np.concatenate(feats, 0); Y = np.concatenate(targs, 0)
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError(f"P{pid}: non-finite values survived")

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"P{pid}.npz"), X=X, Y=Y,
                        seg_lens=np.array(lens, np.int64), channels=keep, fs=DS)
    return dict(participant=f"P{pid}", n_channels=int(len(keep)), n_bands=N_BANDS,
                n_frames=int(X.shape[0]), n_segments=int(len(lens)),
                minutes=round(X.shape[0] / DS / 60, 2), channels=keep.tolist())


def build_all(out_dir=None, work_root=None, pids=range(1, 13)):
    out_dir = out_dir or CACHE
    work_root = work_root or tempfile.mkdtemp(prefix="waygal_")
    meta = []
    for pid in pids:
        try:
            m = build_participant(pid, out_dir, work_root)
        except Exception as e:
            print(f"  [skip] P{pid}: {e}", flush=True); continue
        meta.append(m)
        print(f"  {m['participant']}: {m['n_channels']} of 32 electrodes, {m['n_segments']} trials, "
              f"{m['n_frames']} frames ({m['minutes']} min)", flush=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(dict(fs=DS, n_bands=N_BANDS, f_lo=F_LO, f_hi=F_HI, low_band_hz=LOW_BAND_HZ,
                       hand_sensor=HAND_SENSOR, subset_seed=SUBSET_SEED,
                       subset_range=list(SUBSET_RANGE), participants=meta), f, indent=2)
    return meta
